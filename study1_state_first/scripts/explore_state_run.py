"""explore_state_v1 runner (study1_state_first/explore_state_v1/PROTOCOL.md). Runs on this PC (GPU environment artifacts/envs/argn_gpu).

    python -I study1_state_first/scripts/explore_state_run.py prepare                      # CPU: state labels on train, first-visit table by state
    python -I ... train --fit 20261108                                                    # GPU: state head + explore heads on the frozen backbone
    python -I ... calibrate --fit 20261108                                                # GPU: one constant for the state head so that free generation keeps the train share
    python -I ... generate --fit 20261108 [--arms R G E] [--seeds ...] [--customers N]     # GPU: R = adopted stack, G = + state (gate only), E = + state and explore heads
    python -I ... decode --fit 20261108                                                   # CPU: the adopted amount stage -> RA / GA / EA
    python -I ... evaluate --fit 20261108                                                 # CPU: registered detector on the 2013 development customers
    python -I ... summary
Outputs: artifacts/study1/explore_state_v1 (git-ignored); small reports in study1_state_first/explore_state_v1/reports.
Reads train customers for fitting; the development table only in `evaluate` (the registered development evaluation); never a test file.
"""
import argparse
import json
import logging
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
for k, v in {"LOKY_MAX_CPU_COUNT": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(k, v)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import win_engine_shim  # noqa: E402
win_engine_shim.apply()
import run_ibm_normal_impl as base  # noqa: E402  (the adopted stack's generation: paths, seeds and helpers, unchanged)
from run_ibm_normal_impl import NATIVE, TABLE, ROUTED_HEADS, MM_PARAMS, CHAN_TABLE, GAP_DIR, CORE, NR, V1, V2_DOCS, digest, write, seed, tables_path, name_rare, type_rates  # noqa: E402

OUT = ROOT / "artifacts/study1/explore_state_v1"; REPORTS = ROOT / "study1_state_first/explore_state_v1/reports"
GATE = OUT / "explore_gate.json"; ARMS = ("R", "G", "E"); DECODED = {"RA": "R", "GA": "G", "EA": "E"}
STORED = ROOT / "artifacts/local_from_backup/ibm_normal_impl_v1/runs"      # the server's tables, for checks only


def seeds_of(fs):
    return base.SEEDS[fs] + base.SEEDS_A1[fs]


def table_path(arm, fs, gs):
    return OUT / "runs" / f"{arm}_{fs}" / f"generated_validation_{gs}.parquet"


def cmd_prepare(a):
    import explore_state as es
    t0 = time.time(); g = es.fit_explore_gate(pd.read_parquet(NATIVE / "prepared/train.parquet")); OUT.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    write(GATE, g); write(REPORTS / "PREPARE.json", {k: v for k, v in g.items()} | dict(seconds=round(time.time() - t0, 1), development_or_test_rows_read=0))
    print(json.dumps({k: g[k] for k in ("explore_share", "first_visit_rate", "first_visits_inside", "run_length")})); print(np.round(np.asarray(g["explore_gate"]), 4))


def cmd_train(a):
    import explore_state as es
    from mostlyai.engine._workspace import Workspace
    fs = a.fit; ws = Workspace(NATIVE / "runs" / f"native_{fs}" / "workspace"); weights = digest(ws.model_tabular_weights_path); out = OUT / "heads" / f"explore_{fs}"
    meta = es.train_explore(ws, out, seed=fs, device="cuda" if torch.cuda.is_available() else "cpu", max_epochs=a.epochs)
    assert digest(ws.model_tabular_weights_path) == weights
    meta.update(base_weights_sha256=weights, explore_sha256=digest(out / "explore.pt"), device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"); write(out / "TRAIN.json", meta); write(REPORTS / f"TRAIN_{fs}.json", meta)
    print(json.dumps(dict(best_epoch=meta["best_epoch"], best_val=meta["best_val"], native=meta["native_heads_val_on_explore_rows"], state_head=meta["state_head"], seconds=meta["seconds"])))


def generate_one(arm, fs, gs, dest, device, customers=0, bias=0.0, workspace=None):
    assert arm == "R" or bias is not None, "run `calibrate` first"
    """One generation of the adopted stack (arm R, exactly run_ibm_normal_impl's arm R) or with the exploration state (G, E)."""
    import explore_state as es
    from mostlyai.engine import generate as engine_generate
    from mostlyai.engine._workspace import Workspace
    from benchmarks.argn_generation_module import generation_module
    from benchmarks.argn_routed_heads import attach_routed_heads
    from benchmarks.argn_merchant_memory import merchant_module
    from benchmarks.argn_run_gap import gap_module
    from benchmarks.argn_merchant_attr import attr_module
    from benchmarks.argn_stay import stay_module
    table = json.loads(TABLE.read_text()); mm = json.loads(MM_PARAMS.read_text()); gap_params = json.loads((GAP_DIR / f"gap_tables_{fs}.json").read_text()); stay = json.loads((NR / "tables_v2.json").read_text())["stay"]
    cal = json.loads((V1 / "calibration.json").read_text()); tables = dict(np.load(tables_path(fs))); state_table = json.loads(CHAN_TABLE.read_text())["table"]
    sel = json.loads((V2_DOCS / "SIM_SELECTED.json").read_text())["selected"]; kappa, lam = float(sel["kappa"]), float(sel["lam"]); assert (kappa, lam) == (8.0, 1.0), "frozen kernel"
    wsdir = Path(workspace) if workspace else NATIVE / "runs" / f"native_{fs}" / "workspace"; ws = Workspace(wsdir); stats = ws.tgt_stats.read(); weights = digest(ws.model_tabular_weights_path)
    codes = stats["columns"]["receiver_or_mark"]["codes"]; rho = type_rates(cal["categories"], set(map(str, codes.keys())))
    calib = dict(cat_of_m=cal["cat_of_m"], p_cat_novel=cal["p_cat_novel_pos"], rare_no_repeat=True, prior=(kappa * rho[np.asarray(cal["cat_of_m"])]).tolist(), lam=lam)
    ctx = pd.read_parquet(NATIVE / "prepared/validation_context.parquet"); ctx = ctx.iloc[:customers] if customers else ctx
    head_path = ROUTED_HEADS / f"routed_subst_{fs}" / "heads.pt"; head_state = torch.load(head_path, map_location="cpu", weights_only=True); attach = lambda m: attach_routed_heads(m, stats)  # noqa: E731
    ex_path = OUT / "heads" / f"explore_{fs}" / "explore.pt"
    if arm != "R":
        head_state = {**head_state, **torch.load(ex_path, map_location="cpu", weights_only=True)}; mm = dict(mm, explore_gate=json.loads(GATE.read_text())["explore_gate"])
        attach = lambda m: (attach_routed_heads(m, stats), es.attach_explore(m, stats, hooks=False))  # noqa: E731
    seed(gs); t0 = time.monotonic(); infos = {}
    with ExitStack() as st:
        infos["base"] = st.enter_context(generation_module(stats, table, label_first=True, head_state=head_state, attach=attach))
        if arm != "R":
            infos["explore"] = st.enter_context(es.explore_module(stats, heads=(arm == "E"), seed=gs + 7, bias=bias))
        infos["merchant"] = st.enter_context(merchant_module(stats, mm, arm="full", calibration=calib))
        infos["stay"] = st.enter_context(stay_module(stats, stay))
        infos["gap"] = st.enter_context(gap_module(stats, gap_params, "table_kind"))
        infos["attr"] = st.enter_context(attr_module(stats, tables, state_table, "attr_all"))
        engine_generate(ctx_data=ctx, device=device, workspace_dir=wsdir)
    raw = pd.read_parquet(wsdir / "SyntheticData"); d = raw.rename(columns={"customer_id": "entity_id"}).copy(); d["event_index"] = d.groupby("entity_id", sort=False).cumcount(); d.loc[d.event_index.eq(0), "gap"] = np.nan
    d = d[["entity_id", "event_index", *CORE]]; d, named = name_rare(d); dest.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(dest, index=False); assert digest(ws.model_tabular_weights_path) == weights
    lab = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy(); new = (~d.duplicated(["entity_id", "receiver_or_mark"])).to_numpy().astype(int); pos = d.event_index.to_numpy()
    s = np.zeros(len(d), dtype=int); start = np.flatnonzero(pos == 0); end = np.r_[start[1:], len(d)]
    for i, j in zip(start, end):
        s[i:j] = es.state_labels(new[i:j], lab[i:j])
    scored = (lab == 0) & (pos >= es.MIN_POS)
    facts = dict(arm=arm, fit_seed=fs, generation_seed=gs, device=device, seconds=round(time.monotonic() - t0, 1), events=int(len(d)), customers=int(d.entity_id.nunique()), frauds=int(lab.sum()),
                 merchants_per_customer_median=float(d.groupby("entity_id").receiver_or_mark.nunique().median()), first_visit_rate_normal=float(new[lab == 0].mean()),
                 explore_share_by_the_label_rule=float(s[scored].mean()), rare_rows_named=named, base_weights_sha256=weights, heads_sha256=digest(head_path),
                 explore_sha256=digest(ex_path) if arm != "R" else None, modules=infos, sha256=digest(dest))
    if arm != "R":
        c = infos["explore"]["counter"]; facts["sampled_explore_share"] = c["explore_rows"] / max(c["scored_rows"], 1); facts["mean_state_probability"] = c["probability_sum"] / max(c["scored_rows"], 1)
    write(dest.parent / f"generation_validation_{gs}.json", facts)
    return facts


def cmd_generate(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"; fs = a.fit
    for gs in (a.seeds or seeds_of(fs)):
        for arm in (a.arms or ARMS):
            dest = (OUT / "smoke" / f"{arm}_{fs}_{gs}.parquet") if a.customers else table_path(arm, fs, gs)
            if dest.exists() and not a.customers:
                continue
            f = generate_one(arm, fs, gs, dest, device, a.customers, a.bias if a.customers else bias_of(fs))
            print(f"GENERATED {arm} {fs} {gs}: events={f['events']} frauds={f['frauds']} merchants={f['merchants_per_customer_median']} first={f['first_visit_rate_normal']:.4f} "
                  f"explore(rule)={f['explore_share_by_the_label_rule']:.4f} sampled={f.get('sampled_explore_share')} {f['seconds']}s", flush=True)


def bias_of(fs):
    p = REPORTS / f"CALIBRATION_{fs}.json"
    return float(json.loads(p.read_text())["bias"]) if p.exists() else None


def cmd_calibrate(a):
    """PROTOCOL.md section 5: a constant added to the state head's logit so that the share of exploring rows in free generation matches the
    train share. Uses 40 customers' context, seeds outside the evaluation set, arm E; looks at the sampled share only (no utility, no real rows)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"; fs = a.fit; target = float(json.loads(GATE.read_text())["explore_share"]); logit = lambda x: float(np.log(x / (1 - x)))  # noqa: E731
    bias = 0.0; steps = []
    for it in range(6):
        f = generate_one("E", fs, 20269900 + it, OUT / "calibration" / f"E_{fs}_{it}.parquet", device, customers=40, bias=bias); share = float(f["sampled_explore_share"])
        steps.append(dict(step=it, bias=bias, sampled_share=share, share_by_the_label_rule=f["explore_share_by_the_label_rule"], first_visit_rate_normal=f["first_visit_rate_normal"])); print(json.dumps(steps[-1]), flush=True)
        if abs(share / target - 1) <= .15:
            break
        bias += logit(target) - logit(min(max(share, 1e-4), 1 - 1e-4))
    ok = abs(steps[-1]["sampled_share"] / target - 1) <= .15
    write(REPORTS / f"CALIBRATION_{fs}.json", dict(fit_seed=fs, target_share=target, tolerance=.15, bias=steps[-1]["bias"], reached=ok, steps=steps, customers=40, development_or_test_rows_read=0)); print("bias", steps[-1]["bias"], "reached" if ok else "NOT reached")


def cmd_calibrate2(a):
    """PROTOCOL.md amendment 1 (2026-12-01, before any generation of the evaluation set): when the registered loop does not reach the
    tolerance, fit a line to logit(sampled share) against the constant over the recorded steps, take the constant at which the line
    gives the target, and confirm with one more 40-customer generation. The registered record is kept next to the amended one."""
    device = "cuda" if torch.cuda.is_available() else "cpu"; fs = a.fit; p = REPORTS / f"CALIBRATION_{fs}.json"; reg = json.loads(p.read_text()); assert not reg.get("amendment"), "already amended"
    if reg["reached"]:
        print("the registered loop reached the tolerance; nothing to amend"); return
    logit = lambda x: float(np.log(x / (1 - x))); target = reg["target_share"]  # noqa: E731
    x = np.array([q["bias"] for q in reg["steps"]]); y = np.array([logit(q["sampled_share"]) for q in reg["steps"]]); slope, icept = np.polyfit(x, y, 1); bias = float((logit(target) - icept) / slope)
    f = generate_one("E", fs, 20269900 + len(reg["steps"]), OUT / "calibration" / f"E_{fs}_confirm.parquet", device, customers=40, bias=bias); share = float(f["sampled_explore_share"]); ok = abs(share / target - 1) <= .15
    write(REPORTS / f"CALIBRATION_{fs}_registered_loop.json", reg)
    write(p, dict(fit_seed=fs, amendment=1, target_share=target, tolerance=.15, bias=bias, reached=ok, line=dict(slope=float(slope), intercept=float(icept)), registered_loop_last_bias=reg["bias"],
                  confirmation=dict(bias=bias, sampled_share=share, share_by_the_label_rule=f["explore_share_by_the_label_rule"], first_visit_rate_normal=f["first_visit_rate_normal"]), registered_steps=reg["steps"], customers=40, development_or_test_rows_read=0))
    print(json.dumps(dict(bias=bias, slope=float(slope), confirmation_share=share, target=target, reached=ok, rule_share=f["explore_share_by_the_label_rule"], first_visit_rate=f["first_visit_rate_normal"])))


def cmd_decode(a):
    base.OUT = OUT; base.DOCS = REPORTS; base.DECODED = dict(DECODED); base.FITS = [a.fit]; base.SEEDS = {a.fit: list(a.seeds or seeds_of(a.fit))}
    base.cmd_decode(argparse.Namespace(arms=list(a.arms or DECODED), set="v1"))
    (REPORTS / "DECODE.json").replace(REPORTS / f"DECODE_{a.fit}.json")


_TEST = None


def _init(threads):
    global _TEST
    from threadpoolctl import threadpool_limits
    import benchmarks.fraud_utility as fu
    threadpool_limits(threads); dev = pd.read_parquet(NATIVE / "prepared/validation.parquet"); fu.configure(dev); _TEST = fu.features(dev)


def _score(job):
    import benchmarks.fraud_utility as fu
    arm, fs, gs, src = job; t0 = time.time(); out = fu.evaluate(pd.read_parquet(src), _TEST, detector="stable")
    out.update(arm=arm, fit_seed=fs, generation_seed=gs, source=str(Path(src).relative_to(ROOT)), seconds=round(time.time() - t0, 1)); return out


def cmd_evaluate(a):
    from concurrent.futures import ProcessPoolExecutor
    fs = a.fit; jobs = [(arm, fs, gs, str(table_path(arm, fs, gs))) for gs in (a.seeds or seeds_of(fs)) for arm in (a.arms or list(DECODED) + list(ARMS)) if table_path(arm, fs, gs).exists()]
    stored = STORED / f"RA_{fs}"                                         # the server's RA tables: the evaluation here must give the stored numbers
    jobs += [("RA_server", fs, int(p.stem.split("_")[-1]), str(p)) for p in sorted(stored.glob("generated_validation_*.parquet"))][: (2 if a.quick else None)]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(a.threads,)) as ex:
        rows = list(ex.map(_score, jobs))
    t = pd.DataFrame(rows); REPORTS.mkdir(parents=True, exist_ok=True); t.to_csv(REPORTS / f"UTILITY_{fs}.csv", index=False)
    print(t.groupby("arm")[["history_auprc", "row_auprc"]].agg(["mean", "std", "size"]).round(4).to_string())


def cmd_summary(a):
    from scipy import stats as ss
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*.csv"))], ignore_index=True); w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="history_auprc")
    ref = pd.read_csv(ROOT / "docs/ibm_normal_impl_v1/a1/utility_detector_stable/UTILITY_ALL.csv"); ref = ref[ref.kind.eq("generation") & ref.model_name.eq("RA")]
    ref = ref.assign(fit_seed=ref.fit_seed.astype(int), generation_seed=ref.generation_seed.astype(int)).set_index(["fit_seed", "generation_seed"]).history_auprc

    def contrast(d):
        d = np.asarray(d.dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
        return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))

    res = dict(arms={k: dict(mean=float(w[k].mean()), sd=float(w[k].std(ddof=1)), n=int(w[k].notna().sum())) for k in w.columns}, contrasts={})
    for x, y in (("EA", "RA"), ("GA", "RA"), ("EA", "GA"), ("E", "R"), ("G", "R")):
        if x in w and y in w:
            res["contrasts"][f"{x}-{y}"] = dict(all=contrast(w[x] - w[y]), by_fit={str(fs): contrast((w[x] - w[y])[w.index.get_level_values(0) == fs]) for fs in sorted(set(w.index.get_level_values(0)))})
    if "RA_server" in w:
        res["evaluation_reproduces_stored"] = float((w["RA_server"] - ref.reindex(w.index)).abs().max())
    facts = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*/generation_validation_*.json"))]; f = pd.DataFrame([{k: v for k, v in x.items() if not isinstance(v, dict)} for x in facts])
    res["generation"] = {arm: {k: float(g[k].mean()) for k in ("events", "frauds", "first_visit_rate_normal", "explore_share_by_the_label_rule", "sampled_explore_share", "merchants_per_customer_median") if k in g and g[k].notna().any()} for arm, g in f.groupby("arm")}
    lab = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="frauds"); ev = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="events")
    res["paired_labels_and_lengths"] = {k: bool((lab[k] == lab["R"]).all() and (ev[k] == ev["R"]).all()) for k in lab.columns if k != "R"}
    c = res["contrasts"].get("EA-RA", {}).get("all")
    if c:
        res["verdict"] = "works" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "no gain" if c["ci95"][1] < .02 else "not decided"
    write(REPORTS / "SUMMARY.json", res); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "train", "calibrate", "calibrate2", "generate", "decode", "evaluate", "summary"]); ap.add_argument("--fit", type=int, default=20261108)
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int); ap.add_argument("--customers", type=int, default=0); ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    {"prepare": cmd_prepare, "train": cmd_train, "calibrate": cmd_calibrate, "calibrate2": cmd_calibrate2, "generate": cmd_generate, "decode": cmd_decode, "evaluate": cmd_evaluate, "summary": cmd_summary}[a.command](a)
