"""fraud_branch_v1 runner (study1_state_first/fraud_branch_v1/PROTOCOL.md). Runs on this PC (GPU environment artifacts/envs/argn_gpu).

    python -I study1_state_first/scripts/fraud_branch_run.py prepare                         # CPU: the two tables from the train table (+ held-out likelihood)
    python -I ... generate --fit 20261108 [--arms T M C] [--seeds ...]                      # GPU: adopted stack + M (repeat choice of fraud rows) and / or C (channel by category)
    python -I ... repro --fit 20261108                                                      # GPU: regenerates one R table of explore_state_v1 and compares the file hash
    python -I ... check                                                                     # CPU: fraud-row statistics of generated tables against the train table (no detector)
    python -I ... decode --fit 20261108                                                     # CPU: the adopted amount stage -> TA / MA / CA
    python -I ... evaluate --fit 20261108                                                   # CPU: registered detector on the 2013 development customers
    python -I ... summary
Arms: T = M + C, M = repeat choice only, C = channel table only. The comparison arm R / RA is the one generated on this PC in explore_state_v1
(same fits, same seeds, same device). Outputs: artifacts/study1/fraud_branch_v1 (git-ignored); small reports in study1_state_first/fraud_branch_v1/reports.
Reads train customers for the tables; the development table only in `evaluate` (the registered development evaluation); never a test file.
"""
import argparse
import json
import logging
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore_state_run as ex  # noqa: E402  (sets the paths and the engine shim; its adopted-stack assembly is repeated below, unchanged)
from explore_state_run import base, NATIVE, TABLE, ROUTED_HEADS, MM_PARAMS, CHAN_TABLE, GAP_DIR, CORE, NR, V1, V2_DOCS, digest, write, seed, tables_path, name_rare, type_rates, seeds_of  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import fraud_branch as fb  # noqa: E402

OUT = ROOT / "artifacts/study1/fraud_branch_v1"; REPORTS = ROOT / "study1_state_first/fraud_branch_v1/reports"; TABLES = OUT / "tables.json"
ARMS = ("T", "M", "C"); DECODED = {"TA": "T", "MA": "M", "CA": "C"}; FITS = (20261108, 20261109)
EXPLORE = ROOT / "artifacts/study1/explore_state_v1/runs"            # R / RA generated on this PC (explore_state_v1)


RUNS = OUT / "runs"                                                   # `--smoke` points this at OUT / "smoke" (tables looked at before registration; table statistics only)


def table_path(arm, fs, gs):
    return (EXPLORE if arm in ("R", "RA") else RUNS) / f"{arm}_{fs}" / f"generated_validation_{gs}.parquet"


def _stack(fs):
    from mostlyai.engine._workspace import Workspace
    ws = Workspace(NATIVE / "runs" / f"native_{fs}" / "workspace"); stats = ws.tgt_stats.read(); cal = json.loads((V1 / "calibration.json").read_text())
    sel = json.loads((V2_DOCS / "SIM_SELECTED.json").read_text())["selected"]; kappa, lam = float(sel["kappa"]), float(sel["lam"]); assert (kappa, lam) == (8.0, 1.0), "frozen kernel"
    codes = stats["columns"]["receiver_or_mark"]["codes"]; rho = type_rates(cal["categories"], set(map(str, codes.keys())))
    return ws, stats, cal, kappa, lam, rho


def cmd_prepare(a):
    t0 = time.time(); ws, stats, cal, kappa, lam, rho = _stack(FITS[0]); ws2 = _stack(FITS[1])[1]
    codes = {str(k): int(v) for k, v in stats["columns"]["receiver_or_mark"]["codes"].items()}; rare = codes[fb.RARE]; ccodes = {str(k): int(v) for k, v in stats["columns"]["category"]["codes"].items()}
    assert codes == {str(k): int(v) for k, v in ws2["columns"]["receiver_or_mark"]["codes"].items()} and ccodes == {str(k): int(v) for k, v in ws2["columns"]["category"]["codes"].items()}, "the two fits do not share the codes"
    cat_of_m = np.asarray(cal["cat_of_m"]); K = len(cal["categories"]); prior = kappa * rho[cat_of_m]; train = pd.read_parquet(NATIVE / "prepared/train.parquet")
    rows = fb.walk(train, codes, rare, cat_of_m, prior, K); rep = [r for r in rows if r["repeat"]]; even = [r for r in rep if r["entity_id"] % 2 == 0]; odd = [r for r in rep if r["entity_id"] % 2 == 1]
    # M: held-out likelihood of the type of a repeat fraud row (fit on even customers, scored on odd customers)
    held = {"by visit counts (adopted)": fb.loglik(odd, np.ones(K))}
    for al in fb.ALPHAS:
        held[f"type weight, alpha={al}"] = fb.loglik(odd, fb.fit_weights(even, K, al))
    n_even = np.bincount([r["type"] for r in even], minlength=K) + .5; share = n_even / n_even.sum()     # the alternative considered: type first (train share among the customer's types), then by counts within the type
    S = np.stack([r["mass"] for r in odd]); k = np.array([r["type"] for r in odd]); pc = share * (S > 0); held["type first, ignoring counts across types"] = float(np.log(np.clip(pc[np.arange(len(k)), k] / pc.sum(1), 1e-12, None)).mean())
    alpha = max(fb.ALPHAS, key=lambda x: held[f"type weight, alpha={x}"]); w = fb.fit_weights(rep, K, alpha); w_code = w[cat_of_m]; w_code[rare] = 1.0
    n = np.bincount([r["type"] for r in rep], minlength=K); order = np.argsort(-n)
    # C: held-out likelihood of the channel of a fraud row
    f = fb.fraud_rows(train); fe, fo = f[f.entity_id % 2 == 0], f[f.entity_id % 2 == 1]; _, two_e = fb.channel_table(fe, 1.0); heldc = {"two cells (adopted)": fb.channel_loglik(fo, {}, two_e)}
    for kc in fb.KAPPAS:
        heldc[f"category x new/repeat, kappa={kc}"] = fb.channel_loglik(fo, fb.channel_table(fe, kc)[0], two_e)
    kc = max(fb.KAPPAS, key=lambda x: heldc[f"category x new/repeat, kappa={x}"]); state = json.loads(CHAN_TABLE.read_text())["table"]; table, two = fb.channel_table(f, kc, two=(float(state[0]), float(state[1])))
    mat = np.tile(np.asarray(two)[:, None], (1, len(ccodes)))
    for (r, c), p in table.items():
        if c in ccodes:
            mat[r, ccodes[c]] = p
    OUT.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    write(TABLES, dict(fraud_repeat_weight=w_code.tolist(), fraud_channel_by_category=mat.tolist(), alpha=alpha, kappa_c=kc, type_weight=w.tolist(), categories=cal["categories"], category_codes=ccodes))
    rep_report = dict(fraud_rows=len(rows), repeat_fraud_rows=len(rep), held_out=dict(fit_rows=len(even), scored_rows=len(odd), mean_log_likelihood_of_the_type=held), alpha=alpha,
                      types=[dict(type=cal["categories"][i], repeat_fraud_rows=int(n[i]), weight=float(w[i])) for i in order[:25]],
                      everyday_types={c: float(w[cal["categories"].index(c)]) for c in ("5411", "5499", "5541", "5812", "5912", "5814") if c in cal["categories"]})
    g = f.groupby(["rep", "cat"]).on.agg(["mean", "size"]); big = g[g["size"] >= 10]
    ch_report = dict(fraud_rows=int(len(f)), held_out=dict(fit_rows=int(len(fe)), scored_rows=int(len(fo)), mean_log_likelihood_of_the_channel=heldc), kappa_c=kc, two_cells_adopted=[float(x) for x in state],
                     cells_with_10_rows=[dict(repeat=int(r), category=c, rows=int(s), online_real=float(m), online_table=float(table[(int(r), c)])) for (r, c), (m, s) in zip(big.index, big.to_numpy())])
    write(REPORTS / "PREPARE.json", dict(repeat_choice=rep_report, channel=ch_report, seconds=round(time.time() - t0, 1), development_or_test_rows_read=0, tables_sha256=digest(TABLES)))
    print(json.dumps(dict(M=held, alpha=alpha, C=heldc, kappa_c=kc), indent=1)); print(pd.DataFrame(rep_report["types"]).round(3).to_string()); print(rep_report["everyday_types"])


def generate_one(arm, fs, gs, dest, device):
    """One generation of the adopted stack (arm R of ibm_normal_impl_v1, as assembled in explore_state_run.generate_one) with the tables of this experiment."""
    from mostlyai.engine import generate as engine_generate
    from benchmarks.argn_generation_module import generation_module
    from benchmarks.argn_routed_heads import attach_routed_heads
    from benchmarks.argn_merchant_memory import merchant_module
    from benchmarks.argn_run_gap import gap_module
    from benchmarks.argn_merchant_attr import attr_module
    from benchmarks.argn_stay import stay_module
    ws, stats, cal, kappa, lam, rho = _stack(fs); wsdir = NATIVE / "runs" / f"native_{fs}" / "workspace"; weights = digest(ws.model_tabular_weights_path)
    table = json.loads(TABLE.read_text()); mm = json.loads(MM_PARAMS.read_text()); gap_params = json.loads((GAP_DIR / f"gap_tables_{fs}.json").read_text()); stay = json.loads((NR / "tables_v2.json").read_text())["stay"]
    tables = dict(np.load(tables_path(fs))); state_table = json.loads(CHAN_TABLE.read_text())["table"]; T = json.loads(TABLES.read_text()) if arm != "R" else {}
    calib = dict(cat_of_m=cal["cat_of_m"], p_cat_novel=cal["p_cat_novel_pos"], rare_no_repeat=True, prior=(kappa * rho[np.asarray(cal["cat_of_m"])]).tolist(), lam=lam)
    if arm in ("T", "M"):
        calib["fraud_repeat_weight"] = T["fraud_repeat_weight"]
    fcc = T["fraud_channel_by_category"] if arm in ("T", "C") else None
    ctx = pd.read_parquet(NATIVE / "prepared/validation_context.parquet")
    head_path = ROUTED_HEADS / f"routed_subst_{fs}" / "heads.pt"; head_state = torch.load(head_path, map_location="cpu", weights_only=True)
    seed(gs); t0 = time.monotonic(); infos = {}
    with ExitStack() as st:
        infos["base"] = st.enter_context(generation_module(stats, table, label_first=True, head_state=head_state, attach=lambda m: attach_routed_heads(m, stats)))
        infos["merchant"] = st.enter_context(merchant_module(stats, mm, arm="full", calibration=calib))
        infos["stay"] = st.enter_context(stay_module(stats, stay))
        infos["gap"] = st.enter_context(gap_module(stats, gap_params, "table_kind"))
        infos["attr"] = st.enter_context(attr_module(stats, tables, state_table, "attr_all", fraud_channel_by_category=fcc))
        engine_generate(ctx_data=ctx, device=device, workspace_dir=wsdir)
    raw = pd.read_parquet(wsdir / "SyntheticData"); d = raw.rename(columns={"customer_id": "entity_id"}).copy(); d["event_index"] = d.groupby("entity_id", sort=False).cumcount(); d.loc[d.event_index.eq(0), "gap"] = np.nan
    d = d[["entity_id", "event_index", *CORE]]; d, named = name_rare(d); dest.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(dest, index=False); assert digest(ws.model_tabular_weights_path) == weights
    lab = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int); fr = d[lab.eq(1)]; new = ~d.duplicated(["entity_id", "receiver_or_mark"])
    facts = dict(arm=arm, fit_seed=fs, generation_seed=gs, device=device, seconds=round(time.monotonic() - t0, 1), events=int(len(d)), customers=int(d.entity_id.nunique()), frauds=int(lab.sum()),
                 merchants_per_customer_median=float(d.groupby("entity_id").receiver_or_mark.nunique().median()), first_visit_rate_normal=float(new[lab.eq(0)].mean()), first_visit_rate_fraud=float(new[lab.eq(1)].mean()),
                 fraud_online=float(fr.use_chip.astype(str).eq(fb.ONLINE).mean()), rare_rows_named=named, base_weights_sha256=weights, heads_sha256=digest(head_path),
                 tables_sha256=digest(TABLES) if arm != "R" else None, modules=infos, sha256=digest(dest))
    write(dest.parent / f"generation_validation_{gs}.json", facts)
    return facts


def cmd_generate(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"; fs = a.fit
    for arm in (a.arms or ARMS):
        assert arm in ARMS
        for gs in (a.seeds or seeds_of(fs)):
            dest = table_path(arm, fs, gs)
            if dest.exists():
                continue
            f = generate_one(arm, fs, gs, dest, device)
            print(f"GENERATED {arm} {fs} {gs}: events={f['events']} frauds={f['frauds']} fraud online={f['fraud_online']:.3f} fraud first visit={f['first_visit_rate_fraud']:.3f} {f['seconds']}s", flush=True)


def cmd_repro(a):
    """Is a generation on this PC reproducible? Regenerates one R table of explore_state_v1 and compares the file hash with the stored one."""
    device = "cuda" if torch.cuda.is_available() else "cpu"; fs = a.fit; gs = (a.seeds or seeds_of(fs))[0]; dest = OUT / "repro" / f"R_{fs}_{gs}.parquet"
    f = generate_one("R", fs, gs, dest, device); old = json.loads((EXPLORE / f"R_{fs}" / f"generation_validation_{gs}.json").read_text()); a_, b_ = pd.read_parquet(dest), pd.read_parquet(EXPLORE / f"R_{fs}" / f"generated_validation_{gs}.parquet")
    same_rows = len(a_) == len(b_) and bool((a_.event_is_fraud.astype(str).to_numpy() == b_.event_is_fraud.astype(str).to_numpy()).all())
    res = dict(fit_seed=fs, generation_seed=gs, device=device, sha256_now=f["sha256"], sha256_stored=old["sha256"], identical_file=f["sha256"] == old["sha256"], same_lengths_and_labels=same_rows,
               same_merchants=float((a_.receiver_or_mark.astype(str).to_numpy() == b_.receiver_or_mark.astype(str).to_numpy()).mean()) if len(a_) == len(b_) else None)
    write(REPORTS / f"REPRO_{fs}.json", res); print(json.dumps(res))


def cmd_check(a):
    """Fraud-row statistics of generated tables against the train table. No detector, no development or test table."""
    def prep(d):
        d = d.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); d["y"] = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int)
        d["on"] = d.use_chip.astype(str).eq(fb.ONLINE).astype(int); d["rep"] = d.duplicated(["entity_id", "receiver_or_mark"]).astype(int); d["cat"] = d.category.astype(str); return d[d.y.eq(1)]

    def tv(x, y):
        return float(.5 * x.subtract(y, fill_value=0).abs().sum())

    def desc(f, ref=None):
        out = dict(fraud_rows=int(len(f)), repeat_share=float(f.rep.mean()), online=float(f.on.mean()), online_first_visit=float(f[f.rep.eq(0)].on.mean()), online_repeat=float(f[f.rep.eq(1)].on.mean()),
                   online_frauds_in_5411_5812=float(f[f.on.eq(1)].cat.isin(("5411", "5812")).mean()), swipe_frauds_in_5300_5310_5411=float(f[f.on.eq(0)].cat.isin(("5300", "5310", "5411")).mean()),
                   repeat_frauds_in_everyday_types=float(f[f.rep.eq(1)].cat.isin(("5411", "5499", "5541", "5812")).mean()), repeat_frauds_in_4829_5300_5311=float(f[f.rep.eq(1)].cat.isin(("4829", "5300", "5311")).mean()))
        if ref is not None:
            out.update(tv_category=tv(ref.cat.value_counts(normalize=True), f.cat.value_counts(normalize=True)), tv_category_repeat=tv(ref[ref.rep.eq(1)].cat.value_counts(normalize=True), f[f.rep.eq(1)].cat.value_counts(normalize=True)),
                       tv_category_first_visit=tv(ref[ref.rep.eq(0)].cat.value_counts(normalize=True), f[f.rep.eq(0)].cat.value_counts(normalize=True)), tv_category_and_channel=tv(ref.groupby(["cat", "on"]).size() / len(ref), f.groupby(["cat", "on"]).size() / len(f)))
        return out
    real = prep(pd.read_parquet(NATIVE / "prepared/train.parquet")); res = dict(real_train=desc(real)); rows = []
    for arm in (a.arms or ["R", *ARMS]):
        for fs in FITS:
            for gs in (a.seeds or seeds_of(fs)):
                p = table_path(arm, fs, gs)
                if p.exists():
                    rows.append(dict(arm=arm, fit_seed=fs, generation_seed=gs, **desc(prep(pd.read_parquet(p)), real)))
    t = pd.DataFrame(rows); res["arms"] = {arm: dict(tables=int(len(g)), **g.drop(columns=["arm", "fit_seed", "generation_seed"]).mean().to_dict()) for arm, g in t.groupby("arm")}
    # what a table of the same size drawn from the real fraud rows gives (the floor of the distances)
    k = int(t.fraud_rows.mean()) if len(t) else 400; res["floor_of_distances"] = pd.DataFrame([{q: v for q, v in desc(real.sample(k, replace=True, random_state=i), real).items() if q.startswith("tv_")} for i in range(20)]).mean().to_dict()
    lab = {(r.fit_seed, r.generation_seed, r.arm): r.fraud_rows for r in t.itertuples()}; res["fraud_rows_equal_to_R"] = {arm: bool(all(lab[(f_, g_, arm)] == lab.get((f_, g_, "R")) for (f_, g_, x) in lab if x == arm)) for arm in t.arm.unique() if arm != "R"}
    write(REPORTS / ("CHECK_SMOKE.json" if a.smoke else "CHECK.json"), res); print(res["fraud_rows_equal_to_R"]); pd.set_option("display.width", 250); print(pd.DataFrame({"real_train": res["real_train"], **res["arms"], "floor": res["floor_of_distances"]}).round(3).to_string())


def cmd_decode(a):
    base.OUT = OUT; base.DOCS = REPORTS; base.DECODED = dict(DECODED); base.FITS = [a.fit]; base.SEEDS = {a.fit: list(a.seeds or seeds_of(a.fit))}
    base.cmd_decode(argparse.Namespace(arms=list(a.arms or DECODED), set="v1"))
    (REPORTS / "DECODE.json").replace(REPORTS / f"DECODE_{a.fit}.json")


def cmd_evaluate(a):
    """The registered development evaluation (explore_state_run._score: fraud_utility.evaluate, detector `stable`, the 2013 development customers)."""
    from concurrent.futures import ProcessPoolExecutor
    fs = a.fit; jobs = [(arm, fs, gs, str(table_path(arm, fs, gs))) for gs in (a.seeds or seeds_of(fs)) for arm in (a.arms or ["RA", *DECODED]) if table_path(arm, fs, gs).exists()]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=ex._init, initargs=(a.threads,)) as pool:
        rows = list(pool.map(ex._score, jobs))
    t = pd.DataFrame(rows); REPORTS.mkdir(parents=True, exist_ok=True); t.to_csv(REPORTS / f"UTILITY_{fs}.csv", index=False)
    print(t.groupby("arm")[["history_auprc", "row_auprc"]].agg(["mean", "std", "size"]).round(4).to_string())


def cmd_summary(a):
    from scipy import stats as ss
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*.csv"))], ignore_index=True); w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="history_auprc")
    old = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "study1_state_first/explore_state_v1/reports").glob("UTILITY_*.csv"))], ignore_index=True); old = old[old.arm.eq("RA")].set_index(["fit_seed", "generation_seed"]).history_auprc

    def contrast(d):
        d = np.asarray(d.dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
        return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))

    res = dict(arms={k: dict(mean=float(w[k].mean()), sd=float(w[k].std(ddof=1)), n=int(w[k].notna().sum())) for k in w.columns}, contrasts={})
    for x, y in (("TA", "RA"), ("MA", "RA"), ("CA", "RA"), ("TA", "MA"), ("TA", "CA")):
        if x in w and y in w:
            res["contrasts"][f"{x}-{y}"] = dict(all=contrast(w[x] - w[y]), by_fit={str(fs): contrast((w[x] - w[y])[w.index.get_level_values(0) == fs]) for fs in sorted(set(w.index.get_level_values(0)))})
    res["RA_equals_the_numbers_of_explore_state_v1"] = float((w["RA"] - old.reindex(w.index)).abs().max())
    facts = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*/generation_validation_*.json"))] + [json.loads(p.read_text()) for fs in FITS for p in sorted((EXPLORE / f"R_{fs}").glob("generation_validation_*.json"))]
    f = pd.DataFrame([{k: v for k, v in x.items() if not isinstance(v, dict)} for x in facts]); lab = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="frauds"); ev = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="events")
    res["paired_labels_and_lengths"] = {k: bool((lab[k] == lab["R"]).all() and (ev[k] == ev["R"]).all()) for k in lab.columns if k != "R"}
    res["generation"] = {arm: {k: float(g[k].mean()) for k in ("events", "frauds", "fraud_online", "first_visit_rate_fraud", "first_visit_rate_normal", "merchants_per_customer_median") if k in g and g[k].notna().any()} for arm, g in f.groupby("arm")}
    c = res["contrasts"].get("TA-RA", {}).get("all")
    if c and c["n"] == 24:
        res["verdict"] = "works" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "no gain" if c["ci95"][1] < .02 else "not decided"
    write(REPORTS / "SUMMARY.json", res); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "generate", "repro", "check", "decode", "evaluate", "summary"]); ap.add_argument("--fit", type=int, default=20261108)
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    if a.smoke:
        assert a.command in ("generate", "check"); RUNS = OUT / "smoke"
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    {"prepare": cmd_prepare, "generate": cmd_generate, "repro": cmd_repro, "check": cmd_check, "decode": cmd_decode, "evaluate": cmd_evaluate, "summary": cmd_summary}[a.command](a)
