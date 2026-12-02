"""habit_scorer_v1 runner (study1_state_first/habit_scorer_v1/PROTOCOL.md). Runs on this PC (GPU environment artifacts/envs/argn_gpu).

    python -I study1_state_first/scripts/habit_scorer_run.py prepare                  # CPU: trains the scorer on the train table (+ held-out likelihood)
    python -I ... generate --fit 20261108 [--arms H P] [--seeds ...] [--smoke]       # GPU: adopted stack (T of fraud_branch_v1) with part M replaced by the trained scorer
    python -I ... check [--smoke]                                                     # CPU: fraud-row statistics of generated tables against the train table (no detector)
    python -I ... decode --fit 20261108 ; evaluate --fit 20261108 ; summary
Arms: H = trained scorer with all features, P = trained scorer with the type bias and the owner's habit only (no memory of the fraud rows, no recency).
Comparison arm T / TA = the adopted stack, generated on this PC in fraud_branch_v1 (same fits, same seeds, same device).
Outputs: artifacts/study1/habit_scorer_v1 (git-ignored); small reports in study1_state_first/habit_scorer_v1/reports.
Reads train customers for the scorer; the development table only in `evaluate` (the registered development evaluation); never a test file.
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
import fraud_branch_run as fr  # noqa: E402
from fraud_branch_run import ex, base, NATIVE, TABLE, ROUTED_HEADS, MM_PARAMS, CHAN_TABLE, GAP_DIR, CORE, NR, digest, write, seed, tables_path, name_rare, seeds_of  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import fraud_branch as fb  # noqa: E402
import habit_scorer as hs  # noqa: E402

OUT = ROOT / "artifacts/study1/habit_scorer_v1"; REPORTS = ROOT / "study1_state_first/habit_scorer_v1/reports"; SCORER = OUT / "scorer.json"
ARMS = ("H", "P"); DECODED = {"HA": "H", "PA": "P"}; FITS = (20261108, 20261109); USE = {"H": [0, 1, 2, 3, 4, 5], "P": [0, 1]}
ADOPTED = ROOT / "artifacts/study1/fraud_branch_v1/runs"             # T / TA generated on this PC (fraud_branch_v1) = the adopted stack
RUNS = OUT / "runs"


def table_path(arm, fs, gs):
    return (ADOPTED if arm in ("T", "TA") else RUNS) / f"{arm}_{fs}" / f"generated_validation_{gs}.parquet"


def _train_rows():
    ws, stats, cal, kappa, lam, rho = fr._stack(FITS[0]); codes = {str(k): int(v) for k, v in stats["columns"]["receiver_or_mark"]["codes"].items()}; rare = codes[fb.RARE]
    cat_of_m = np.asarray(cal["cat_of_m"]); K = len(cal["categories"]); prior = kappa * rho[cat_of_m]; train = pd.read_parquet(NATIVE / "prepared/train.parquet")
    return train, codes, rare, cat_of_m, K, prior, cal


def cmd_prepare(a):
    t0 = time.time(); train, codes, rare, cat_of_m, K, prior, cal = _train_rows(); rows = hs.walk(train, codes, rare, cat_of_m, prior)
    even = [r for r in rows if r["entity_id"] % 2 == 0]; odd = [r for r in rows if r["entity_id"] % 2 == 1]
    old = fb.walk(train, codes, rare, cat_of_m, prior, K); w = fb.fit_weights([r for r in old if r["repeat"] and r["entity_id"] % 2 == 0], K, 1.0)
    held = {"uniform over the known merchants": float(np.mean([-np.log(len(r["cand"])) for r in odd])), "by visit counts (R)": hs.loglik_counts(odd), "visit counts x type weight (M, adopted)": hs.loglik_counts(odd, w)}
    grid = {}
    for name, use in hs.FEATURE_SETS.items():
        grid[name] = {str(l2): hs.loglik(odd, hs.fit(even, K, l2, use=use, with_type="no type" not in name)) for l2 in hs.L2S}
    scorers = {}
    for arm, name in (("H", "full"), ("P", "type+habit")):
        l2 = max(hs.L2S, key=lambda x: grid[name][str(x)]); p = hs.fit(rows, K, l2, use=USE[arm]); b = np.asarray(p["bias"]); bc = b[cat_of_m]; bc[rare] = 0.0
        scorers[arm] = dict(theta=p["theta"], bias=p["bias"], bias_code=bc.tolist(), l2=l2, features=name)
    OUT.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True); write(SCORER, dict(scorers=scorers, categories=cal["categories"]))
    b = np.asarray(scorers["H"]["bias"]); o = np.argsort(-b); n = np.bincount(np.concatenate([[r["type"][r["chosen"]]] for r in rows]), minlength=K)
    rep = dict(repeat_fraud_rows=len(rows), fit_rows=len(even), scored_rows=len(odd), mean_candidates=float(np.mean([len(r["cand"]) for r in rows])), held_out_mean_log_likelihood_of_the_merchant=held, scorer_by_feature_set_and_l2=grid,
               feature_names=["log1p(visits in normal rows)", "1[visited in a normal row]", "log1p(visits in earlier fraud rows)", "1[visited in an earlier fraud row]", "that x log1p(earlier fraud rows of the card)", "-log(rows since the last visit)"],
               chosen={k: dict(l2=v["l2"], features=v["features"], theta=v["theta"]) for k, v in scorers.items()},
               type_bias_H=dict(highest=[dict(type=cal["categories"][i], bias=float(b[i]), repeat_fraud_rows=int(n[i])) for i in o[:10]], lowest=[dict(type=cal["categories"][i], bias=float(b[i]), repeat_fraud_rows=int(n[i])) for i in o[-10:]]),
               seconds=round(time.time() - t0, 1), development_or_test_rows_read=0, scorer_sha256=digest(SCORER))
    write(REPORTS / "PREPARE.json", rep); print(json.dumps({k: rep[k] for k in ("held_out_mean_log_likelihood_of_the_merchant", "scorer_by_feature_set_and_l2", "chosen")}, indent=1))


def generate_one(arm, fs, gs, dest, device):
    """One generation of the adopted stack (arm T of fraud_branch_v1, assembled as in fraud_branch_run.generate_one) with part M replaced by the trained scorer."""
    from mostlyai.engine import generate as engine_generate
    from benchmarks.argn_generation_module import generation_module
    from benchmarks.argn_routed_heads import attach_routed_heads
    from benchmarks.argn_merchant_memory import merchant_module
    from benchmarks.argn_run_gap import gap_module
    from benchmarks.argn_merchant_attr import attr_module
    from benchmarks.argn_stay import stay_module
    ws, stats, cal, kappa, lam, rho = fr._stack(fs); wsdir = NATIVE / "runs" / f"native_{fs}" / "workspace"; weights = digest(ws.model_tabular_weights_path)
    table = json.loads(TABLE.read_text()); mm = json.loads(MM_PARAMS.read_text()); gap_params = json.loads((GAP_DIR / f"gap_tables_{fs}.json").read_text()); stay = json.loads((NR / "tables_v2.json").read_text())["stay"]
    tables = dict(np.load(tables_path(fs))); state_table = json.loads(CHAN_TABLE.read_text())["table"]; T = json.loads(fr.TABLES.read_text()); sc = json.loads(SCORER.read_text())["scorers"][arm]
    calib = dict(cat_of_m=cal["cat_of_m"], p_cat_novel=cal["p_cat_novel_pos"], rare_no_repeat=True, prior=(kappa * rho[np.asarray(cal["cat_of_m"])]).tolist(), lam=lam,
                 fraud_scorer=dict(theta=sc["theta"], bias_code=sc["bias_code"], features=hs.features))
    ctx = pd.read_parquet(NATIVE / "prepared/validation_context.parquet")
    head_path = ROUTED_HEADS / f"routed_subst_{fs}" / "heads.pt"; head_state = torch.load(head_path, map_location="cpu", weights_only=True)
    seed(gs); t0 = time.monotonic(); infos = {}
    with ExitStack() as st:
        infos["base"] = st.enter_context(generation_module(stats, table, label_first=True, head_state=head_state, attach=lambda m: attach_routed_heads(m, stats)))
        infos["merchant"] = st.enter_context(merchant_module(stats, mm, arm="full", calibration=calib))
        infos["stay"] = st.enter_context(stay_module(stats, stay))
        infos["gap"] = st.enter_context(gap_module(stats, gap_params, "table_kind"))
        infos["attr"] = st.enter_context(attr_module(stats, tables, state_table, "attr_all", fraud_channel_by_category=T["fraud_channel_by_category"]))
        engine_generate(ctx_data=ctx, device=device, workspace_dir=wsdir)
    raw = pd.read_parquet(wsdir / "SyntheticData"); d = raw.rename(columns={"customer_id": "entity_id"}).copy(); d["event_index"] = d.groupby("entity_id", sort=False).cumcount(); d.loc[d.event_index.eq(0), "gap"] = np.nan
    d = d[["entity_id", "event_index", *CORE]]; d, named = name_rare(d); dest.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(dest, index=False); assert digest(ws.model_tabular_weights_path) == weights
    lab = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int); frd = d[lab.eq(1)]; new = ~d.duplicated(["entity_id", "receiver_or_mark"])
    facts = dict(arm=arm, fit_seed=fs, generation_seed=gs, device=device, seconds=round(time.monotonic() - t0, 1), events=int(len(d)), customers=int(d.entity_id.nunique()), frauds=int(lab.sum()),
                 merchants_per_customer_median=float(d.groupby("entity_id").receiver_or_mark.nunique().median()), first_visit_rate_normal=float(new[lab.eq(0)].mean()), first_visit_rate_fraud=float(new[lab.eq(1)].mean()),
                 fraud_online=float(frd.use_chip.astype(str).eq(fb.ONLINE).mean()), rare_rows_named=named, base_weights_sha256=weights, heads_sha256=digest(head_path),
                 tables_sha256=digest(fr.TABLES), scorer_sha256=digest(SCORER), modules=infos, sha256=digest(dest))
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
            print(f"GENERATED {arm} {fs} {gs}: events={f['events']} frauds={f['frauds']} fraud online={f['fraud_online']:.3f} fraud first visit={f['first_visit_rate_fraud']:.3f} scorer rows={f['modules']['merchant']['counter'].get('scorer_rows')} {f['seconds']}s", flush=True)


def _fraud_stats(d):
    """Per fraud row of a table (merchants by name): whose merchant it goes to and how strong a habit that merchant is for the owner."""
    d = d.sort_values(["entity_id", "event_index"], kind="stable"); y = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int); d = d[d.entity_id.isin(d.entity_id[y.eq(1)].unique())]
    y = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy(); m = d.receiver_or_mark.astype(str).to_numpy(); ent = d.entity_id.to_numpy(); cat = d.category.astype(str).to_numpy(); rows = []; prev = None
    for i in range(len(d)):
        if ent[i] != prev:
            prev = ent[i]; no = {}; ni = {}; tn = 0
        if y[i]:
            a_, b_ = no.get(m[i], 0), ni.get(m[i], 0); top = max(no.values()) if no else 0
            rows.append(dict(cat=cat[i], n_owner=a_, n_intr=b_, share=a_ / tn if tn else 0.0, top=float(a_ == top and a_ > 0), kind="new" if a_ + b_ == 0 else "fraud_only" if a_ == 0 else "owner_only" if b_ == 0 else "both"))
            ni[m[i]] = b_ + 1
        else:
            no[m[i]] = no.get(m[i], 0) + 1; tn += 1
    return pd.DataFrame(rows)


def _desc(f, ref=None):
    rep = f[f.kind.ne("new")]; own = f[f.n_owner.gt(0)]
    out = dict(fraud_rows=int(len(f)), repeat_share=float(f.kind.ne("new").mean()), at_a_merchant_of_normal_rows=float(f.n_owner.gt(0).mean()), at_a_merchant_of_earlier_fraud_rows=float(f.n_intr.gt(0).mean()),
               at_a_merchant_of_earlier_fraud_rows_only=float(f.kind.eq("fraud_only").mean()),
               owner_visits_of_the_chosen_merchant_median=float(own.n_owner.median()) if len(own) else np.nan, owner_visits_mean_log1p=float(np.log1p(own.n_owner).mean()) if len(own) else np.nan,
               owner_share_of_the_chosen_merchant_mean=float(own.share.mean()) if len(own) else np.nan, chosen_is_the_owners_most_visited=float(own.top.mean()) if len(own) else np.nan,
               repeat_frauds_in_everyday_types=float(rep.cat.isin(("5411", "5499", "5541", "5812")).mean()), repeat_frauds_in_4829_5300_5311=float(rep.cat.isin(("4829", "5300", "5311")).mean()))
    if ref is not None:
        r2 = ref[ref.kind.ne("new")]; out["tv_category_repeat"] = float(.5 * r2.cat.value_counts(normalize=True).subtract(rep.cat.value_counts(normalize=True), fill_value=0).abs().sum())
        out["tv_category"] = float(.5 * ref.cat.value_counts(normalize=True).subtract(f.cat.value_counts(normalize=True), fill_value=0).abs().sum())
    return out


def cmd_check(a):
    """Fraud-row statistics of generated tables against the train table. No detector, no development or test table."""
    real = _fraud_stats(pd.read_parquet(NATIVE / "prepared/train.parquet")); res = dict(real_train=_desc(real)); rows = []; facts = {}
    for arm in (a.arms or ["T", *ARMS]):
        for fs in FITS:
            for gs in (a.seeds or seeds_of(fs)):
                p = table_path(arm, fs, gs)
                if p.exists():
                    d = pd.read_parquet(p); rows.append(dict(arm=arm, fit_seed=fs, generation_seed=gs, **_desc(_fraud_stats(d), real))); facts[(fs, gs, arm)] = (len(d), int(pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).sum()))
    t = pd.DataFrame(rows); res["arms"] = {arm: dict(tables=int(len(g)), **g.drop(columns=["arm", "fit_seed", "generation_seed"]).mean().to_dict()) for arm, g in t.groupby("arm")}
    k = int(t.fraud_rows.mean()) if len(t) else 400; res["floor_of_distances"] = pd.DataFrame([{q: v for q, v in _desc(real.sample(k, replace=True, random_state=i), real).items() if q.startswith("tv_")} for i in range(20)]).mean().to_dict()
    res["lengths_and_fraud_rows_equal_to_T"] = {arm: bool(all(facts[(f_, g_, arm)] == facts.get((f_, g_, "T")) for (f_, g_, x) in facts if x == arm)) for arm in t.arm.unique() if arm != "T"}
    write(REPORTS / ("CHECK_SMOKE.json" if a.smoke else "CHECK.json"), res); print(res["lengths_and_fraud_rows_equal_to_T"]); pd.set_option("display.width", 250); print(pd.DataFrame({"real_train": res["real_train"], **res["arms"], "floor": res["floor_of_distances"]}).round(3).to_string())


def _patch():
    fr.OUT = OUT; fr.REPORTS = REPORTS; fr.DECODED = dict(DECODED); fr.table_path = table_path


def cmd_decode(a):
    _patch(); fr.cmd_decode(a)


def cmd_evaluate(a):
    """The registered development evaluation (explore_state_run._score: fraud_utility.evaluate, detector `stable`, the 2013 development customers)."""
    _patch(); a.arms = a.arms or ["TA", *DECODED]; fr.cmd_evaluate(a)


def cmd_summary(a):
    from scipy import stats as ss
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*.csv"))], ignore_index=True); w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="history_auprc")
    old = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "study1_state_first/fraud_branch_v1/reports").glob("UTILITY_*.csv"))], ignore_index=True); old = old[old.arm.eq("TA")].set_index(["fit_seed", "generation_seed"]).history_auprc

    def contrast(d):
        d = np.asarray(d.dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
        return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))

    res = dict(arms={k: dict(mean=float(w[k].mean()), sd=float(w[k].std(ddof=1)), n=int(w[k].notna().sum())) for k in w.columns}, contrasts={})
    for x, y in (("HA", "TA"), ("PA", "TA"), ("HA", "PA")):
        if x in w and y in w:
            res["contrasts"][f"{x}-{y}"] = dict(all=contrast(w[x] - w[y]), by_fit={str(fs): contrast((w[x] - w[y])[w.index.get_level_values(0) == fs]) for fs in sorted(set(w.index.get_level_values(0)))})
    res["TA_equals_the_numbers_of_fraud_branch_v1"] = float((w["TA"] - old.reindex(w.index)).abs().max())
    facts = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/generation_validation_*.json"))] + [json.loads(p.read_text()) for fs in FITS for p in sorted((ADOPTED / f"T_{fs}").glob("generation_validation_*.json"))]
    f = pd.DataFrame([{**{k: v for k, v in x.items() if not isinstance(v, dict)}, "scorer_rows": x["modules"]["merchant"]["counter"].get("scorer_rows")} for x in facts]); lab = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="frauds"); ev = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="events")
    res["paired_labels_and_lengths"] = {k: bool((lab[k] == lab["T"]).all() and (ev[k] == ev["T"]).all()) for k in lab.columns if k != "T"}
    res["generation"] = {arm: {k: float(g[k].mean()) for k in ("events", "frauds", "fraud_online", "first_visit_rate_fraud", "first_visit_rate_normal", "merchants_per_customer_median", "scorer_rows") if k in g and g[k].notna().any()} for arm, g in f.groupby("arm")}
    c = res["contrasts"].get("HA-TA", {}).get("all")
    if c and c["n"] == 24:
        res["verdict"] = "works" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "no gain" if c["ci95"][1] < .02 else "not decided"
    write(REPORTS / "SUMMARY.json", res); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "generate", "check", "decode", "evaluate", "summary"]); ap.add_argument("--fit", type=int, default=20261108)
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    if a.smoke:
        assert a.command in ("generate", "check"); RUNS = OUT / "smoke"
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    {"prepare": cmd_prepare, "generate": cmd_generate, "check": cmd_check, "decode": cmd_decode, "evaluate": cmd_evaluate, "summary": cmd_summary}[a.command](a)
