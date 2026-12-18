"""card_place_v1, PROTOCOL.md section 19.2: uncertainty from the sample of development customers (customer-level bootstrap).

    python -I study1_state_first/scripts/card_place_boot.py scores [--jobs 4]     # per-row scores of the registered detector for every existing table (no new table, no new fit of a generator)
    python -I study1_state_first/scripts/card_place_boot.py boot                  # B = 2000 resamples of the 240 development customers

The development table is read as in the registered evaluation (card_place_eval._init). No test file is read.
Per-row scores go to artifacts/study1/card_place_v1/boot/ (not in git); reports/BOOT_SCORES.json and reports/BOOT.json hold numbers only.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import card_place_eval as ce  # noqa: E402

BOOT = ce.OUT / "boot"; REPORTS = ce.REPORTS; FITS = ce.FITS; B = 2000; SEED = 20261213
NF = len(FITS); SUF = "" if NF == 3 else f"_{NF}runs"      # section 20: with 5 training runs the reports get the suffix _5runs (the 3-run files of section 19.2 are kept)
OURS = ["BA", "LfA", "LgA"]; RTF = ["R", "RLf", "RLg"]; SETS = ["v2", "old"]
CMP = ["CTG", "PAR"]      # section 21: with --cmp these two arms and six pairs are added (2 tables per fit, like R); reports get the suffix _cmp and the earlier files are kept
PAIRS = [("LfA", "BA"), ("LgA", "LfA"), ("LgA", "BA"), ("RLf", "R"), ("RLg", "RLf"), ("RLg", "R"), ("LfA", "R"), ("LgA", "R"), ("LfA", "RLf"), ("LgA", "RLg"), ("real_train", "LgA")]
PAIRS_CMP = [("LfA", "CTG"), ("LfA", "PAR"), ("BA", "CTG"), ("BA", "PAR"), ("R", "CTG"), ("R", "PAR")]
USE_CMP = False


def tables():
    out = []
    for arm in OURS + RTF + (CMP if USE_CMP else []):
        for i, fs in enumerate(FITS):
            for gs in (ce.seeds_of(fs) if arm in OURS else [20261100 + 10 * i, 20261101 + 10 * i]):
                p = ce.table_path(arm, fs, gs); assert p.exists(), p; out.append((arm, fs, gs, str(p)))
    return out + [("real_train", 0, 0, str(ce.TRAIN))]


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.metrics import average_precision_score
    arm, fs, gs, src = job; dest = BOOT / f"{arm}_{fs}_{gs}.npz"; tr = ce.feats_v2(pd.read_parquet(src)); t = ce._TEST; y = t.y.to_numpy(); out = dict(arm=arm, fit_seed=fs, generation_seed=gs); sc = {}
    for name in SETS:
        clf = fu.fit(tr, ce._SETS[name], detector="stable"); p = clf.predict_proba(t[ce._SETS[name]].to_numpy())[:, 1]; sc[name] = p.astype(np.float64); out[f"{name}_auprc"] = float(average_precision_score(y, p))
    np.savez_compressed(dest, **sc); return out


def cmd_scores(a):
    from concurrent.futures import ProcessPoolExecutor
    BOOT.mkdir(parents=True, exist_ok=True); jobs = [j for j in tables() if not USE_CMP or j[0] in CMP]      # --cmp: only the new tables are scored; the stored scores of the other tables (checked in BOOT_SCORES_5runs.json) are used as they are
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=ce._init, initargs=(a.threads,)) as pool:
        rows = list(pool.map(_score, jobs))
    t = pd.DataFrame(rows); ref = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))]).drop_duplicates(["arm", "fit_seed", "generation_seed"])
    m = t.merge(ref[["arm", "fit_seed", "generation_seed", "v2_auprc", "old_auprc"]], on=["arm", "fit_seed", "generation_seed"], how="left", suffixes=("", "_stored")); real = json.loads((REPORTS / "UTILITY_REAL.json").read_text())
    for s in SETS:
        m.loc[m.arm.eq("real_train"), f"{s}_auprc_stored"] = real[f"{s}_auprc"]
    assert m.v2_auprc_stored.notna().all(); worst = {s: float((m[f"{s}_auprc"] - m[f"{s}_auprc_stored"]).abs().max()) for s in SETS}
    ce._init(a.threads); t0 = ce._TEST; meta = pd.DataFrame(dict(entity_id=t0.entity_id.to_numpy(), y=t0.y.to_numpy().astype(np.int8), online=(t0[f"chan_{ce.ONLINE}"].to_numpy() == 1))); meta.to_parquet(BOOT / "meta.parquet", index=False)
    rep = dict(section=("PROTOCOL 19.2" if NF == 3 else "PROTOCOL 20") + (" + 21" if USE_CMP else ""), training_runs=NF, tables=len(t), max_abs_difference_from_the_stored_auprc=worst, same_as_the_stored_scores=bool(max(worst.values()) < 1e-9)); (REPORTS / f"BOOT_SCORES{SUF}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(json.dumps(rep))


def prep(p, y):
    """Order by score (descending, stable) and the tie-group ends that contain a positive: all that the weighted average precision needs."""
    o = np.argsort(-p, kind="stable"); ps = p[o]; end = np.r_[ps[1:] != ps[:-1], True]; grp = np.cumsum(np.r_[0, end[:-1]]); last = np.flatnonzero(end); has = np.zeros(len(last), bool); has[grp[y[o] == 1]] = True
    return o, last[has]


def stat(o, ends, w, y, cp, on, frac=.01):
    """Weighted average precision and Recall@1% by channel. Alerts = rows inside the budget round(1% of the rows), as in the registered evaluation (k = round(.01 n))."""
    ws = w[o]; cw = np.cumsum(ws); cy = np.cumsum(ws * y[o]); tp = cy[ends]; tot = cw[ends]; ap = float(np.sum(np.diff(np.r_[0.0, tp]) * np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)) / cy[-1])
    j = int(np.searchsorted(cw, round(frac * cw[-1]), side="right")); a = np.zeros(len(o)); a[o[:j]] = 1.0; wc = w * cp; wo = w * on
    return ap, float((a * wc).sum() / wc.sum()) if wc.sum() > 0 else np.nan, float((a * wo).sum() / wo.sum()) if wo.sum() > 0 else np.nan


def cmd_boot(a):
    from sklearn.metrics import average_precision_score
    meta = pd.read_parquet(BOOT / "meta.parquet"); y = meta.y.to_numpy().astype(float); online = meta.online.to_numpy(); cp = y * (~online); on = y * online; cust, inv = np.unique(meta.entity_id.to_numpy(), return_inverse=True); n = len(cust); jobs = tables()
    per = meta.assign(y=y).groupby("entity_id").y.sum(); side = dict(development_customers=int(n), development_rows=int(len(meta)), fraud_rows=int(y.sum()), card_present_fraud_rows=int(cp.sum()), online_fraud_rows=int(on.sum()), customers_with_fraud=int((per > 0).sum()), largest_share_of_fraud_rows_in_one_customer=float(per.max() / per.sum()), share_of_fraud_rows_in_the_top_5_customers=float(per.sort_values().tail(5).sum() / per.sum()))
    rng = np.random.default_rng(SEED); W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float); FI = rng.integers(0, NF, size=(B, NF)); FJ = rng.integers(0, NF, size=(B, NF)); K = ["v2_auprc", "old_auprc", "recall_cp", "recall_online"]; FC = {arm: rng.integers(0, NF, size=(B, NF)) for arm in CMP}
    val = {}; point = {}      # (arm, fit index) -> array [B, 4] = mean over that fit's tables
    acc = {}; one = np.ones(len(meta)); cnt = {}
    for arm, fs, gs, _ in jobs:
        z = np.load(BOOT / f"{arm}_{fs}_{gs}.npz"); pre = {s: prep(z[s], y) for s in SETS}; r = np.empty((B, 4)); ap0, c0, o0 = stat(*pre["v2"], one, y, cp, on); ap1 = stat(*pre["old"], one, y, cp, on)[0]
        assert abs(ap0 - average_precision_score(y, z["v2"])) < 1e-9 and abs(ap1 - average_precision_score(y, z["old"])) < 1e-9
        for b in range(B):
            w = W[b][inv]; r[b, 0], r[b, 2], r[b, 3] = stat(*pre["v2"], w, y, cp, on); r[b, 1] = stat(*pre["old"], w, y, cp, on)[0]
        k = (arm, FITS.index(fs) if fs else 0); acc[k] = acc.get(k, 0) + r; cnt[k] = cnt.get(k, 0) + 1; point[k] = point.get(k, 0) + np.array([ap0, ap1, c0, o0]); print(arm, fs, gs, flush=True)
    for k in acc:
        val[k] = acc[k] / cnt[k]; point[k] = point[k] / cnt[k]
    arms = OURS + RTF + (CMP if USE_CMP else []) + ["real_train"]; fits = lambda arm: [0] if arm == "real_train" else list(range(NF))

    def arm_i(arm):
        return np.mean([val[(arm, i)] for i in fits(arm)], axis=0)

    def arm_ii(arm):      # fits resampled too: the same draw for arms on the same backbone, another draw for the other backbone
        if arm == "real_train":
            return val[(arm, 0)]
        idx = FI if arm in OURS else FJ if arm in RTF else FC[arm]; st = np.stack([val[(arm, i)] for i in range(NF)], axis=0)      # [NF, B, 4]; CTG and PAR are separate fits: each gets its own draw (drawn after W, FI, FJ, so the earlier draws are unchanged)
        return np.mean([st[idx[:, j], np.arange(B)] for j in range(NF)], axis=0)

    def summ(x, p):
        lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=0)
        return {k: dict(point=float(p[i]), boot_mean=float(np.nanmean(x[:, i])), boot_sd=float(np.nanstd(x[:, i], ddof=1)), ci95=[float(lo[i]), float(hi[i])], share_above_0=float(np.mean(x[:, i] > 0))) for i, k in enumerate(K)}
    pt = {arm: np.mean([point[(arm, i)] for i in fits(arm)], axis=0) for arm in arms}; res = dict(section=("PROTOCOL 19.2" if NF == 3 else "PROTOCOL 20") + (" + 21" if USE_CMP else ""), training_runs=NF, replicates=B, seed=SEED, evaluation_side=side, arms_customers_only={}, arms_customers_and_fits={}, pairs_customers_only={}, pairs_customers_and_fits={})
    for arm in arms:
        res["arms_customers_only"][arm] = summ(arm_i(arm), pt[arm]); res["arms_customers_and_fits"][arm] = summ(arm_ii(arm), pt[arm])
    for x, z in PAIRS + (PAIRS_CMP if USE_CMP else []):
        res["pairs_customers_only"][f"{x}-{z}"] = summ(arm_i(x) - arm_i(z), pt[x] - pt[z]); res["pairs_customers_and_fits"][f"{x}-{z}"] = summ(arm_ii(x) - arm_ii(z), pt[x] - pt[z])
    (REPORTS / f"BOOT{SUF}.json").write_text(json.dumps(res, indent=1), encoding="utf-8"); print(json.dumps(side))
    for name in ("pairs_customers_only", "pairs_customers_and_fits"):
        print("==", name)
        for k, v in res[name].items():
            print(k, {m: (round(q["point"], 3), [round(q["ci95"][0], 3), round(q["ci95"][1], 3)], round(q["share_above_0"], 3)) for m, q in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["scores", "boot"]); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--cmp", action="store_true"); a = ap.parse_args()
    if a.cmp:
        USE_CMP = True; SUF = SUF + "_cmp"
    {"scores": cmd_scores, "boot": cmd_boot}[a.command](a)
