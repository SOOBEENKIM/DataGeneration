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
ABL = ["LncA", "LnfA", "LnpA"]      # section 23: with --abl only BA, LfA and these three arms are read (same backbone and fits, 12 tables per fit); reports get the suffix _abl and the earlier files are kept
PAIRS_ABL = [("LfA", "BA"), ("LfA", "LncA"), ("LfA", "LnfA"), ("LfA", "LnpA"), ("LncA", "BA"), ("LnfA", "BA"), ("LnpA", "BA")]
USE_ABL = False
DET = "stable"      # section 22: --detector logistic scores the same tables with the second detector; its files get their own folder and the suffix _logistic, the files of `stable` are kept


def tables():
    out = []
    for arm in (["BA", "LfA"] + ABL if USE_ABL else OURS + RTF + (CMP if USE_CMP else [])):
        for i, fs in enumerate(FITS):
            for gs in (ce.seeds_of(fs) if arm in OURS + ABL else [20261100 + 10 * i, 20261101 + 10 * i]):
                p = ce.table_path(arm, fs, gs); assert p.exists(), p; out.append((arm, fs, gs, str(p)))
    return out + ([] if USE_ABL else [("real_train", 0, 0, str(ce.TRAIN))])


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.metrics import average_precision_score
    import time, warnings
    from sklearn.exceptions import ConvergenceWarning
    arm, fs, gs, src, det, folder = job; dest = Path(folder) / f"{arm}_{fs}_{gs}.npz"; t0 = time.time(); tr = ce.feats_v2(pd.read_parquet(src)); t = ce._TEST; y = t.y.to_numpy(); out = dict(arm=arm, fit_seed=fs, generation_seed=gs); sc = {}
    for name in SETS:
        cols = ce._SETS[name]; X = t[cols].to_numpy()
        if det == "stable":
            clf = fu.fit(tr, cols, detector="stable"); p = clf.predict_proba(X)[:, 1]
        else:      # section 22: the fixed settings of benchmarks/fraud_utility.py; missing values -> 0 as in that file
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always"); clf = fu.fit(tr, cols, detector=det); p = clf.predict_proba(np.nan_to_num(X.astype(float), nan=0.0))[:, 1]
            out[f"{name}_convergence_warning"] = int(any(issubclass(x.category, ConvergenceWarning) for x in w)); online = t[f"chan_{ce.ONLINE}"].to_numpy() == 1; k = int(round(.01 * len(t)))
            al = np.zeros(len(t), bool); al[np.argsort(-p, kind="stable")[:k]] = True; yb = y.astype(bool); out[f"{name}_caught_online"] = float(al[yb & online].mean()); out[f"{name}_caught_card_present"] = float(al[yb & ~online].mean())
        sc[name] = p.astype(np.float64); out[f"{name}_auprc"] = float(average_precision_score(y, p))
    if det != "stable":
        out["train_events"] = int(len(tr)); out["train_fraud"] = int(tr.y.sum()); out["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(dest, **sc); return out


def cmd_scores(a):
    from concurrent.futures import ProcessPoolExecutor
    BOOT.mkdir(parents=True, exist_ok=True); jobs = [j for j in tables() if (j[0] in ABL if USE_ABL else (not USE_CMP or j[0] in CMP or DET != "stable"))]      # --cmp: only the new tables are scored; the stored scores of the other tables (checked in BOOT_SCORES_5runs.json) are used as they are. Another detector: every table
    jobs = [j + (DET, str(BOOT)) for j in jobs][:a.limit or None]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=ce._init, initargs=(a.threads,)) as pool:
        rows = list(pool.map(_score, jobs))
    t = pd.DataFrame(rows)
    if DET != "stable":
        return scores_other(a, t)
    ref = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))]).drop_duplicates(["arm", "fit_seed", "generation_seed"])
    m = t.merge(ref[["arm", "fit_seed", "generation_seed", "v2_auprc", "old_auprc"]], on=["arm", "fit_seed", "generation_seed"], how="left", suffixes=("", "_stored")); real = json.loads((REPORTS / "UTILITY_REAL.json").read_text())
    for s in SETS:
        m.loc[m.arm.eq("real_train"), f"{s}_auprc_stored"] = real[f"{s}_auprc"]
    assert m.v2_auprc_stored.notna().all(); worst = {s: float((m[f"{s}_auprc"] - m[f"{s}_auprc_stored"]).abs().max()) for s in SETS}
    ce._init(a.threads); t0 = ce._TEST; meta = pd.DataFrame(dict(entity_id=t0.entity_id.to_numpy(), y=t0.y.to_numpy().astype(np.int8), online=(t0[f"chan_{ce.ONLINE}"].to_numpy() == 1))); meta.to_parquet(BOOT / "meta.parquet", index=False)
    rep = dict(section=("PROTOCOL 19.2" if NF == 3 else "PROTOCOL 20") + (" + 21" if USE_CMP else "") + (" + 23" if USE_ABL else ""), training_runs=NF, tables=len(t), max_abs_difference_from_the_stored_auprc=worst, same_as_the_stored_scores=bool(max(worst.values()) < 1e-9)); (REPORTS / f"BOOT_SCORES{SUF}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(json.dumps(rep))


def scores_other(a, t):
    """Section 22: no stored value to compare with; the per-table values and the table (mean and std over the fits) are written instead."""
    t.to_csv(REPORTS / f"UTILITY_det_{DET}{'_abl' if USE_ABL else ''}.csv", index=False); ce._init(a.threads); t0 = ce._TEST; meta = pd.DataFrame(dict(entity_id=t0.entity_id.to_numpy(), y=t0.y.to_numpy().astype(np.int8), online=(t0[f"chan_{ce.ONLINE}"].to_numpy() == 1))); meta.to_parquet(BOOT / "meta.parquet", index=False)
    K = ["v2_auprc", "old_auprc", "v2_caught_card_present", "v2_caught_online"]; g = t[t.arm.ne("real_train")].groupby(["arm", "fit_seed"])[K].mean(); tab = {arm: dict(runs=int(len(d)), tables=int((t.arm == arm).sum()), **{k: dict(mean=float(d[k].mean()), std=float(d[k].std(ddof=1)), per_run=[float(x) for x in d[k]]) for k in K}) for arm, d in g.groupby(level=0)}
    real = t[t.arm.eq("real_train")]; rep = dict(section="PROTOCOL 22" + (" + 23" if USE_ABL else ""), detector=DET, training_runs=NF, tables=int(len(t)), tables_with_a_convergence_warning={s: int(t[f"{s}_convergence_warning"].sum()) for s in SETS}, seconds_per_table_median=float(t.seconds.median()), real_train={k: float(real[k].iloc[0]) for k in K} if len(real) else None, table=tab)
    (REPORTS / f"TABLE3{SUF}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in rep.items() if k != "table"}))
    for arm, v in tab.items():
        print(arm, {k: (round(v[k]["mean"], 3), round(v[k]["std"], 3)) for k in K})


def prep(p, y):
    """Order by score (descending, stable) and the tie-group ends that contain a positive: all that the weighted average precision needs."""
    o = np.argsort(-p, kind="stable"); ps = p[o]; end = np.r_[ps[1:] != ps[:-1], True]; grp = np.cumsum(np.r_[0, end[:-1]]); last = np.flatnonzero(end); has = np.zeros(len(last), bool); has[grp[y[o] == 1]] = True
    return o, last[has]


def stat(o, ends, w, y, cp, on, frac=.01):
    """Weighted average precision and Recall@1% by channel. Alerts = rows inside the budget round(1% of the rows), as in the registered evaluation (k = round(.01 n))."""
    ws = w[o]; cw = np.cumsum(ws); cy = np.cumsum(ws * y[o]); tp = cy[ends]; tot = cw[ends]; ap = float(np.sum(np.diff(np.r_[0.0, tp]) * np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)) / cy[-1])
    j = int(np.searchsorted(cw, round(frac * cw[-1]), side="right")); a = np.zeros(len(o)); a[o[:j]] = 1.0; wc = w * cp; wo = w * on
    return ap, float((a * wc).sum() / wc.sum()) if wc.sum() > 0 else np.nan, float((a * wo).sum() / wo.sum()) if wo.sum() > 0 else np.nan


_CTX = None


def _boot_init(ctx, threads):
    global _CTX
    from threadpoolctl import threadpool_limits
    threadpool_limits(threads); _CTX = ctx


def _boot_one(job):
    """One table: the statistics under each of the B customer resamples and at the point (all weights 1). The same lines that cmd_boot ran in its loop."""
    from sklearn.metrics import average_precision_score
    arm, fs, gs = job; W, inv, y, cp, on, folder = _CTX; one = np.ones(len(y))
    z = np.load(Path(folder) / f"{arm}_{fs}_{gs}.npz"); pre = {s: prep(z[s], y) for s in SETS}; nb = len(W); r = np.empty((nb, 4)); ap0, c0, o0 = stat(*pre["v2"], one, y, cp, on); ap1 = stat(*pre["old"], one, y, cp, on)[0]      # nb = B (taken from W: a worker process does not see a changed B)
    assert abs(ap0 - average_precision_score(y, z["v2"])) < 1e-9 and abs(ap1 - average_precision_score(y, z["old"])) < 1e-9
    for b in range(nb):
        w = W[b][inv]; r[b, 0], r[b, 2], r[b, 3] = stat(*pre["v2"], w, y, cp, on); r[b, 1] = stat(*pre["old"], w, y, cp, on)[0]
    return r, np.array([ap0, ap1, c0, o0])


def cmd_boot(a):
    meta = pd.read_parquet(BOOT / "meta.parquet"); y = meta.y.to_numpy().astype(float); online = meta.online.to_numpy(); cp = y * (~online); on = y * online; cust, inv = np.unique(meta.entity_id.to_numpy(), return_inverse=True); n = len(cust); jobs = tables()
    per = meta.assign(y=y).groupby("entity_id").y.sum(); side = dict(development_customers=int(n), development_rows=int(len(meta)), fraud_rows=int(y.sum()), card_present_fraud_rows=int(cp.sum()), online_fraud_rows=int(on.sum()), customers_with_fraud=int((per > 0).sum()), largest_share_of_fraud_rows_in_one_customer=float(per.max() / per.sum()), share_of_fraud_rows_in_the_top_5_customers=float(per.sort_values().tail(5).sum() / per.sum()))
    rng = np.random.default_rng(SEED); W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float); FI = rng.integers(0, NF, size=(B, NF)); FJ = rng.integers(0, NF, size=(B, NF)); K = ["v2_auprc", "old_auprc", "recall_cp", "recall_online"]; FC = {arm: rng.integers(0, NF, size=(B, NF)) for arm in CMP}
    val = {}; point = {}      # (arm, fit index) -> array [B, 4] = mean over that fit's tables
    acc = {}; cnt = {}
    global _CTX
    _CTX = (W, inv, y, cp, on, str(BOOT))
    if a.jobs > 1 and USE_ABL:      # section 23: the tables are independent; worker processes compute them and the sums below are taken in the same order as before
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.jobs, initializer=_boot_init, initargs=(_CTX, a.threads)) as pool:
            results = pool.map(_boot_one, [j[:3] for j in jobs])
            results = list(results)
    else:
        results = map(_boot_one, [j[:3] for j in jobs])
    for (arm, fs, gs, _), (r, p4) in zip(jobs, results):
        k = (arm, FITS.index(fs) if fs else 0); acc[k] = acc.get(k, 0) + r; cnt[k] = cnt.get(k, 0) + 1; point[k] = point.get(k, 0) + p4; print(arm, fs, gs, flush=True)
    for k in acc:
        val[k] = acc[k] / cnt[k]; point[k] = point[k] / cnt[k]
    arms = (["BA", "LfA"] + ABL) if USE_ABL else OURS + RTF + (CMP if USE_CMP else []) + ["real_train"]; fits = lambda arm: [0] if arm == "real_train" else list(range(NF))

    def arm_i(arm):
        return np.mean([val[(arm, i)] for i in fits(arm)], axis=0)

    def arm_ii(arm):      # fits resampled too: the same draw for arms on the same backbone, another draw for the other backbone
        if arm == "real_train":
            return val[(arm, 0)]
        idx = FI if arm in OURS + ABL else FJ if arm in RTF else FC[arm]; st = np.stack([val[(arm, i)] for i in range(NF)], axis=0)      # [NF, B, 4]; CTG and PAR are separate fits: each gets its own draw (drawn after W, FI, FJ, so the earlier draws are unchanged)
        return np.mean([st[idx[:, j], np.arange(B)] for j in range(NF)], axis=0)

    def summ(x, p):
        lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=0)
        return {k: dict(point=float(p[i]), boot_mean=float(np.nanmean(x[:, i])), boot_sd=float(np.nanstd(x[:, i], ddof=1)), ci95=[float(lo[i]), float(hi[i])], share_above_0=float(np.mean(x[:, i] > 0))) for i, k in enumerate(K)}
    pt = {arm: np.mean([point[(arm, i)] for i in fits(arm)], axis=0) for arm in arms}; res = dict(section=("PROTOCOL 19.2" if NF == 3 else "PROTOCOL 20") + (" + 21" if USE_CMP else "") + (" + 22" if DET != "stable" else "") + (" + 23" if USE_ABL else ""), detector=DET, training_runs=NF, replicates=B, seed=SEED, evaluation_side=side, arms_customers_only={}, arms_customers_and_fits={}, pairs_customers_only={}, pairs_customers_and_fits={})
    for arm in arms:
        res["arms_customers_only"][arm] = summ(arm_i(arm), pt[arm]); res["arms_customers_and_fits"][arm] = summ(arm_ii(arm), pt[arm])
    for x, z in (PAIRS_ABL if USE_ABL else PAIRS + (PAIRS_CMP if USE_CMP else [])):
        res["pairs_customers_only"][f"{x}-{z}"] = summ(arm_i(x) - arm_i(z), pt[x] - pt[z]); res["pairs_customers_and_fits"][f"{x}-{z}"] = summ(arm_ii(x) - arm_ii(z), pt[x] - pt[z])
    (REPORTS / f"BOOT{SUF}.json").write_text(json.dumps(res, indent=1), encoding="utf-8"); print(json.dumps(side))
    for name in ("pairs_customers_only", "pairs_customers_and_fits"):
        print("==", name)
        for k, v in res[name].items():
            print(k, {m: (round(q["point"], 3), [round(q["ci95"][0], 3), round(q["ci95"][1], 3)], round(q["share_above_0"], 3)) for m, q in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["scores", "boot"]); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--cmp", action="store_true"); ap.add_argument("--abl", action="store_true"); ap.add_argument("--detector", choices=["stable", "logistic"], default="stable"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    if a.cmp:
        USE_CMP = True; SUF = SUF + "_cmp"
    if a.abl:
        assert not a.cmp; USE_ABL = True; SUF = SUF + "_abl"
    if a.detector != "stable":
        DET = a.detector; BOOT = ce.OUT / f"boot_{DET}"; SUF = SUF + f"_{DET}"
    {"scores": cmd_scores, "boot": cmd_boot}[a.command](a)
