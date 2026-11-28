"""C1 (study1_state_first/c1_confirmation_years, FREEZE.md part 2b): evaluation of the confirmation years.

THIS FILE READS THE SEALED TEST EVENTS. `score` refuses to run on a confirmation year without --open-sealed, which is not to be passed
before FREEZE.md part 2b is committed. Everything else works from what `score` stored.
  ./run python <abs>/study1_state_first/scripts/c1_evaluate.py score --year 2015 --open-sealed
        every detector of the bundle D1-D5 (ibm_eval_frame_v2 amendment 2) is trained once on every generated table of the year and on
        20 real-train subsets of the test size (the ceiling), and scores the year's TEST rows; scores and point metrics are stored
  ./run python ... bootstrap        2,000 resamples of the test customers, drawn once and shared by the four years, every arm and detector;
                                    the detectors are not retrained, only the stored scores are resampled (registered frame §2)
  ./run python ... summary          the registered comparisons, intervals and wordings -> reports/eval/
  ./run python ... check2013        implementation check on 2013 DEV (the stored 24 generations of the adopted stack and the 20 ceiling
                                    subsets): D1-D3 reproduce the stored utilities, D4-D5 are run on REAL tables only, and the weighted
                                    bootstrap formulas are compared with scikit-learn and with an explicitly resampled table
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from argn_year import ROOT, YEARS, OUT, REPORTS, A13, Layout, write, digest  # noqa: E402
import numpy as np
import pandas as pd
import benchmarks.fraud_utility as fu  # noqa: E402

DETECTORS = {"D1": ("stable", "all"), "D2": ("logistic", "all"), "D3": ("stable", "no_position"), "D4": ("forest", "all"), "D5": ("mlp", "all")}
ARGN_ARMS = ("argn_native", "argn_S", "v1", "v2"); RTF_ARMS = ("rtf_native", "rtf_table"); ARMS = ARGN_ARMS + RTF_ARMS
CEIL_DRAWS, CEIL_SEED = 20, 20261108          # the rule of scripts/run_fraud_utility.py: subset i is drawn with seed 20261108 + i
N_BOOT, BOOT_SEED, CHUNK = 2000, 20261128, 50
COMPARISONS = {"primary": ("v2", "rtf_table", False), "S-R": ("rtf_table", "rtf_native", True), "S-A": ("argn_S", "argn_native", True)}   # (a, b, same fits)
STATE_KEYS = ("onset_recall_top1", "continuation_recall_top1", "auprc_pos_le200", "auprc_pos_200_800", "auprc_pos_gt800")
BOOT = OUT / "boot"; REP = REPORTS / "eval"


def registry(L):
    from argn_year_generate import gen_seeds as argn_gen_seeds
    from rtf_year import fit_seeds as rtf_fit_seeds
    from rtf_year_generate import gen_seeds as rtf_gen_seeds
    rows = []
    for arm in ARGN_ARMS:
        rows += [dict(kind="generation", arm=arm, fit=fs, gen=gs, path=str(L.out / "argn/gen" / f"{arm}_{fs}" / f"generated_test_{gs}.parquet")) for fs in L.fits for gs in argn_gen_seeds(L.year, fs)]
    for arm in RTF_ARMS:
        rows += [dict(kind="generation", arm=arm, fit=fs, gen=gs, path=str(L.out / "rtf/runs" / f"{arm}_{fs}" / f"generated_test_{gs}.parquet")) for fs in rtf_fit_seeds(L.year) for gs in rtf_gen_seeds(L.year, fs)]
    rows += [dict(kind="real_subset", arm="ceiling", fit=CEIL_SEED + i, gen=0, path=str(L.prep / "train.parquet")) for i in range(CEIL_DRAWS)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- score (detectors trained once; the only step that reads test events)
_T = {}


def _init(test_path, threads):
    from threadpoolctl import threadpool_limits
    threadpool_limits(threads); real = pd.read_parquet(test_path); fu.configure(real); _T["feat"] = fu.features(real)


def _score(job):
    """One detector on one training table -> scores of the test rows. The same lines as benchmarks.fraud_utility.evaluate (history variant).
    A table with fewer than 2 fraud rows cannot train a detector (evaluate returns no value): registered rule = a constant score, whose
    AUPRC is the test fraud rate (the no-skill level)."""
    det, fset, kind, path, draw, n_test = job; t0 = time.time(); frame = pd.read_parquet(path)
    if kind == "real_subset":
        ids = np.sort(frame.entity_id.unique()); frame = frame[frame.entity_id.isin(np.random.default_rng(draw).choice(ids, size=n_test, replace=False))]
    tr = fu.features(frame); test = _T["feat"]; cols = fu.select_columns(list(fu.ROW) + fu.HISTORY, fset); trained = not (tr.y.sum() < 2 or tr.y.sum() == len(tr))
    if trained:
        clf = fu.fit(tr, cols, detector=det); Xt = test[cols].to_numpy()
        score = clf.predict_proba(np.nan_to_num(Xt.astype(float), nan=0.0) if det in fu.HELD_OUT else Xt)[:, 1].astype(np.float64)
    else:
        score = np.zeros(len(test), dtype=np.float64)
    from sklearn.metrics import average_precision_score, roc_auc_score
    m = dict(trained=trained, train_events=int(len(tr)), train_fraud=int(tr.y.sum()), train_customers=int(tr.entity_id.nunique()), auprc=float(average_precision_score(test.y, score)),
             auroc=float(roc_auc_score(test.y, score)) if trained else 0.5, seconds=round(time.time() - t0, 1))
    m.update(fu.episode_metrics(test, score)); m.update(fu.state_metrics(test, score))
    return score, m


def score_tables(reg, test_path, ev, dets, synthetic_dets, jobs, threads):
    """reg: kind / arm / fit / gen / path. Detectors outside `synthetic_dets` are applied to the real subsets only."""
    ev.mkdir(parents=True, exist_ok=True); test = pd.read_parquet(test_path); vocab = fu.configure(test); tf = fu.features(test); n_test = int(tf.entity_id.nunique())
    f = tf.y.eq(1); boundary = tf.entity_id.ne(tf.entity_id.shift()) | f.ne(f.shift()); age = tf.groupby(boundary.cumsum(), sort=False).cumcount() + 1
    pd.DataFrame(dict(entity_id=tf.entity_id.to_numpy(), event_index=tf.event_index.to_numpy(), y=tf.y.to_numpy(), first=(f & age.eq(1)).to_numpy(), later=(f & age.gt(1)).to_numpy())).to_parquet(ev / "test_rows.parquet", index=False)
    reg = reg.reset_index(drop=True).copy(); reg["table"] = np.arange(len(reg)); reg.to_csv(ev / "tables.csv", index=False); rows = []
    for dk in dets:
        det, fset = DETECTORS[dk]; sub = reg if dk in synthetic_dets else reg[reg.kind.eq("real_subset")]
        if (ev / f"scores_{dk}.npy").exists() and (ev / f"metrics_{dk}.csv").exists():
            rows.append(pd.read_csv(ev / f"metrics_{dk}.csv")); print("exists; skipping", dk, flush=True); continue
        todo = [(det, fset, r.kind, r.path, int(r.fit), n_test) for r in sub.itertuples()]; t0 = time.time()
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(str(test_path), threads)) as ex:
            res = list(ex.map(_score, todo))
        np.save(ev / f"scores_{dk}.npy", np.stack([s for s, _ in res]))
        m = pd.DataFrame([dict(detector=dk, table=int(r.table), kind=r.kind, arm=r.arm, fit=int(r.fit), gen=int(r.gen), **x) for r, (_, x) in zip(sub.itertuples(), res)]); m.to_csv(ev / f"metrics_{dk}.csv", index=False); rows.append(m)
        print(dk, "tables", len(sub), "seconds", round(time.time() - t0), m.groupby("arm").auprc.mean().round(4).to_dict(), flush=True)
    allm = pd.concat(rows, ignore_index=True); allm.to_csv(ev / "METRICS.csv", index=False)
    return allm, dict(test_customers=n_test, test_rows=int(len(tf)), test_frauds=int(tf.y.sum()), test_fraud_customers=int(tf[tf.y.eq(1)].entity_id.nunique()), feature_vocabulary=vocab)


def cmd_score(year, open_sealed, jobs, threads):
    assert year in YEARS and open_sealed, "scoring a confirmation year reads its sealed test events: pass --open-sealed, only after FREEZE.md part 2b is committed"
    L = Layout(year); reg = registry(L); missing = [p for p in reg.path if not Path(p).exists()]
    assert not missing, f"{len(missing)} registered tables are missing (first: {missing[0]}); the evaluation uses every fit and generation, never a subset"
    reg["sha256"] = [digest(p) if k == "generation" else "" for p, k in zip(reg.path, reg.kind)]
    m, info = score_tables(reg, L.prep / "test.parquet", L.out / "eval", list(DETECTORS), set(DETECTORS), jobs, threads)
    info.update(year=year, test_sha256=digest(L.prep / "test.parquet"), train_sha256=digest(L.prep / "train.parquet"), tables=int(len(reg)), test_events_read=True, opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (REP / str(year)).mkdir(parents=True, exist_ok=True); write(REP / str(year) / "SCORE.json", info); m.to_csv(REP / str(year) / "METRICS.csv", index=False); reg.drop(columns=["path"]).to_csv(REP / str(year) / "TABLES.csv", index=False)


# ---------------------------------------------------------------- bootstrap over test customers (scores resampled, detectors not retrained)
def ap_weighted(score, y, W, mask=None):
    """AUPRC of `score` when row i is repeated W[b, i] times, for every resample b. Same definition as scikit-learn's
    average_precision_score (precision at the end of each group of tied scores, weighted by the group's share of the positives)."""
    order = np.argsort(-score, kind="stable"); s = score[order]; ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    Ws = W[:, order] if mask is None else W[:, order] * mask[order].astype(W.dtype)
    tp = np.cumsum(Ws * y[order].astype(W.dtype), axis=1, dtype=np.int64)[:, ends]; tot = np.cumsum(Ws, axis=1, dtype=np.int64)[:, ends]
    dtp = np.diff(tp, axis=1, prepend=0); prec = np.divide(tp, tot, out=np.zeros(tp.shape), where=tot > 0); P = tp[:, -1]
    return np.where(P > 0, (dtp * prec).sum(axis=1) / np.maximum(P, 1), np.nan)


def recall_weighted(score, first, later, W, top=0.01):
    """Recall on the first row of a fraud run and on its later rows at the top-`top` alert threshold of the resampled table
    (benchmarks.fraud_utility.state_metrics: threshold = np.quantile(score, 1 - top), alert = score >= threshold)."""
    order = np.argsort(-score, kind="stable"); s = score[order]; Ws = W[:, order]; cw = np.cumsum(Ws, axis=1, dtype=np.int64)
    cf = np.cumsum(Ws * first[order].astype(W.dtype), axis=1, dtype=np.int64); cl = np.cumsum(Ws * later[order].astype(W.dtype), axis=1, dtype=np.int64); out = np.full((len(W), 2), np.nan)
    for b in range(len(W)):
        n = int(cw[b, -1]); q = 1 - top; h = n * q + (1 + q * (1 - 1 - 1)) - 1; j = int(np.floor(h)); g = h - j      # numpy's linear quantile: ascending positions j, j + 1
        a0 = s[np.searchsorted(cw[b], n - 1 - j, side="right")]; a1 = s[np.searchsorted(cw[b], max(n - 2 - j, 0), side="right")] if j + 1 <= n - 1 else a0
        thr = float(a0 + (a1 - a0) * g) if g < 0.5 else float(a1 - (a1 - a0) * (1 - g)); k = int(np.searchsorted(-s, -thr, side="right")) - 1   # rows 0..k alert
        if k >= 0:
            out[b, 0] = cf[b, k] / cf[b, -1] if cf[b, -1] > 0 else np.nan; out[b, 1] = cl[b, k] / cl[b, -1] if cl[b, -1] > 0 else np.nan
        else:
            out[b, 0] = 0.0 if cf[b, -1] > 0 else np.nan; out[b, 1] = 0.0 if cl[b, -1] > 0 else np.nan
    return out


def bands(idx):
    out = {}
    for name, lo, hi in fu.POSITION_BANDS:
        m = np.ones(len(idx), bool) if lo is None else idx > lo
        out[name] = m & (idx <= hi) if hi is not None else m
    return out


_B = {}


def _boot_init(ev, counts_path, ids):
    rows = pd.read_parquet(Path(ev) / "test_rows.parquet"); _B.update(y=rows.y.to_numpy(), first=rows["first"].to_numpy(), later=rows["later"].to_numpy(), bands=bands(rows.event_index.to_numpy(dtype=float)),
                                                                     cust=np.searchsorted(ids, rows.entity_id.to_numpy()), counts=np.load(counts_path, mmap_mode="r"), ev=Path(ev))


def _boot(job):
    dk, t, states = job; score = np.load(_B["ev"] / f"scores_{dk}.npy", mmap_mode="r")[t].astype(np.float64); n = _B["counts"].shape[0]; ap = np.empty(n); st = np.full((n, len(STATE_KEYS)), np.nan) if states else None
    for a in range(0, n, CHUNK):
        W = np.asarray(_B["counts"][a:a + CHUNK])[:, _B["cust"]]; ap[a:a + CHUNK] = ap_weighted(score, _B["y"], W)
        if states:
            st[a:a + CHUNK, :2] = recall_weighted(score, _B["first"], _B["later"], W)
            for i, name in enumerate(("le200", "200_800", "gt800")):
                st[a:a + CHUNK, 2 + i] = ap_weighted(score, _B["y"], W, _B["bands"][name])
    return ap, st


def boot_year(ev, counts_path, ids, dets, jobs, tag):
    BOOT.mkdir(parents=True, exist_ok=True); m = pd.read_csv(Path(ev) / "METRICS.csv")
    for dk in dets:
        dest = BOOT / f"ap_{tag}_{dk}.npy"; tabs = np.sort(m[m.detector.eq(dk)].table.unique()); nrow = np.load(Path(ev) / f"scores_{dk}.npy", mmap_mode="r").shape[0]
        if dest.exists():
            continue
        assert nrow == len(tabs); t0 = time.time()
        with ProcessPoolExecutor(max_workers=jobs, initializer=_boot_init, initargs=(str(ev), str(counts_path), ids)) as ex:
            res = list(ex.map(_boot, [(dk, i, dk == "D1") for i in range(nrow)]))
        np.save(dest, np.stack([a for a, _ in res]))
        if dk == "D1":
            np.save(BOOT / f"state_{tag}_D1.npy", np.stack([s for _, s in res]))
        print("bootstrap", tag, dk, "tables", nrow, "seconds", round(time.time() - t0), flush=True)


def draw_counts(ids, path):
    """Customers are the resampling unit. The same customers are test customers in all four years, so one resample of the union of the
    test customers is applied to every year (a customer absent from a year simply has no rows there)."""
    if not Path(path).exists():
        Path(path).parent.mkdir(parents=True, exist_ok=True); n = len(ids); np.save(path, np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.int32))
    return path


def cmd_bootstrap(jobs):
    rows = {y: pd.read_parquet(OUT / str(y) / "eval/test_rows.parquet", columns=["entity_id"]) for y in YEARS}; ids = np.array(sorted(set().union(*[set(r.entity_id.unique()) for r in rows.values()])))
    cp = draw_counts(ids, BOOT / "customer_counts.npy"); np.save(BOOT / "customer_ids.npy", ids)
    for y in YEARS:
        boot_year(OUT / str(y) / "eval", cp, ids, list(DETECTORS), jobs, str(y))


# ---------------------------------------------------------------- summary (registered comparisons and wordings)
def load_year(y):
    ev = OUT / str(y) / "eval"; m = pd.read_csv(ev / "METRICS.csv"); out = {}
    for dk in DETECTORS:
        md = m[m.detector.eq(dk)].sort_values("table").reset_index(drop=True); ap = np.load(BOOT / f"ap_{y}_{dk}.npy"); assert len(md) == len(ap); d = dict(point={}, boot={}, fitmean={})
        for arm in ARMS + ("ceiling",):
            sel = md.arm.eq(arm).to_numpy(); d["point"][arm] = float(md.auprc[sel].mean()); d["boot"][arm] = ap[sel].mean(axis=0)
            d["fitmean"][arm] = md[sel].groupby("fit", sort=True).auprc.mean().to_numpy(); d[f"sd_{arm}"] = float(md.auprc[sel].std(ddof=1))
        out[dk] = d
    return out


def interval(point, boot, comps, n_customers):
    """95% interval that reflects (i) test-customer resampling: variance of the bootstrap draws of the same quantity, and (ii) fit and
    generation variation: variance of the fit means (generations are nested in fits) divided by the number of fits, per arm and year.
    The two sources are independent, their variances add; Student t with Satterthwaite degrees of freedom. comps = [(variance, df), ...]."""
    from scipy import stats as ss
    vt = float(np.nanvar(boot, ddof=1)); vf = float(sum(v for v, _ in comps)); se = float(np.sqrt(vt + vf))
    den = vt ** 2 / (n_customers - 1) + sum(v ** 2 / df for v, df in comps if df > 0); df = float((vt + vf) ** 2 / den) if den > 0 else float("inf"); h = float(ss.t.ppf(0.975, df) * se) if se > 0 else 0.0
    return dict(point=float(point), low=float(point - h), high=float(point + h), half_width=h, se=se, se_test=float(np.sqrt(vt)), se_fit=float(np.sqrt(vf)), df=df,
                test_only_percentile=[float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))], undefined_resamples=int(np.isnan(boot).sum()))


def contrast(D, years, a, b, paired, dk, ratio_dets=None, n_customers=239):
    """Mean over `years` of U(a) - U(b) for detector dk; with ratio_dets, the detector mean of the difference divided by the ceiling."""
    Y = len(years); dets = ratio_dets or [dk]; point = 0.0; boot = 0.0; comps = []; per_year = {}
    for y in years:
        py = 0.0; by = 0.0; fa = 0.0; fb = 0.0
        for d in dets:
            c = D[y][d]; cp = c["point"]["ceiling"] if ratio_dets else 1.0; cb = c["boot"]["ceiling"] if ratio_dets else 1.0
            py += (c["point"][a] - c["point"][b]) / cp / len(dets); by = by + (c["boot"][a] - c["boot"][b]) / cb / len(dets); fa = fa + c["fitmean"][a] / cp / len(dets); fb = fb + c["fitmean"][b] / cp / len(dets)
        per_year[y] = float(py); point += py / Y; boot = boot + by / Y
        if paired:
            comps.append((float(np.var(fa - fb, ddof=1) / len(fa)) / Y ** 2, len(fa) - 1))
        else:
            comps += [(float(np.var(fa, ddof=1) / len(fa)) / Y ** 2, len(fa) - 1), (float(np.var(fb, ddof=1) / len(fb)) / Y ** 2, len(fb) - 1)]
    out = interval(point, boot, comps, n_customers); out["per_year"] = per_year; out["positive_years"] = int(sum(v > 0 for v in per_year.values())); return out


def judge(D, years, name, n_customers):
    a, b, paired = COMPARISONS[name]; d1 = contrast(D, years, a, b, paired, "D1", n_customers=n_customers); per = {dk: contrast(D, years, a, b, paired, dk, n_customers=n_customers) for dk in DETECTORS}
    bundle = contrast(D, years, a, b, paired, None, ratio_dets=list(DETECTORS), n_customers=n_customers)
    c0 = bool(d1["low"] > 0 and d1["positive_years"] >= min(3, len(years))); ci = bool(bundle["low"] > 0); cii = bool(all(p["high"] >= 0 for p in per.values()))
    if name == "primary":
        word = "우월" if (c0 and ci and cii) else "등록 탐지기에서는 앞서나 탐지기에 따라 다름" if c0 else "같은 수준"
    else:
        word = "그 뼈대에서 부품 S가 효용을 올린다" if (c0 and ci and cii) else "등록 탐지기에서는 오르나 탐지기에 따라 다름" if c0 else "확인되지 않음"
    return dict(comparison=f"{a} - {b}", paired_by_fit=paired, years=list(years), registered_detector=d1, by_detector=per, bundle_ratio_to_ceiling=bundle,
                conditions=dict(lower_bound_positive_and_three_years=c0, bundle_ratio_lower_bound_positive=ci, no_detector_behind=cii), wording=word)


def cmd_summary():
    D = {y: load_year(y) for y in YEARS}; ids = np.load(BOOT / "customer_ids.npy"); n = int(len(ids)); REP.mkdir(parents=True, exist_ok=True); res = dict(test_customers_union=n, resamples=N_BOOT, bootstrap_seed=BOOT_SEED)
    for label, years in (("four_years", list(YEARS)), ("without_2016", [y for y in YEARS if y != 2016])):
        res[label] = {name: judge(D, years, name, n) for name in COMPARISONS}
        res[label]["both_backbones"] = bool(all(res[label][k]["wording"] == "그 뼈대에서 부품 S가 효용을 올린다" for k in ("S-R", "S-A")))
    rows = []
    for y in YEARS:
        m1 = pd.read_csv(OUT / str(y) / "eval/METRICS.csv"); m1 = m1[m1.detector.eq("D1")]; tj = REPORTS / str(y) / "TABLES.json"      # registered check: generated fraud rate against the train fraud rate
        tt = json.loads(tj.read_text())["transition_table"] if tj.exists() else None; train_rate = tt["train_frauds"] / tt["train_events"] if tt else None
        for dk in DETECTORS:
            c = D[y][dk]
            for arm in ARMS + ("ceiling",):
                lo, hi = np.nanpercentile(c["boot"][arm], [2.5, 97.5]); g = m1[m1.arm.eq(arm)]
                rows.append(dict(year=y, detector=dk, arm=arm, auprc=c["point"][arm], ratio_to_ceiling=c["point"][arm] / c["point"]["ceiling"], generation_sd=c[f"sd_{arm}"], fits=int(len(c["fitmean"][arm])),
                                 fit_mean_sd=float(np.std(c["fitmean"][arm], ddof=1)), test_resampling_low=float(lo), test_resampling_high=float(hi), untrained_tables=int((~g.trained.astype(bool)).sum()),
                                 table_fraud_rate=float((g.train_fraud / g.train_events).mean()), real_train_fraud_rate=train_rate))
    pd.DataFrame(rows).to_csv(REP / "ARMS_BY_YEAR.csv", index=False)
    srows = []       # amendment 2-3: state-conditional report on D1 (reported, never used for a judgment)
    for y in YEARS:
        ev = OUT / str(y) / "eval"; m = pd.read_csv(ev / "METRICS.csv"); m = m[m.detector.eq("D1")].sort_values("table").reset_index(drop=True); st = np.load(BOOT / f"state_{y}_D1.npy")
        for arm in ARMS + ("ceiling",):
            sel = m.arm.eq(arm).to_numpy()
            for i, k in enumerate(STATE_KEYS):
                b = np.nanmean(st[sel][:, :, i], axis=0) if np.isfinite(st[sel][:, :, i]).any() else np.array([np.nan]); v = m.loc[sel, k]
                srows.append(dict(year=y, arm=arm, metric=k, value=float(v.mean()) if v.notna().any() else None, low=float(np.nanpercentile(b, 2.5)) if np.isfinite(b).any() else None,
                                  high=float(np.nanpercentile(b, 97.5)) if np.isfinite(b).any() else None, rows_onset=int(m.onset_rows.iloc[0]), rows_continuation=int(m.continuation_rows.iloc[0]),
                                  **{f"{c}_{band}": int(m[f"{c}_pos_{band}"].iloc[0]) for band in ("le200", "200_800", "gt800") for c in ("rows", "fraud")}))
    pd.DataFrame(srows).to_csv(REP / "STATES_D1.csv", index=False)
    write(REP / "SUMMARY.json", res)
    for label in ("four_years", "without_2016"):
        for name in COMPARISONS:
            r = res[label][name]; d = r["registered_detector"]
            print(f"{label:13s} {name:8s} {r['comparison']:24s} D1 {d['point']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] years+ {d['positive_years']} | bundle {r['bundle_ratio_to_ceiling']['point']:+.3f} "
                  f"[{r['bundle_ratio_to_ceiling']['low']:+.3f}, {r['bundle_ratio_to_ceiling']['high']:+.3f}] | {r['wording']}")
        print(label, "both backbones:", res[label]["both_backbones"])


# ---------------------------------------------------------------- self-test of bootstrap + summary on made-up scores (no real or generated table is read)
def cmd_selftest(jobs):
    """Runs `bootstrap` and `summary` end to end on random numbers laid out like the four years (same arms, fits, generations and
    detectors), in a scratch folder. It can only show that the code runs and that the registered layout is handled; it says nothing
    about any model."""
    global OUT, BOOT, REP
    import shutil
    from sklearn.metrics import average_precision_score
    base = OUT / "selftest"; shutil.rmtree(base, ignore_errors=True); OUT, BOOT, REP = base, base / "boot", base / "rep"; rng = np.random.default_rng(0)
    lift = dict(argn_native=0.2, argn_S=1.0, v1=1.6, v2=1.7, rtf_native=1.2, rtf_table=1.6, ceiling=2.2)
    for yi, y in enumerate(YEARS):
        ev = OUT / str(y) / "eval"; ev.mkdir(parents=True); ids = np.arange(5 * yi, 60 + 5 * yi); n = 300; ent = np.repeat(ids, n); lab = (rng.random(len(ent)) < 0.03).astype(int)
        frame = pd.DataFrame(dict(entity_id=ent, event_index=np.tile(np.arange(n), len(ids)), y=lab)); f = frame.y.eq(1); boundary = frame.entity_id.ne(frame.entity_id.shift()) | f.ne(f.shift())
        age = frame.groupby(boundary.cumsum(), sort=False).cumcount() + 1; frame.assign(first=(f & age.eq(1)).to_numpy(), later=(f & age.gt(1)).to_numpy()).to_parquet(ev / "test_rows.parquet", index=False)
        reg = [dict(kind="generation", arm=a, fit=y * 100 + 10 + k, gen=g) for a in ARGN_ARMS for k in range(1, 6) for g in (0, 1)] + [dict(kind="generation", arm=a, fit=y * 100 + k, gen=g) for a in RTF_ARMS for k in range(1, 5) for g in (0, 1)]
        reg = pd.DataFrame(reg + [dict(kind="real_subset", arm="ceiling", fit=CEIL_SEED + i, gen=0) for i in range(CEIL_DRAWS)]); reg["table"] = np.arange(len(reg)); rows = []
        for dk in DETECTORS:
            S = np.stack([lab * lift[r.arm] + rng.normal(size=len(lab)) for r in reg.itertuples()]); np.save(ev / f"scores_{dk}.npy", S)
            rows += [dict(detector=dk, table=int(r.table), kind=r.kind, arm=r.arm, fit=int(r.fit), gen=int(r.gen), trained=True, train_events=1000, train_fraud=30, auprc=float(average_precision_score(lab, S[r.table])),
                          **fu.state_metrics(frame, S[r.table])) for r in reg.itertuples()]
        pd.DataFrame(rows).to_csv(ev / "METRICS.csv", index=False)
    cmd_bootstrap(jobs); cmd_summary(); s = json.loads((REP / "SUMMARY.json").read_text()); a = pd.read_csv(REP / "ARMS_BY_YEAR.csv"); st = pd.read_csv(REP / "STATES_D1.csv")
    assert len(a) == len(YEARS) * len(DETECTORS) * (len(ARMS) + 1) and len(st) == len(YEARS) * (len(ARMS) + 1) * len(STATE_KEYS) and st[st.metric.eq("auprc_pos_gt800")].value.isna().all()
    ap1 = np.load(BOOT / "ap_2015_D1.npy"); m = pd.read_csv(OUT / "2015/eval/METRICS.csv"); m = m[m.detector.eq("D1")]; assert abs(ap1.mean(axis=1) - m.auprc.to_numpy()).max() < 0.05      # resampled values centre on the point values
    print("SELFTEST ok", {k: s["four_years"][k]["wording"] for k in COMPARISONS}, "both:", s["four_years"]["both_backbones"]); shutil.rmtree(base)


# ---------------------------------------------------------------- implementation check on 2013 dev (no sealed file; D4 / D5 on real tables only)
def cmd_check2013(jobs, threads):
    from sklearn.metrics import average_precision_score
    L = Layout(2013); ev = L.out / "eval"; runs = A13 / "ibm_normal_impl_v1/runs"; fits = {20261108: 0, 20261109: 1}
    seeds = {fs: [20261100 + 10 * i + j for j in range(4)] + [20261200 + 100 * i + j for j in range(8)] for fs, i in fits.items()}
    reg = pd.DataFrame([dict(kind="generation", arm="RA", fit=fs, gen=gs, path=str(runs / f"RA_{fs}" / f"generated_validation_{gs}.parquet")) for fs in fits for gs in seeds[fs]]
                       + [dict(kind="real_subset", arm="ceiling", fit=CEIL_SEED + i, gen=0, path=str(L.prep / "train.parquet")) for i in range(CEIL_DRAWS)])
    assert all(Path(p).exists() for p in reg.path)
    m, info = score_tables(reg, L.prep / "validation.parquet", ev, list(DETECTORS), {"D1", "D2", "D3"}, jobs, threads); res = dict(info={k: v for k, v in info.items() if k != "feature_vocabulary"}, held_out_detectors_on_synthetic=False)
    docs = ROOT / "docs"
    stored = {"D1": docs / "ibm_normal_impl_v1/a1/utility_detector_stable/UTILITY_ALL.csv", "D2": docs / "ibm_normal_impl_v1/a1/utility_detector_logistic/UTILITY_ALL.csv",
              "D3": docs / "ibm_rtf_fits_v1/utility_detector_stable_features_no_position/UTILITY_ALL.csv", "D4": docs / "ibm_tabformer_v1/utility_detector_forest_real_only/UTILITY_ALL.csv",
              "D5": docs / "ibm_tabformer_v1/utility_detector_mlp_real_only/UTILITY_ALL.csv"}
    for dk, p in stored.items():
        u = pd.read_csv(p); md = m[m.detector.eq(dk)]; diffs = []
        g = u[u.kind.eq("generation") & u.model_name.eq("RA")] if "model_name" in u else u.iloc[0:0]
        for r in md[md.kind.eq("generation")].itertuples():
            x = g[(g.fit_seed.astype(float).astype(int) == r.fit) & (g.generation_seed.astype(float).astype(int) == r.gen)].history_auprc
            assert len(x) == 1, (dk, r.fit, r.gen, len(x)); diffs.append(abs(float(x.iloc[0]) - r.auprc))
        c = u[u.kind.eq("real_subset")]; cd = [abs(float(c[c.draw.astype(float).astype(int) == r.fit].history_auprc.iloc[0]) - r.auprc) for r in md[md.kind.eq("real_subset")].itertuples()]
        res[dk] = dict(generations_compared=len(diffs), max_abs_diff_generations=float(max(diffs)) if diffs else None, ceilings_compared=len(cd), max_abs_diff_ceilings=float(max(cd)), mean_auprc={k: float(v) for k, v in md.groupby("arm").auprc.mean().items()})
    su = pd.read_csv(docs / "ibm_rtf_fits_v1/utility_detector_stable_states/UTILITY_ALL.csv"); su = su[su.kind.eq("generation") & su.model_name.eq("RA")]; md = m[m.detector.eq("D1") & m.kind.eq("generation")]; sd = []
    for r in md.itertuples():
        x = su[(su.fit_seed.astype(float).astype(int) == r.fit) & (su.generation_seed.astype(float).astype(int) == r.gen)].iloc[0]
        sd += [abs(float(x[f"history_{k}"]) - getattr(r, k)) for k in STATE_KEYS if pd.notna(x[f"history_{k}"])]
    res["state_metrics_max_abs_diff"] = float(max(sd))
    # weighted bootstrap formulas: (a) weights of one reproduce the point values, (b) scikit-learn with sample weights, (c) an explicitly resampled table
    rows = pd.read_parquet(ev / "test_rows.parquet"); ids = np.sort(rows.entity_id.unique()); cust = np.searchsorted(ids, rows.entity_id.to_numpy()); y = rows.y.to_numpy(); S = np.load(ev / "scores_D1.npy")
    md = m[m.detector.eq("D1")].sort_values("table").reset_index(drop=True); ones = np.ones((1, len(rows)), dtype=np.int32); rng = np.random.default_rng(1); cnt = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=3).astype(np.int32); W = cnt[:, cust]
    bd = bands(rows.event_index.to_numpy(dtype=float)); a = b = c = 0.0
    for t in (0, 7, 23, 30):
        s = S[t].astype(np.float64); a = max(a, abs(float(ap_weighted(s, y, ones)[0]) - md.auprc[t])); rw = recall_weighted(s, rows["first"].to_numpy(), rows["later"].to_numpy(), ones)[0]
        a = max(a, abs(rw[0] - md.onset_recall_top1[t]), abs(rw[1] - md.continuation_recall_top1[t]))
        for name, col in (("200_800", "auprc_pos_200_800"), ("gt800", "auprc_pos_gt800")):
            a = max(a, abs(float(ap_weighted(s, y, ones, bd[name])[0]) - md[col][t]))
        apw = ap_weighted(s, y, W)
        for k in range(3):
            b = max(b, abs(float(apw[k]) - float(average_precision_score(y, s, sample_weight=W[k]))))
            rep = np.repeat(np.arange(len(rows)), W[k])      # explicit table: every drawn copy of a customer is a separate customer
            copy = np.concatenate([np.arange(w) for w in W[k]]); frame = pd.DataFrame(dict(entity_id=rows.entity_id.to_numpy()[rep] * 1000 + copy, event_index=rows.event_index.to_numpy()[rep], y=y[rep]))
            o = np.lexsort((frame.event_index.to_numpy(), frame.entity_id.to_numpy())); frame = frame.iloc[o].reset_index(drop=True); sm = fu.state_metrics(frame, s[rep][o]); rk = recall_weighted(s, rows["first"].to_numpy(), rows["later"].to_numpy(), W[k:k + 1])[0]
            c = max(c, abs(sm["onset_recall_top1"] - rk[0]), abs(sm["continuation_recall_top1"] - rk[1]), abs(sm["auprc_pos_gt800"] - float(ap_weighted(s, y, W[k:k + 1], bd["gt800"])[0])))
    res["weighted_formulas"] = dict(unit_weights_vs_point_max_abs_diff=float(a), ap_vs_sklearn_sample_weight_max_abs_diff=float(b), states_vs_explicitly_resampled_table_max_abs_diff=float(c))
    ok = all(res[d]["max_abs_diff_ceilings"] < 1e-9 for d in DETECTORS) and all(res[d]["max_abs_diff_generations"] < 1e-9 for d in ("D1", "D2", "D3")) and res["state_metrics_max_abs_diff"] < 1e-9 and max(a, b, c) < 1e-9
    res["all_reproduced"] = bool(ok); write(L.rep / "CHECK_EVALUATION.json", res); print("CHECK", json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["score", "bootstrap", "summary", "check2013", "selftest"]); ap.add_argument("--year", type=int); ap.add_argument("--open-sealed", action="store_true")
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
    {"score": lambda: cmd_score(a.year, a.open_sealed, a.jobs, a.threads), "bootstrap": lambda: cmd_bootstrap(a.jobs), "summary": cmd_summary, "check2013": lambda: cmd_check2013(a.jobs, a.threads),
     "selftest": lambda: cmd_selftest(a.jobs)}[a.command]()
