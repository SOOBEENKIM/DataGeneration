"""ibm_time_diag_v1 (docs/ibm_time_diag_v1/PROTOCOL.md): does the time structure connect to the utility gap left in normal rows?
    OMP_NUM_THREADS=4 ./run python scripts/diag_time_structure.py [--jobs 10]
T1 feature-group ablation, T2 controls that change only the gaps of normal rows, T3 a table of time statistics.
CPU only; 2013 train + dev + the 24 independent dev generations of ibm_normal_impl_v1 (arms B, RA); never a test file; trains detectors only.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from scipy import stats as ss
from sklearn.metrics import average_precision_score
import benchmarks.fraud_utility as fu  # noqa: E402
import diag_utility_gap as dg  # noqa: E402

OUT = ROOT / "docs/ibm_time_diag_v1"; RUNS = ROOT / "artifacts/ibm_normal_impl_v1/runs"; ARMS = ("B", "RA"); DAY = 86400.0
T4_ARM = "RA"
GENS = [(fs, gs) for fs, seeds in {20261108: [*range(20261100, 20261104), *range(20261200, 20261208)], 20261109: [*range(20261110, 20261114), *range(20261300, 20261308)]}.items() for gs in seeds]
TRAIN = None; IDS = None; TEST = None


def load(src, i):
    if src == "real":
        pick = np.random.default_rng(dg.SEED + i).choice(IDS, size=dg.N_DEV, replace=False); d = TRAIN[TRAIN.entity_id.isin(pick)]
    elif src == "RTF":      # ibm_rtf_reseed_v1: the comparator RTF + table at the same (fit, generation seed)
        fs, gs = GENS[i]; d = pd.read_parquet(ROOT / "artifacts/ibm_realtabformer_v1/runs" / f"rtf_table_{fs}" / f"generated_validation_{gs}.parquet")
    else:
        fs, gs = GENS[i]; d = pd.read_parquet(RUNS / f"{src}_{fs}" / f"generated_validation_{gs}.parquet")
    return d.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)


def normal_gaps(d):
    """Positions and values of the gaps of normal rows (the first event of a customer has no gap)."""
    gap = pd.to_numeric(d.gap, errors="coerce").to_numpy(dtype=float); lab = pd.to_numeric(d[fu.LABEL], errors="coerce").fillna(0).to_numpy()
    idx = np.flatnonzero((lab == 0) & np.isfinite(gap)); return idx, gap


def permuted(d, rng):
    idx, gap = normal_gaps(d); ent = pd.factorize(d.entity_id.to_numpy()[idx])[0]
    src = np.lexsort((rng.random(len(idx)), ent)); dst = np.argsort(ent, kind="stable"); new = gap.copy(); new[idx[dst]] = gap[idx[src]]; out = d.copy(); out["gap"] = new; return out


def remapped(d, ref):
    """Keep the rank of each normal-row gap, take the value from the normal-row gap distribution of `ref`."""
    idx, gap = normal_gaps(d); ridx, rgap = normal_gaps(ref); u = (ss.rankdata(gap[idx], method="average") - .5) / len(idx)
    new = gap.copy(); new[idx] = np.quantile(rgap[ridx], u); out = d.copy(); out["gap"] = new; return out


def time_stats(d):
    idx, gap = normal_gaps(d); g = gap[idx]; lab = pd.to_numeric(d[fu.LABEL], errors="coerce").fillna(0).to_numpy(); ent = d.entity_id.to_numpy()
    allgap = np.where(np.isfinite(gap), gap, 0.0); t = pd.Series(allgap).groupby(ent, sort=False).cumsum().to_numpy(); span = pd.Series(t).groupby(ent, sort=False).max() / DAY
    out = dict(span_days_median=float(span.median()), span_days_p10=float(span.quantile(.1)), span_days_p90=float(span.quantile(.9)), events_per_customer_median=float(pd.Series(ent).value_counts().median()))
    for q in (.1, .25, .5, .75, .9, .99):
        out[f"gap_hours_p{int(q * 100)}"] = float(np.quantile(g, q) / 3600)
    for name, lo, hi in (("le_1min", -1, 60), ("lt_10min", -1, 599.999), ("lt_1h", -1, 3599.999), ("1h_6h", 3599.999, 21599.999), ("6h_24h", 21599.999, 86399.999), ("ge_1d", 86399.999, np.inf), ("ge_7d", 7 * 86400 - .001, np.inf)):
        out[f"share_{name}"] = float(((g > lo) & (g <= hi)).mean())
    out["share_whole_minute"] = float((np.abs(g / 60 - np.round(g / 60)) < 1e-6).mean())
    # lag-1 autocorrelation of the log gap between consecutive normal rows of a customer
    lg = np.log1p(np.clip(gap, 0, None)); prev_ok = np.r_[False, (ent[1:] == ent[:-1])] & (lab == 0) & np.r_[False, lab[:-1] == 0] & np.isfinite(gap) & np.r_[False, np.isfinite(gap[:-1])]
    a, b = lg[prev_ok], lg[np.flatnonzero(prev_ok) - 1]; out["log_gap_autocorr_lag1"] = float(np.corrcoef(a, b)[0, 1])
    f = pd.DataFrame(dict(e=ent, lg=np.where(np.isfinite(gap), lg, np.nan))); mu = f.groupby("e", sort=False).lg.transform("mean").to_numpy(); out["log_gap_autocorr_lag1_within_customer"] = float(np.corrcoef(a - mu[prev_ok], b - mu[np.flatnonzero(prev_ok) - 1])[0, 1])
    # concentration of the daily and weekly phase of event times, per customer (resultant length; no absolute clock needed)
    for name, period in (("daily", DAY), ("weekly", 7 * DAY)):
        z = np.exp(2j * np.pi * t / period); r = pd.DataFrame(dict(e=ent, re=z.real, im=z.imag)).groupby("e", sort=False).mean(); out[f"phase_concentration_{name}_median"] = float(np.hypot(r.re, r.im).median())
    # events per day (day boundaries anchored at the customer's first event)
    day = np.floor(t / DAY).astype(np.int64); cnt = pd.Series(1, index=pd.MultiIndex.from_arrays([ent, day])).groupby(level=[0, 1]).sum(); per = cnt.groupby(level=0)
    ndays = np.ceil(span.clip(lower=1)); active = per.size().reindex(span.index); out["active_day_share_median"] = float((active / ndays).median()); out["events_per_active_day_mean"] = float(cnt.mean())
    out["share_active_days_with_3plus"] = float((cnt >= 3).mean()); tot = per.sum().reindex(span.index); mean_c = tot / ndays; var_c = (per.apply(lambda x: float((x ** 2).sum())).reindex(span.index) / ndays) - mean_c ** 2
    out["daily_count_fano_median"] = float((var_c / mean_c).median())
    med = f.groupby("e", sort=False).lg.transform(lambda x: x.shift().rolling(20, min_periods=5).median()).to_numpy(); rel = lg - med; ok = (lab == 0) & np.isfinite(rel); out["gap_vs_med20_sd_normal"] = float(np.std(rel[ok]))
    okf = (lab == 1) & np.isfinite(rel); out["gap_vs_med20_mean_fraud"] = float(np.mean(rel[okf])) if okf.any() else float("nan"); return out


def _job(job):
    from threadpoolctl import threadpool_limits
    kind, i, what = job; t0 = time.time(); rows = []; cols = dg.cols_all(); G = dg.groups(cols)
    with threadpool_limits(4):
        if kind == "ablate":               # T1 (+ T3 statistics of the same frame)
            d = load(what, i); f = fu.features(d)
            for name, drop in [("all", [])] + [(f"no_{g}", v) for g, v in G.items()]:
                use = [c for c in cols if c not in set(drop)]; clf = fu.fit(f, use, detector="stable"); rows.append(dict(test="T1", source=what, draw=i, features=name, history_auprc=float(average_precision_score(TEST.y, clf.predict_proba(TEST[use].to_numpy())[:, 1]))))
            rows.append(dict(test="T3", source=what, draw=i, **time_stats(d)))
        else:                               # T2: only the gaps of normal rows change
            rng = np.random.default_rng([20261112, i]); real = load("real", i); ra = load("RA", i)
            d = dict(real_perm=lambda: permuted(real, rng), real_marg=lambda: remapped(real, ra), real_both=lambda: permuted(remapped(real, ra), rng), RA_marg=lambda: remapped(ra, real))[what]()
            f = fu.features(d); clf = fu.fit(f, cols, detector="stable"); rows.append(dict(test="T2", source=what, draw=i, features="all", history_auprc=float(average_precision_score(TEST.y, clf.predict_proba(TEST[cols].to_numpy())[:, 1]))))
            rows.append(dict(test="T3", source=what, draw=i, **time_stats(d)))
    for r in rows:
        r["seconds"] = round(time.time() - t0, 1)
    return rows


def _t4(i):
    """Amendment 1: the four row-swap constructs with all features and without the position feature."""
    from threadpoolctl import threadpool_limits
    t0 = time.time(); cols = dg.cols_all(); rows = []
    with threadpool_limits(4):
        F = dict(real=fu.features(load("real", i)), RA=fu.features(load(T4_ARM, i)))      # the key stays "RA": it means "the synthetic arm"
        for kind, (fs, ns) in dict(RR=("real", "real"), SS=("RA", "RA"), SfRn=("RA", "real"), RfSn=("real", "RA")).items():
            tr = pd.concat([F[fs][F[fs].y.eq(1)], F[ns][F[ns].y.eq(0)]], ignore_index=True)
            for name, use in (("all", cols), ("no_position", [c for c in cols if c != "log_position"])):
                clf = fu.fit(tr, use, detector="stable"); rows.append(dict(test="T4", kind=kind, draw=i, features=name, history_auprc=float(average_precision_score(TEST.y, clf.predict_proba(TEST[use].to_numpy())[:, 1])), seconds=round(time.time() - t0, 1)))
    return rows


def main_t4(a):
    global TRAIN, IDS, TEST
    t0 = time.time(); dev = pd.read_parquet(dg.PREP / "validation.parquet"); fu.configure(dev); TEST = fu.features(dev); TRAIN = pd.read_parquet(dg.PREP / "train.parquet"); IDS = np.sort(TRAIN.entity_id.unique()); rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for k, out in enumerate(ex.map(_t4, range(a.limit))):
            rows += out; print(f"{k + 1}/{a.limit}", {(r["kind"], r["features"]): round(r["history_auprc"], 4) for r in out}, f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "T4_FITS.csv", index=False); w = res.pivot(index="draw", columns=["features", "kind"], values="history_auprc").sort_index(); S = dict(generations=a.limit, detector="stable", test_read=False)
    for f in ("all", "no_position"):
        x = w[f]; S[f] = dict(means={k: float(x[k].mean()) for k in x.columns}, gap_RR_minus_SS=contrast(x.RR - x.SS), fraud_side_residual_RR_minus_SfRn=contrast(x.RR - x.SfRn), normal_side_SfRn_minus_SS=contrast(x.SfRn - x.SS), RfSn_minus_SS=contrast(x.RfSn - x.SS))
    S["residual_reduction_all_minus_no_position"] = contrast((w["all"].RR - w["all"].SfRn) - (w["no_position"].RR - w["no_position"].SfRn)); S["gain_from_dropping_position"] = {k: contrast(w["no_position"][k] - w["all"][k]) for k in ("RR", "SS", "SfRn", "RfSn")}
    r0, r1 = S["all"]["fraud_side_residual_RR_minus_SfRn"], S["no_position"]["fraud_side_residual_RR_minus_SfRn"]; a_ = bool(abs(r1["mean"]) <= 2 * r1["se"]); b_ = bool(r1["mean"] <= .5 * r0["mean"])
    S["J3"] = dict(a_within_2se_of_zero=a_, b_halved=b_, verdict="the fraud-side residual is the position (timing) of fraud" if a_ and b_ else "partly" if a_ or b_ else "no"); S["seconds"] = round(time.time() - t0, 1)
    (OUT / "T4_SUMMARY.json").write_text(json.dumps(S, indent=1) + "\n")
    for k in ("all", "no_position"):
        print(k, {q: round(v, 4) for q, v in S[k]["means"].items()}, {q: (round(v["mean"], 4), round(v["se"], 4)) for q, v in S[k].items() if q != "means"})
    print("gain from dropping position", {k: (round(v["mean"], 4), round(v["se"], 4)) for k, v in S["gain_from_dropping_position"].items()}); print("J3", S["J3"], "done", round(time.time() - t0), "s")


BANDS = [0, 5, 20, 50, 100, 200, 400, 800, 10 ** 9]; BAND_NAMES = ["0-4", "5-19", "20-49", "50-99", "100-199", "200-399", "400-799", "800+"]


def _t5(job):
    """Amendment 2: normal-row statistics by event-index band."""
    src, i = job; f = fu.features(load(src, i)); band = pd.cut(f.event_index, BANDS, right=False, labels=BAND_NAMES); n = f[f.y.eq(0)]; g = n.groupby(band[n.index], observed=False)
    out = pd.DataFrame(dict(novel_merchant=1 - g.seen_merchant.mean(), seen_merchants_5=g.seen_merchants_5.mean(), log_amount_mean=g.log_amount.mean(), amount_vs_med20_sd=g.amount_vs_med20.std(), log_gap_mean=g.log_gap.mean(),
                            gap_vs_med20_mean=g.gap_vs_med20.mean(), same_category_5=g.same_category_5.apply(lambda x: float(x.fillna(0).mean())), row_share=g.size() / len(n)))
    for c in [c for c in f.columns if c.startswith("chan_")]:
        out[c] = g[c].mean()
    out["fraud_rate"] = f.groupby(band, observed=False).y.mean(); out = out.reset_index(names="band"); out.insert(0, "draw", i); out.insert(0, "source", src); return out


def main_t5(a):
    global TRAIN, IDS
    t0 = time.time(); dev = pd.read_parquet(dg.PREP / "validation.parquet"); fu.configure(dev); TRAIN = pd.read_parquet(dg.PREP / "train.parquet"); IDS = np.sort(TRAIN.entity_id.unique())
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = pd.concat(list(ex.map(_t5, [(s, i) for i in range(a.limit) for s in ("real", *ARMS)])), ignore_index=True)
    res.to_csv(OUT / "T5_PROFILE_BY_GENERATION.csv", index=False); long = res.melt(id_vars=["source", "draw", "band"], var_name="stat"); g = long.groupby(["stat", "band", "source"], observed=True).value
    tab = pd.DataFrame(dict(sub_min=g.min().xs("real", level="source"), sub_max=g.max().xs("real", level="source"), sub_mean=g.mean().xs("real", level="source"), **{m: g.mean().xs(m, level="source") for m in ARMS}))
    width = (tab.sub_max - tab.sub_min).replace(0, np.nan)
    for m in ARMS:
        tab[f"{m}_dist_in_ranges"] = (np.maximum(tab.sub_min - tab[m], tab[m] - tab.sub_max).clip(lower=0) / width).round(2); tab[f"{m}_minus_real"] = tab[m] - tab.sub_mean
    tab = tab.reset_index(); tab["band"] = pd.Categorical(tab.band, BAND_NAMES, ordered=True); tab = tab.sort_values(["stat", "band"]); tab.to_csv(OUT / "T5_PROFILE.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); print(tab.round(4).to_string(index=False)); print("done", round(time.time() - t0), "s")


T6_VARIANTS = [("all", None), ("no_position", None), ("lo50", ("lo", 50)), ("lo200", ("lo", 200)), ("lo400", ("lo", 400)), ("hi200", ("hi", 200)), ("hi800", ("hi", 800)), ("dropfraud200", ("drop", 200)), ("dropfraud400", ("drop", 400))]


def _t6(i):
    """Amendment 3: blunt the position feature below / above a cut (train and test alike), or remove early fraud rows from the training table."""
    from threadpoolctl import threadpool_limits
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time(); cols = dg.cols_all(); ip = cols.index("log_position"); Xte = TEST[cols].to_numpy(dtype=float); te_idx = TEST.event_index.to_numpy(dtype=float); rows = []
    with threadpool_limits(4):
        for src in ("real", T4_ARM):
            f = fu.features(load(src, i)); idx = f.event_index.to_numpy(dtype=float); y = f.y.to_numpy(); X = f[cols].to_numpy(dtype=float)
            for name, spec in T6_VARIANTS:
                Xtr, ytr, Xt, use = X, y, Xte, list(range(len(cols)))
                if name == "no_position":
                    use = [k for k in use if k != ip]
                elif spec and spec[0] in ("lo", "hi"):
                    fn = np.maximum if spec[0] == "lo" else np.minimum; Xtr = X.copy(); Xtr[:, ip] = np.log1p(fn(idx, spec[1])); Xt = Xte.copy(); Xt[:, ip] = np.log1p(fn(te_idx, spec[1]))
                elif spec and spec[0] == "drop":
                    keep = ~((y == 1) & (idx < spec[1])); Xtr, ytr = X[keep], y[keep]
                clf = HistGradientBoostingClassifier(random_state=20261108, **fu.DETECTORS["stable"]).fit(Xtr[:, use], ytr)
                rows.append(dict(test="T6", source="real" if src == "real" else "synth", draw=i, variant=name, history_auprc=float(average_precision_score(TEST.y, clf.predict_proba(Xt[:, use])[:, 1])), train_fraud=int(ytr.sum()),
                                 fraud_before_200=int(((y == 1) & (idx < 200)).sum()), fraud_before_400=int(((y == 1) & (idx < 400)).sum()), seconds=round(time.time() - t0, 1)))
    return rows


def main_t6(a):
    global TRAIN, IDS, TEST
    t0 = time.time(); dev = pd.read_parquet(dg.PREP / "validation.parquet"); fu.configure(dev); TEST = fu.features(dev); TRAIN = pd.read_parquet(dg.PREP / "train.parquet"); IDS = np.sort(TRAIN.entity_id.unique()); rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for k, out in enumerate(ex.map(_t6, range(a.limit))):
            rows += out; print(f"{k + 1}/{a.limit}", {(r["source"], r["variant"]): round(r["history_auprc"], 4) for r in out if r["variant"] in ("all", "no_position", "lo200", "hi800", "dropfraud200")}, f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "T6_FITS.csv", index=False); w = res.pivot(index="draw", columns=["source", "variant"], values="history_auprc").sort_index(); S = dict(generations=a.limit, arm=T4_ARM, detector="stable", test_read=False)
    one = res[res.variant.eq("all")]; S["fraud_rows"] = {s: dict(total=float(v.train_fraud.mean()), before_200=float(v.fraud_before_200.mean()), before_400=float(v.fraud_before_400.mean())) for s, v in one.groupby("source")}
    for s in ("real", "synth"):
        x = w[s]; S[s] = dict(means={k: float(x[k].mean()) for k, _ in T6_VARIANTS}, gain_over_all={k: contrast(x[k] - x["all"]) for k, _ in T6_VARIANTS if k != "all"})
    g = S["synth"]["gain_over_all"]; ref = g["no_position"]["mean"]; hit = lambda k: bool(g[k]["mean"] >= .5 * ref and g[k]["ci95"][0] > 0)
    early, late = hit("lo200"), hit("hi800"); S["J4"] = dict(reference_gain_no_position=ref, early=early, late=late, where="양쪽" if early and late else "앞쪽" if early else "뒤쪽" if late else "구간으로 갈리지 않음", early_synthetic_fraud_is_the_cause=hit("dropfraud200"))
    S["seconds"] = round(time.time() - t0, 1); (OUT / "T6_SUMMARY.json").write_text(json.dumps(S, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"); print("fraud rows", S["fraud_rows"])
    for s in ("real", "synth"):
        print(s, {k: round(v, 4) for k, v in S[s]["means"].items()}); print("   gain over all", {k: (round(v["mean"], 4), round(v["se"], 4)) for k, v in S[s]["gain_over_all"].items()})
    print("J4", {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in S["J4"].items()}, "done", round(time.time() - t0), "s")


def _t7(i):
    """Amendment 4: synthetic + synthetic for the four arms of ibm_normal_impl_v1 with all features, without position, and with position capped at 200."""
    from threadpoolctl import threadpool_limits
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time(); cols = dg.cols_all(); ip = cols.index("log_position"); Xte = TEST[cols].to_numpy(dtype=float); Xcap = Xte.copy(); Xcap[:, ip] = np.log1p(np.minimum(TEST.event_index.to_numpy(dtype=float), 200)); rows = []
    with threadpool_limits(4):
        for arm in ("B", "R", "BA", "RA"):
            f = fu.features(load(arm, i)); idx = f.event_index.to_numpy(dtype=float); y = f.y.to_numpy(); X = f[cols].to_numpy(dtype=float); Xc = X.copy(); Xc[:, ip] = np.log1p(np.minimum(idx, 200)); nop = [k for k in range(len(cols)) if k != ip]
            for name, Xtr, Xt, use in (("all", X, Xte, list(range(len(cols)))), ("no_position", X, Xte, nop), ("hi200", Xc, Xcap, list(range(len(cols))))):
                clf = HistGradientBoostingClassifier(random_state=20261108, **fu.DETECTORS["stable"]).fit(Xtr[:, use], y)
                rows.append(dict(test="T7", arm=arm, draw=i, variant=name, history_auprc=float(average_precision_score(TEST.y, clf.predict_proba(Xt[:, use])[:, 1])), seconds=round(time.time() - t0, 1)))
    return rows


def main_t7(a):
    global TRAIN, IDS, TEST
    t0 = time.time(); dev = pd.read_parquet(dg.PREP / "validation.parquet"); fu.configure(dev); TEST = fu.features(dev); TRAIN = pd.read_parquet(dg.PREP / "train.parquet"); IDS = np.sort(TRAIN.entity_id.unique()); rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for k, out in enumerate(ex.map(_t7, range(a.limit))):
            rows += out; print(f"{k + 1}/{a.limit}", {(r["arm"], r["variant"]): round(r["history_auprc"], 4) for r in out if r["variant"] != "hi200"}, f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "T7_FITS.csv", index=False); w = res.pivot(index="draw", columns=["arm", "variant"], values="history_auprc").sort_index(); S = dict(generations=a.limit, detector="stable", test_read=False); arms = ("B", "R", "BA", "RA")
    gain = {m: w[m]["no_position"] - w[m]["all"] for m in arms}; S["means"] = {m: {v: float(w[m][v].mean()) for v in ("all", "no_position", "hi200")} for m in arms}
    S["gain_no_position"] = {m: contrast(gain[m]) for m in arms}; S["gain_hi200"] = {m: contrast(w[m]["hi200"] - w[m]["all"]) for m in arms}; S["gain_no_position_vs_B"] = {m: contrast(gain[m] - gain["B"]) for m in ("R", "BA", "RA")}
    S["no_position_level_vs_B"] = {m: contrast(w[m]["no_position"] - w["B"]["no_position"]) for m in ("R", "BA", "RA")}; S["hi200_level_vs_B"] = {m: contrast(w[m]["hi200"] - w["B"]["hi200"]) for m in ("R", "BA", "RA")}
    d = S["gain_no_position_vs_B"]; ref = d["RA"]; hit = lambda m: bool(d[m]["mean"] >= .5 * ref["mean"] and d[m]["ci95"][0] > 0)
    S["J5"] = "부품이 손실을 키웠다는 증거 없음" if ref["ci95"][0] <= 0 else "둘 다" if hit("BA") and hit("R") else "금액 단계" if hit("BA") else "머무름" if hit("R") else "둘의 결합 또는 갈리지 않음"
    S["seconds"] = round(time.time() - t0, 1); (OUT / "T7_SUMMARY.json").write_text(json.dumps(S, indent=1, ensure_ascii=False) + chr(10), encoding="utf-8")
    for k in ("means", "gain_no_position", "gain_hi200", "gain_no_position_vs_B", "no_position_level_vs_B", "hi200_level_vs_B"):
        print(k, {m: ({q: round(x, 4) for q, x in v.items()} if k == "means" else (round(v["mean"], 4), round(v["se"], 4))) for m, v in S[k].items()})
    print("J5", S["J5"], "done", round(time.time() - t0), "s")


def main_t1(a):
    """ibm_rtf_reseed_v1: the T1 feature-group ablation and the T3 time statistics for the arms in --arms only (no T2 controls)."""
    global TRAIN, IDS, TEST
    t0 = time.time(); dev = pd.read_parquet(dg.PREP / "validation.parquet"); fu.configure(dev); TEST = fu.features(dev); TRAIN = pd.read_parquet(dg.PREP / "train.parquet"); IDS = np.sort(TRAIN.entity_id.unique()); rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for k, out in enumerate(ex.map(_job, [("ablate", i, s) for i in range(a.limit) for s in ARMS])):
            rows += out; r = out[0]; print(f"{k + 1} T1 {r['source']:6s} draw={r['draw']} auprc={r['history_auprc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows); res[res.test.eq("T1")][["test", "source", "draw", "features", "history_auprc"]].to_csv(OUT / "T1_FITS.csv", index=False)
    stat_cols = [c for c in res.columns if c not in ("test", "source", "draw", "features", "history_auprc", "seconds")]; res[res.test.eq("T3")][["source", "draw", *stat_cols]].to_csv(OUT / "TIME_STATS_BY_GENERATION.csv", index=False); print("done", round(time.time() - t0), "s")


def contrast(d):
    d = np.asarray(d, float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se); return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))


def main():
    global TRAIN, IDS, TEST
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=10); ap.add_argument("--limit", type=int, default=24); ap.add_argument("--t4", action="store_true"); ap.add_argument("--t5", action="store_true"); ap.add_argument("--t6", action="store_true"); ap.add_argument("--t7", action="store_true"); ap.add_argument("--t1", action="store_true")
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--t4-arm", default="RA"); ap.add_argument("--out"); a = ap.parse_args()      # ibm_merchant_gate_v1: the same T4 / T5 for another arm, into another folder
    global OUT, ARMS, T4_ARM
    OUT = ROOT / a.out if a.out else OUT; ARMS = tuple(a.arms) if a.arms else ARMS; T4_ARM = a.t4_arm; t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    if a.t4:
        return main_t4(a)
    if a.t5:
        return main_t5(a)
    if a.t6:
        return main_t6(a)
    if a.t7:
        return main_t7(a)
    if a.t1:
        return main_t1(a)
    dev = pd.read_parquet(dg.PREP / "validation.parquet"); fu.configure(dev); TEST = fu.features(dev); TRAIN = pd.read_parquet(dg.PREP / "train.parquet"); IDS = np.sort(TRAIN.entity_id.unique()); n = a.limit
    jobs = [("ablate", i, s) for i in range(n) for s in ("real", *ARMS)] + [("control", i, v) for i in range(n) for v in ("real_perm", "real_marg", "real_both", "RA_marg")]; rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:      # forked after TRAIN / TEST are set
        for k, out in enumerate(ex.map(_job, jobs)):
            rows += out; r = out[0]; print(f"{k + 1}/{len(jobs)} {r['test']} {r['source']:10s} draw={r['draw']} auprc={r['history_auprc']:.4f} {r['seconds']}s ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows); fits = res[res.test.ne("T3")][["test", "source", "draw", "features", "history_auprc"]]; fits.to_csv(OUT / "FITS.csv", index=False)
    stat_cols = [c for c in res.columns if c not in ("test", "source", "draw", "features", "history_auprc", "seconds")]; st = res[res.test.eq("T3")][["source", "draw", *stat_cols]]; st.to_csv(OUT / "TIME_STATS_BY_GENERATION.csv", index=False)
    w = fits[fits.test.eq("T1")].pivot(index="draw", columns=["source", "features"], values="history_auprc").sort_index(); S = dict(generations=n, detector="stable", test_read=False); T1 = {}
    for m in ARMS:
        gap_all = w[("real", "all")] - w[(m, "all")]; T1[m] = dict(real_all=float(w[("real", "all")].mean()), synth_all=float(w[(m, "all")].mean()), gap_all=contrast(gap_all))
        for fs in [c for c in w["real"].columns if c != "all"]:
            gap = w[("real", fs)] - w[(m, fs)]; T1[m][fs] = dict(real=float(w[("real", fs)].mean()), synth=float(w[(m, fs)].mean()), gap=contrast(gap), gap_reduction_vs_all=contrast(gap_all - gap))
    S["T1"] = T1; c = fits[fits.test.eq("T2")].pivot(index="draw", columns="source", values="history_auprc").sort_index(); rr, ra = w[("real", "all")], w[("RA", "all")]
    S["T2"] = dict(ceiling=float(rr.mean()), RA=float(ra.mean()), **{k: dict(mean=float(c[k].mean()), drop_from_ceiling=contrast(rr - c[k])) for k in ("real_perm", "real_marg", "real_both")}, RA_marg=dict(mean=float(c["RA_marg"].mean()), gain_over_RA=contrast(c["RA_marg"] - ra)))
    # T3: real train (all customers), real dev, the range over the 24 train subsamples, arm means
    ref = dict(real_train=time_stats(TRAIN.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)), real_dev=time_stats(dev.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)))
    g = st.groupby("source")[stat_cols]; tab = pd.DataFrame(dict(real_train=pd.Series(ref["real_train"]), real_dev=pd.Series(ref["real_dev"]), sub_min=g.min().loc["real"], sub_max=g.max().loc["real"], sub_mean=g.mean().loc["real"],
                                                               B=g.mean().loc["B"], RA=g.mean().loc["RA"], real_perm=g.mean().loc["real_perm"], real_marg=g.mean().loc["real_marg"], RA_marg=g.mean().loc["RA_marg"]))
    width = (tab.sub_max - tab.sub_min).replace(0, np.nan)
    for m in ARMS:
        tab[f"{m}_outside"] = (tab[m] < tab.sub_min) | (tab[m] > tab.sub_max); tab[f"{m}_dist_in_ranges"] = (np.maximum(tab.sub_min - tab[m], tab[m] - tab.sub_max).clip(lower=0) / width).round(2)
    tab.to_csv(OUT / "TIME_STATS.csv"); S["T3_outside_subsample_range"] = {m: tab.index[tab[f"{m}_outside"]].tolist() for m in ARMS}
    v = T1["RA"]["no_gap"]["gap_reduction_vs_all"]; j1 = dict(i_ablation=bool(v["mean"] >= .03 and v["ci95"][0] > 0), ii_degrade=bool(any(S["T2"][k]["drop_from_ceiling"]["mean"] >= .03 and S["T2"][k]["drop_from_ceiling"]["ci95"][0] > 0 for k in ("real_perm", "real_marg", "real_both"))),
                                                         iii_marginal_fix=bool(S["T2"]["RA_marg"]["gain_over_RA"]["mean"] >= .02 and S["T2"]["RA_marg"]["gain_over_RA"]["ci95"][0] > 0))
    S["J1"] = dict(**j1, connected=bool(any(j1.values()))); S["seconds"] = round(time.time() - t0, 1); (OUT / "SUMMARY.json").write_text(json.dumps(S, indent=1) + "\n")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    for m in ARMS:
        print(m, "all: real", round(T1[m]["real_all"], 4), "synth", round(T1[m]["synth_all"], 4), "gap", round(T1[m]["gap_all"]["mean"], 4))
        for fs, x in T1[m].items():
            if fs.startswith("no_"):
                print(f"   {fs:12s} real {x['real']:.4f} synth {x['synth']:.4f} gap {x['gap']['mean']:.4f}  reduction {x['gap_reduction_vs_all']['mean']:+.4f} +- {x['gap_reduction_vs_all']['se']:.4f}")
    print("T2", json.dumps({k: (round(x["mean"], 4), {a_: (round(b["mean"], 4), round(b["se"], 4)) for a_, b in x.items() if isinstance(b, dict)}) for k, x in S["T2"].items() if isinstance(x, dict)}))
    print(tab.round(3).to_string()); print("J1", S["J1"]); print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
