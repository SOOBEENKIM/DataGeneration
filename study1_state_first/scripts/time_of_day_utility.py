"""time_of_day_utility_v1: does the registered detector, trained on real data, detect fraud better when it is given the time of day?

Diagnostic measurement only (no generator change, training of a generator, generation or evaluation of synthetic data). CPU.
Protocol: study1_state_first/time_of_day_utility_v1/PROTOCOL.md (registered before any result).
Only rows of the 1,000 train customers are kept; development / test rows are dropped while loading (onset_information.load).

    python -I study1_state_first/scripts/time_of_day_utility.py --raw <card_transaction.v1.csv>
    python -I study1_state_first/scripts/time_of_day_utility.py --selftest <dir> [--plant]     # made-up fixture, checks skipped
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import benchmarks.fraud_utility as fu  # noqa: E402
import onset_information as oi  # noqa: E402

OUT = ROOT / "study1_state_first/time_of_day_utility_v1/reports"
YEARS = [2013, 2010, 2012]            # 2011 is left out: 4 fraud customers among the train customers (known from onset_information_v1)
SEEDS = [20261130, 20261131, 20261132]
NULL = 20
DETECTOR = "stable"                   # the registered detector of the IBM evaluation (ibm_eval_frame_v2, D1)
THRESHOLD = .02
ARMS = {"T0": [], "T1": ["hour_of_day"], "T2": ["hour_of_day", "day_of_week"], "T3": ["hour_of_day", "hour_vs_usual"]}
BANDS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]


def frame(win):
    """One year of train customers in the column layout of the prepared tables (scripts/run_ibm_tabformer_argn.py, prepare)."""
    w = win.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True); g = w.groupby("user", sort=False)
    f = pd.DataFrame(dict(entity_id=w.user.to_numpy(), event_index=g.cumcount().to_numpy(), gap=g.timestamp.diff().to_numpy()))
    f[fu.MERCHANT] = w.merchant.astype(str).to_numpy(); f[fu.AMOUNT] = w.amount.astype(float).to_numpy()
    f["category"] = w.mcc.astype(int).astype(str).to_numpy(); f["use_chip"] = w.use_chip.astype(str).to_numpy()
    f[fu.LABEL] = w.is_fraud.astype(int).to_numpy(); f["timestamp"] = w.timestamp.to_numpy()
    return f


def add_time(feat):
    """Time-of-day columns. None uses a label; `hour_vs_usual` uses only the customer's strictly earlier events of the same year."""
    d = feat; ts = d.timestamp.to_numpy()
    d["hour_of_day"] = (ts % 86400) / 3600.0
    d["day_of_week"] = ((ts // 86400) + 4) % 7
    ang = d.hour_of_day.to_numpy() * (2 * np.pi / 24); g = d.entity_id.to_numpy()
    s = pd.Series(np.sin(ang)).groupby(g, sort=False).cumsum().to_numpy() - np.sin(ang)     # sums over strictly earlier events
    c = pd.Series(np.cos(ang)).groupby(g, sort=False).cumsum().to_numpy() - np.cos(ang)
    diff = np.abs(ang - np.arctan2(s, c)) % (2 * np.pi); diff = np.minimum(diff, 2 * np.pi - diff) * (24 / (2 * np.pi))
    d["hour_vs_usual"] = np.where(d.event_index.to_numpy() >= 5, diff, np.nan)                # circular distance in hours, 0..12
    return d


def cv(feat, cols, seed, hour=None):
    """Customer-grouped 5-fold; the registered detector is trained on the training folds as they are (no resampling, no weights)."""
    y = feat.y.to_numpy(); users = feat.entity_id.to_numpy(); X = feat[cols].to_numpy(dtype=float)
    if hour is not None:
        X[:, cols.index("hour_of_day")] = hour
    out = []
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, users)):
        clf = fu.HistGradientBoostingClassifier(random_state=seed, **fu.DETECTORS[DETECTOR]).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]; test = feat.iloc[te].reset_index(drop=True)
        st = fu.state_metrics(test, p)
        out.append(dict(fold=f, fraud_rows=int(y[te].sum()), auprc=float(average_precision_score(y[te], p)), auroc=float(roc_auc_score(y[te], p)),
                        onset_recall_top1=st["onset_recall_top1"], continuation_recall_top1=st["continuation_recall_top1"]))
    return out


def hour_profile(feat, year, rng):
    y = feat.y.to_numpy(); h = feat.hour_of_day.to_numpy(); first = (y == 1) & (pd.Series(y).groupby(feat.entity_id.to_numpy(), sort=False).cumsum().to_numpy() == 1)
    hist = lambda m: np.bincount(h[m].astype(int), minlength=24) / max(1, len(h[m]))  # noqa: E731  (m: boolean mask or index array)
    normal, fraud = hist(y == 0), hist(y == 1); tv = float(.5 * np.abs(normal - fraud).sum())
    idx = np.flatnonzero(y == 0); floor = [float(.5 * np.abs(normal - hist(rng.choice(idx, int(y.sum()), replace=False))).sum()) for _ in range(200)]
    rows = []
    for name, m in (("normal", y == 0), ("fraud", y == 1), ("first_fraud_of_customer", first)):
        hh = hist(m)
        rows.append(dict(year=year, rows_kind=name, rows=int(m.sum()), **{b: float(hh[4 * i:4 * i + 4].sum()) for i, b in enumerate(BANDS)}))
    return rows, dict(tv_fraud_vs_normal_24bins=tv, tv_floor_same_size_normal_sample_q95=float(np.quantile(floor, .95)))


def run_year(d, year, selftest):
    win, _ = oi.window(d, year)
    stats = dict(customers=int(win.user.nunique()), frauds=int(win.is_fraud.sum()), fraud_customers=int(win[win.is_fraud.eq(1)].user.nunique()))
    if year == 2013 and not selftest and stats != oi.EXPECT_2013:
        sys.exit(f"STOP: 2013 train statistics {stats} differ from the recorded {oi.EXPECT_2013}")
    fr = frame(win); vocab = fu.configure(fr)          # vocabulary from the train customers of this year (the development table is not read)
    feat = fu.features(fr); assert feat.entity_id.to_numpy().tolist() == fr.entity_id.to_numpy().tolist()
    feat["timestamp"] = fr.timestamp.to_numpy(); feat = add_time(feat)
    base = list(fu.ROW) + list(fu.HISTORY); rows = []
    for seed in SEEDS:
        for arm, extra in ARMS.items():
            for r in cv(feat, base + extra, seed):
                rows.append(dict(year=year, arm=arm, seed=seed, **r))
            print(year, seed, arm, round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm and r["seed"] == seed])), 4), flush=True)
    t = pd.DataFrame(rows); m = t.groupby("arm")[["auprc", "auroc", "onset_recall_top1", "continuation_recall_top1"]].mean()
    per_seed = t.groupby(["seed", "arm"]).auprc.mean().unstack("arm"); d_seed = (per_seed.T1 - per_seed.T0).tolist()
    # null: the hour column shuffled within each customer (keeps each customer's own hours, breaks which row has which hour)
    rng = np.random.default_rng(20261130 + year); users = feat.entity_id.to_numpy(); h = feat.hour_of_day.to_numpy(); null = []
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True]); t0_seed0 = float(per_seed.T0.loc[SEEDS[0]])
    for k in range(NULL):
        hs = h.copy()
        for a, b in zip(starts[:-1], starts[1:]):
            hs[a:b] = h[a:b][rng.permutation(b - a)]
        null.append(float(np.mean([r["auprc"] for r in cv(feat, base + ARMS["T1"], SEEDS[0], hour=hs)])) - t0_seed0)
        print(year, "null", k, round(null[-1], 4), flush=True)
    prof, tv = hour_profile(feat, year, rng)
    diff = float(m.loc["T1", "auprc"] - m.loc["T0", "auprc"]); q95 = float(np.quantile(null, .95)); seed0 = float(per_seed.T1.loc[SEEDS[0]] - t0_seed0)
    summ = dict(year=year, window=stats, rows=int(len(feat)), vocabulary=dict(categories=len(vocab["categories"]), channels=vocab["channels"]),
                **{k: {a: float(b) for a, b in m[k].items()} for k in m.columns},
                t1_minus_t0_auprc=diff, t1_minus_t0_auprc_by_seed=[float(v) for v in d_seed], t1_minus_t0_auprc_seed0=seed0,
                t2_minus_t0_auprc=float(m.loc["T2", "auprc"] - m.loc["T0", "auprc"]), t3_minus_t0_auprc=float(m.loc["T3", "auprc"] - m.loc["T0", "auprc"]),
                null_shuffled_within_customer=dict(mean=float(np.mean(null)), q95=q95, max=float(np.max(null))), hour_profile=tv,
                passes=bool(diff >= THRESHOLD and min(d_seed) > 0 and seed0 > q95))
    return t, summ, prof


def fixture(path, plant, seed=11):
    """Made-up data. Fraud is more often online and larger. With `plant`, fraud also happens at night while normal events happen by day."""
    rng = np.random.default_rng(seed); rows = []
    for u in range(1400):
        for yr in range(2011, 2014):
            n = int(rng.integers(40, 90)); ev = []
            for _ in range(n):
                f = rng.random() < .004; day = int(rng.integers(0, 336))
                minute = int(rng.integers(0, 300)) if (plant and f and rng.random() < .8) else int(rng.integers(480, 1320)) if plant else int(rng.integers(0, 1440))
                ev.append((day * 1440 + minute, f))
            for tmin, f in sorted(ev):
                day = tmin // 1440; online = rng.random() < (.6 if f else .2)
                rows.append((u, u % 3, yr, day // 28 + 1, day % 28 + 1, f"{tmin % 1440 // 60:02d}:{tmin % 60:02d}", f"${rng.gamma(2, 45 if f else 30):.2f}",
                             "Online Transaction" if online else "Swipe Transaction", int(rng.integers(0, 60)), ["CA", "NY", "TX"][u % 3], int(5000 + rng.integers(0, 20)), "Yes" if f else "No"))
    pd.DataFrame(rows, columns=oi.COLS).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw"); ap.add_argument("--selftest"); ap.add_argument("--plant", action="store_true"); a = ap.parse_args()
    global NULL, YEARS, SEEDS
    t0 = time.time(); out = OUT
    if a.selftest:
        d = Path(a.selftest); d.mkdir(parents=True, exist_ok=True); raw = d / "fixture.csv"; fixture(raw, a.plant)
        out = d / "reports"; NULL, YEARS, SEEDS = 3, [2013, 2012], SEEDS[:2]
    else:
        raw = Path(a.raw); h = oi.sha(raw)
        if h != oi.RAW_SHA:
            sys.exit(f"STOP: raw sha256 {h} differs from the recorded one")
    out.mkdir(parents=True, exist_ok=True)
    d, info = oi.load(raw); print("loaded", info, round(time.time() - t0), "s", flush=True)
    summary = dict(protocol="study1_state_first/time_of_day_utility_v1/PROTOCOL.md", selftest=bool(a.selftest), planted=bool(a.plant), load=info, detector=DETECTOR,
                   threshold=THRESHOLD, years={}, rows_of_development_or_test_customers_used=0)
    arms, profs = [], []
    for year in YEARS:
        t, s, prof = run_year(d, year, bool(a.selftest)); arms.append(t); profs += prof; summary["years"][str(year)] = s
        print(year, json.dumps({k: s[k] for k in ["auprc", "t1_minus_t0_auprc", "t1_minus_t0_auprc_by_seed", "null_shuffled_within_customer", "passes"]}), flush=True)
        (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    rep = [summary["years"][str(y)]["passes"] for y in YEARS if y != 2013]; p13 = summary["years"]["2013"]["passes"]
    summary["judgement"] = dict(time_of_day_is_useful_for_the_task=bool(p13 and sum(rep) >= 1), in_every_year=bool(p13 and all(rep)))
    summary["seconds"] = round(time.time() - t0)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    pd.concat(arms).to_csv(out / "ARMS.csv", index=False); pd.DataFrame(profs).to_csv(out / "HOUR_PROFILE.csv", index=False)
    print(json.dumps(summary["judgement"]), summary["seconds"], "s")


if __name__ == "__main__":
    main()
