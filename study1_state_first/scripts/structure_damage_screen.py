"""structure_damage_v1: which structure of the real NORMAL rows does fraud detection depend on, and does losing it look like the known failure?

Diagnostic measurement only (no generator change, training of a generator, generation or evaluation of synthetic data). CPU.
Protocol: study1_state_first/structure_damage_v1/PROTOCOL.md (registered before any result).
Only rows of the 1,000 train customers are kept; development / test rows are dropped while loading (onset_information.load).

For every arm one structure of the normal rows is destroyed in the TRAINING folds (fraud rows and all positions stay as they are),
the registered detector is trained on the damaged folds and scored on the untouched held-out fold.

    python -I study1_state_first/scripts/structure_damage_screen.py --raw <card_transaction.v1.csv>
    python -I study1_state_first/scripts/structure_damage_screen.py --selftest <dir>     # made-up fixture, checks skipped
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
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import benchmarks.fraud_utility as fu  # noqa: E402
import onset_information as oi  # noqa: E402
import time_of_day_utility as tod  # noqa: E402

OUT = ROOT / "study1_state_first/structure_damage_v1/reports"
YEARS = {2013: [20261130, 20261131], 2010: [20261130]}      # 2013 primary (two repeats), 2010 replication (one repeat)
DETECTOR = "stable"; TOP = .01
CONTENT = [fu.MERCHANT, fu.AMOUNT, "category", "use_chip", "gap"]
ARMS = ["ORD", "ORD_LOCAL", "CUST", "MERCH", "AMT", "AMT_IN", "ATTR", "ATTR_N", "GAP"]
# reading rule (PROTOCOL.md section 4)
DROP_2013, DROP_2010, SEEN_DIFF, RELY = .05, .03, .15, .03
TARGET = dict(source="docs/ibm_gap_locate_v1/RESULTS.md (RA-trained vs real-trained, 2013 development)", gap=.141, lost_fraud_seen=.82, both_fraud_seen=.44,
              arm_only_alarm_seen=.13, intact_only_alarm_seen=.57, reliance_diff=dict(channel=.136, category=.124, amount=.110, position=.050, merchant=.004, gap=-.014))


def groups(cols):
    g = dict(channel=[c for c in cols if c.startswith("chan_")], category=[c for c in cols if c.startswith("cat_")] + ["same_category_5"],
             amount=["log_amount", "amount_vs_med20", "mean_log_amount_5", "log_amount_lag1", "log_amount_lag2", "log_amount_lag3"],
             merchant=["seen_merchant", "seen_merchants_5"], position=["log_position"], gap=["log_gap", "gap_vs_med20"])
    assert sorted(sum(g.values(), [])) == sorted(cols)
    return {k: [cols.index(c) for c in v] for k, v in g.items()}


def sources(idx, keys, rng):
    """Row idx[i] receives the content of row src[i]; src is a random permutation of idx inside every group of `keys`."""
    base = np.argsort(keys, kind="stable"); order = np.lexsort((rng.random(len(idx)), keys))
    src = np.empty(len(idx), dtype=np.int64); src[base] = idx[order]
    return src


def damage(fr, arm, fold, seen, rng):
    """Destroy one structure of the normal rows. Fraud rows, labels and positions are untouched; marginals of the permuted columns are kept.
    The first row of every customer is left as it is: its gap is empty by construction, and moving that empty gap to another row changed
    the detector on a made-up fixture where the gap carries nothing (found before registration, PROTOCOL.md section 6)."""
    y = fr[fu.LABEL].to_numpy(); ent = pd.factorize(fr.entity_id)[0].astype(np.int64); movable = (y == 0) & (fr.event_index.to_numpy() > 0)
    idx = np.flatnonzero(movable)
    e = ent[idx]; f = fold[idx].astype(np.int64)
    cell = (pd.factorize(fr.category)[0].astype(np.int64) * 16 + pd.factorize(fr.use_chip)[0])[idx]
    if arm == "ORD":            # order of a customer's normal rows
        keys, cols = e, CONTENT
    elif arm == "ORD_LOCAL":    # order inside blocks of five consecutive normal rows (coarse position kept)
        rank = (pd.Series(movable.astype(np.int64)).groupby(ent).cumsum().to_numpy() - 1)[idx]
        keys, cols = e * 1_000_000 + rank // 5, CONTENT
    elif arm == "CUST":         # which customer a normal row belongs to (rows exchanged across customers of the same fold)
        keys, cols = f, CONTENT
    elif arm == "MERCH":        # which customer goes to which merchant (merchant exchanged across customers, same category and channel)
        keys, cols = f * 1_000_000 + cell, [fu.MERCHANT]
    elif arm == "AMT":          # the customer's own amount level (amount exchanged across customers, same category and channel)
        keys, cols = f * 1_000_000 + cell, [fu.AMOUNT]
    elif arm == "AMT_IN":       # which of the customer's rows has which amount (the customer's own level kept)
        keys, cols = e, [fu.AMOUNT]
    elif arm == "ATTR":         # which merchant goes with which category, channel and amount (inside the customer)
        keys, cols = e, ["category", "use_chip", fu.AMOUNT]
    elif arm == "ATTR_N":       # the same, but only among rows of the same kind (first visit / revisit): content given novelty is kept
        keys, cols = e * 2 + seen[idx], ["category", "use_chip", fu.AMOUNT]
    elif arm == "GAP":          # which of the customer's rows has which gap
        keys, cols = e, ["gap"]
    else:
        raise ValueError(arm)
    src = sources(idx, keys, rng); out = fr.copy()
    for c in cols:
        v = fr[c].to_numpy(); w = v.copy(); w[idx] = v[src]; out[c] = w
    return out


def fit(X, y, tr, seed):
    return fu.HistGradientBoostingClassifier(random_state=seed, **fu.DETECTORS[DETECTOR]).fit(X[tr], y[tr])


def reliance(clf, X, y, grp, rng):
    """AUPRC lost on the untouched held-out fold when one feature group is shuffled across its rows."""
    base = average_precision_score(y, clf.predict_proba(X)[:, 1]); out = {}
    for k, ix in grp.items():
        Xp = X.copy(); Xp[:, ix] = X[rng.permutation(len(X))][:, ix]
        out[k] = float(base - average_precision_score(y, clf.predict_proba(Xp)[:, 1]))
    return out


def top(p):
    k = int(np.ceil(TOP * len(p))); a = np.zeros(len(p), dtype=bool); a[np.argsort(-p, kind="stable")[:k]] = True
    return a


def run_year(d, year, seeds, selftest):
    win, _ = oi.window(d, year)
    stats = dict(customers=int(win.user.nunique()), frauds=int(win.is_fraud.sum()), fraud_customers=int(win[win.is_fraud.eq(1)].user.nunique()))
    if year == 2013 and not selftest and stats != oi.EXPECT_2013:
        sys.exit(f"STOP: 2013 train statistics {stats} differ from the recorded {oi.EXPECT_2013}")
    fr = tod.frame(win).drop(columns=["timestamp"]); fu.configure(fr)     # vocabulary from the train customers of this year
    feat0 = fu.features(fr); assert feat0.entity_id.to_numpy().tolist() == fr.entity_id.to_numpy().tolist()
    cols = list(fu.ROW) + list(fu.HISTORY); grp = groups(cols)
    X0 = feat0[cols].to_numpy(dtype=float); y = feat0.y.to_numpy(); users = feat0.entity_id.to_numpy(); seen = feat0.seen_merchant.to_numpy().astype(np.int64)
    rows, sig, rel = [], [], []
    for seed in seeds:
        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X0, y, users)); fold = np.zeros(len(y), dtype=np.int64)
        for f, (_, te) in enumerate(splits):
            fold[te] = f
        rng = np.random.default_rng(seed + year); alarm0 = {}
        for arm in ["A0"] + ARMS:
            Xa = X0 if arm == "A0" else fu.features(damage(fr, arm, fold, seen, rng))[cols].to_numpy(dtype=float)
            for f, (tr, te) in enumerate(splits):
                clf = fit(Xa, y, tr, seed); p = clf.predict_proba(X0[te])[:, 1]; yt = y[te]; a = top(p)       # scored on the untouched fold
                rows.append(dict(year=year, seed=seed, arm=arm, fold=f, fraud_rows=int(yt.sum()), auprc=float(average_precision_score(yt, p))))
                rel.append(dict(year=year, seed=seed, arm=arm, fold=f, **reliance(clf, X0[te], yt, grp, np.random.default_rng(seed + f))))
                if arm == "A0":
                    alarm0[f] = a; continue
                a0 = alarm0[f]; s = seen[te]; fr_ = yt == 1; no = yt == 0
                for name, m in (("fraud_both", fr_ & a0 & a), ("fraud_lost", fr_ & a0 & ~a), ("fraud_gained", fr_ & ~a0 & a),
                                ("normal_arm_only", no & ~a0 & a), ("normal_intact_only", no & a0 & ~a)):
                    sig.append(dict(year=year, seed=seed, arm=arm, fold=f, rows_kind=name, rows=int(m.sum()), seen=int(s[m].sum())))
            print(year, seed, arm, round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm and r["seed"] == seed])), 4), flush=True)
    t = pd.DataFrame(rows); s = pd.DataFrame(sig); r = pd.DataFrame(rel)
    ap = t.groupby("arm").auprc.mean(); ap_seed = t.groupby(["seed", "arm"]).auprc.mean().unstack("arm"); rm = r.groupby("arm")[list(grp)].mean()
    ss = s.groupby(["arm", "rows_kind"])[["rows", "seen"]].sum()
    summ = dict(year=year, window=stats, rows=int(len(y)), seeds=seeds, intact_auprc=float(ap["A0"]), intact_reliance={k: float(v) for k, v in rm.loc["A0"].items()}, arms={})
    for arm in ARMS:
        cnt = {k: int(ss.loc[(arm, k), "rows"]) for k in ss.loc[arm].index}
        ratio = {k: (float(ss.loc[(arm, k), "seen"] / ss.loc[(arm, k), "rows"]) if ss.loc[(arm, k), "rows"] else None) for k in ss.loc[arm].index}
        rd = {k: float(rm.loc["A0", k] - rm.loc[arm, k]) for k in grp}
        drop = float(ap["A0"] - ap[arm]); thr = DROP_2013 if year == 2013 else DROP_2010
        ok_a = drop >= thr
        d_f = None if ratio["fraud_lost"] is None or ratio["fraud_both"] is None else ratio["fraud_lost"] - ratio["fraud_both"]
        d_n = None if ratio["normal_arm_only"] is None or ratio["normal_intact_only"] is None else ratio["normal_intact_only"] - ratio["normal_arm_only"]
        ok_b = bool(d_f is not None and d_n is not None and d_f >= SEEN_DIFF and d_n >= SEEN_DIFF) if year == 2013 else bool(d_f is not None and d_n is not None and d_f > 0 and d_n > 0)
        ok_c = bool(sum(rd[k] >= RELY for k in ("channel", "category", "amount")) >= 2 and rd["merchant"] < RELY)
        summ["arms"][arm] = dict(auprc=float(ap[arm]), drop=drop, drop_by_seed=[float(v) for v in (ap_seed["A0"] - ap_seed[arm]).tolist()], rows=cnt, seen_ratio=ratio,
                                 lost_minus_both_fraud_seen=d_f, intact_only_minus_arm_only_alarm_seen=d_n, reliance_intact_minus_arm=rd,
                                 a_drop=bool(ok_a), b_rows=ok_b, c_reliance=ok_c, resembles=bool(ok_a and ok_b and (ok_c or year != 2013)))
    return t, s, r, summ


def fixture(path, seed=11):
    """Made-up data. Every customer has eight own merchants; normal events go there (97%), fraud goes to a merchant new to the customer.
    Channel, category, amount and gap carry no signal. Expected: MERCH and CUST destroy detection, GAP changes nothing."""
    rng = np.random.default_rng(seed); rows = []
    for u in range(1400):
        own = rng.choice(500, 8, replace=False)
        for yr in range(2011, 2014):
            ev = sorted((int(rng.integers(0, 336)) * 1440 + int(rng.integers(0, 1440)), bool(rng.random() < .006)) for _ in range(int(rng.integers(60, 100))))
            for tmin, f in ev:
                day = tmin // 1440; m = int(rng.integers(500, 5000)) if (f or rng.random() > .97) else int(rng.choice(own))
                rows.append((u, u % 3, yr, day // 28 + 1, day % 28 + 1, f"{tmin % 1440 // 60:02d}:{tmin % 60:02d}", f"${rng.gamma(2, 30):.2f}",
                             "Online Transaction" if rng.random() < .2 else "Swipe Transaction", m, ["CA", "NY", "TX"][u % 3], int(5000 + rng.integers(0, 20)), "Yes" if f else "No"))
    pd.DataFrame(rows, columns=oi.COLS).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw"); ap.add_argument("--selftest"); a = ap.parse_args()
    t0 = time.time(); out = OUT; years = YEARS
    if a.selftest:
        d = Path(a.selftest); d.mkdir(parents=True, exist_ok=True); raw = d / "fixture.csv"; fixture(raw); out = d / "reports"; years = {2013: [20261130]}
    else:
        raw = Path(a.raw); h = oi.sha(raw)
        if h != oi.RAW_SHA:
            sys.exit(f"STOP: raw sha256 {h} differs from the recorded one")
    out.mkdir(parents=True, exist_ok=True)
    d, info = oi.load(raw); print("loaded", info, round(time.time() - t0), "s", flush=True)
    summary = dict(protocol="study1_state_first/structure_damage_v1/PROTOCOL.md", selftest=bool(a.selftest), load=info, detector=DETECTOR, top=TOP, target_signature=TARGET,
                   rule=dict(drop_2013=DROP_2013, drop_2010=DROP_2010, seen_diff=SEEN_DIFF, reliance=RELY), years={}, rows_of_development_or_test_customers_used=0)
    ts, ss, rs = [], [], []
    for year, seeds in years.items():
        t, s, r, summ = run_year(d, year, seeds, bool(a.selftest)); ts.append(t); ss.append(s); rs.append(r); summary["years"][str(year)] = summ
        print(year, json.dumps({k: dict(drop=round(v["drop"], 4), resembles=v["resembles"]) for k, v in summ["arms"].items()}), flush=True)
        (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    y13 = summary["years"]["2013"]["arms"]; y10 = summary["years"].get("2010", {}).get("arms", {})
    summary["judgement"] = dict(resembles_2013=[k for k, v in y13.items() if v["resembles"]],
                                resembles_2013_and_2010=[k for k, v in y13.items() if v["resembles"] and y10.get(k, {}).get("resembles")])
    summary["seconds"] = round(time.time() - t0)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    pd.concat(ts).to_csv(out / "ARMS.csv", index=False); pd.concat(ss).to_csv(out / "ROWS.csv", index=False); pd.concat(rs).to_csv(out / "RELIANCE.csv", index=False)
    print(json.dumps(summary["judgement"]), summary["seconds"], "s")


if __name__ == "__main__":
    main()
