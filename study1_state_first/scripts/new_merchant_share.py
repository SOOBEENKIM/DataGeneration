"""new_merchant_share_v1: how much of the detection loss from shuffling the order of a customer's normal rows is carried by the
arrangement of first-visit merchants alone?

Diagnostic measurement only (no generator change, training of a generator, generation or evaluation of synthetic data). CPU.
Protocol: study1_state_first/new_merchant_share_v1/PROTOCOL.md (registered before any result).
Only rows of the 1,000 train customers are kept; development / test rows are dropped while loading (onset_information.load).

The registered detector sees the merchant only through two features (seen_merchant, seen_merchants_5). So "destroy only the arrangement of
first-visit merchants" is done exactly at the feature level: every training example keeps its own content and its own history, and only
the chosen feature group is taken from the place the same row got after the ORD shuffle of structure_damage_v1.
The position feature goes with the first-visit group: where a row sits is what gives "first visit" its meaning (early in the table almost
every merchant is new), and on made-up tables a position taken from one place and first-visit flags from another produced losses and
gains that no structure of the data explains (PROTOCOL.md section 6).

    ALL          every feature from the shuffled table                (= ORD of structure_damage_v1, same shuffle, same numbers)
    ONLY_<g>     group g from the shuffled table, the rest intact     (what losing only g costs)
    KEEP_<g>     group g intact, the rest from the shuffled table     (what keeping only g saves)
    ALL_B<n>, NEW_B<n>   the same with the shuffle confined to blocks of n consecutive normal rows (range of the arrangement)
    ONLY_POS     only the position from the shuffled table (guard: is the loss of ONLY_NEW a matter of position alone?)

    python -I study1_state_first/scripts/new_merchant_share.py --raw <card_transaction.v1.csv>
    python -I study1_state_first/scripts/new_merchant_share.py --selftest <dir>     # made-up tables, checks skipped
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
import clustering_check as cc  # noqa: E402
import onset_information as oi  # noqa: E402
import structure_damage_screen as sd  # noqa: E402
import time_of_day_utility as tod  # noqa: E402

OUT = ROOT / "study1_state_first/new_merchant_share_v1/reports"
YEARS = {2013: [20261130, 20261131], 2010: [20261130]}      # 2013 primary (two repeats), 2010 replication (one repeat)
BLOCKS = [20, 100, 300]
GROUPS = dict(NEW=["seen_merchant", "seen_merchants_5", "log_position"], CAT=["same_category_5"],
              AMT=["amount_vs_med20", "mean_log_amount_5", "log_amount_lag1", "log_amount_lag2", "log_amount_lag3"], GAP=["gap_vs_med20"])
# reading rule (PROTOCOL.md section 4)
PRE = {2013: .05, 2010: .03}; MAIN, MAIN_REP, NOT, GUARD = .5, .3, .2, .5


def shuffle(fr, rng, block=None):
    """ORD of structure_damage_v1 (block=None), or the same inside blocks of `block` consecutive normal rows of a customer.
    Returns the shuffled table and, for every row, the row whose content it received."""
    y = fr[fu.LABEL].to_numpy(); ent = pd.factorize(fr.entity_id)[0].astype(np.int64); movable = (y == 0) & (fr.event_index.to_numpy() > 0)
    idx = np.flatnonzero(movable); e = ent[idx]
    if block is None:
        keys = e
    else:
        rank = (pd.Series(movable.astype(np.int64)).groupby(ent).cumsum().to_numpy() - 1)[idx]; keys = e * 1_000_000 + rank // block
    src = sd.sources(idx, keys, rng); out = fr.copy()
    for c in sd.CONTENT:
        v = fr[c].to_numpy(); w = v.copy(); w[idx] = v[src]; out[c] = w
    full = np.arange(len(fr)); full[idx] = src
    return out, full


def measure(fr, year, seeds):
    """fr: one year of train customers in the layout of the prepared tables, sorted by customer and position."""
    fu.configure(fr); feat0 = fu.features(fr); assert feat0.entity_id.to_numpy().tolist() == fr.entity_id.to_numpy().tolist()
    cols = list(fu.ROW) + list(fu.HISTORY); gi = {k: [cols.index(c) for c in v] for k, v in GROUPS.items()}
    moved = sorted(sum(gi.values(), [])); fixed = [i for i in range(len(cols)) if i not in moved]      # fixed: the row's own content
    X0 = feat0[cols].to_numpy(dtype=float); y = feat0.y.to_numpy(); users = feat0.entity_id.to_numpy()
    rows, clus = [], [dict(year=year, seed=0, table="intact", **cc.stats(feat0))]
    for seed in seeds:
        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X0, y, users))
        rng = np.random.default_rng(seed + year)        # first draw = the ORD shuffle of structure_damage_v1 for this year and seed
        arms = {"A0": X0}
        for block in [None] + BLOCKS:
            sh, full = shuffle(fr, rng, block); fs = fu.features(sh); Xs = fs[cols].to_numpy(dtype=float); Xi = X0[full]      # Xi: the same rows' intact features
            assert np.array_equal(y[full], y) and np.array_equal(users[full], users) and np.array_equal(Xs[:, fixed], Xi[:, fixed])
            tag = "" if block is None else f"_B{block}"; clus.append(dict(year=year, seed=seed, table="shuffled" + tag, **cc.stats(fs)))
            arms["ALL" + tag] = Xs
            for g in (GROUPS if block is None else ["NEW"]):
                Xm = Xi.copy(); Xm[:, gi[g]] = Xs[:, gi[g]]; arms[(f"ONLY_{g}" if block is None else "NEW") + tag] = Xm
                if block is None:
                    Xk = Xs.copy(); Xk[:, gi[g]] = Xi[:, gi[g]]; arms[f"KEEP_{g}"] = Xk
            if block is None:
                Xp = Xi.copy(); Xp[:, cols.index("log_position")] = Xs[:, cols.index("log_position")]; arms["ONLY_POS"] = Xp
        for arm, Xa in arms.items():
            for f, (tr, te) in enumerate(splits):
                p = sd.fit(Xa, y, tr, seed).predict_proba(X0[te])[:, 1]                                  # scored on the untouched fold
                rows.append(dict(year=year, seed=seed, arm=arm, fold=f, fraud_rows=int(y[te].sum()), auprc=float(average_precision_score(y[te], p))))
            print(year, seed, arm, round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm and r["seed"] == seed])), 4), flush=True)
    t = pd.DataFrame(rows); c = pd.DataFrame(clus)
    w = t.pivot_table(index=["seed", "fold"], columns="arm", values="auprc"); drop = w.rsub(w["A0"], axis=0).drop(columns="A0")
    D = float(drop["ALL"].mean()); cm = c.groupby("table")[cc.STATS].mean()
    summ = dict(year=year, rows=int(len(y)), customers=int(pd.Series(users).nunique()), frauds=int(y.sum()), seeds=seeds, intact_auprc=float(w["A0"].mean()),
                arms={a: dict(auprc=float(w[a].mean()), drop=float(drop[a].mean()), drop_by_seed=[float(v) for v in drop[a].groupby("seed").mean().tolist()],
                              drop_sem_over_folds=float(drop[a].sem())) for a in drop.columns},
                clustering={k: {s: float(cm.loc[k, s]) for s in cc.STATS} for k in cm.index}, shares={})
    for g in GROUPS:
        summ["shares"][g] = dict(lost_when_only_this_is_shuffled=float(drop[f"ONLY_{g}"].mean() / D) if D > 0 else None,
                                 saved_when_only_this_is_kept=float(1 - drop[f"KEEP_{g}"].mean() / D) if D > 0 else None)
    for b in BLOCKS:
        summ["shares"][f"range_B{b}"] = dict(all=float(drop[f"ALL_B{b}"].mean() / D) if D > 0 else None, new=float(drop[f"NEW_B{b}"].mean() / D) if D > 0 else None)
    s = summ["shares"]["NEW"]; lost, saved = s["lost_when_only_this_is_shuffled"], s["saved_when_only_this_is_kept"]
    pos = float(drop["ONLY_POS"].mean() / D) if D > 0 else None; summ["shares"]["position_alone"] = dict(lost_when_only_this_is_shuffled=pos)
    # guard: when the position alone gives half or more of the lost share, that share is not read and the saved share decides
    guard = bool(D > 0 and lost >= NOT and pos >= GUARD * lost); summ["lost_share_not_read_position_alone_explains_it"] = guard
    lo, hi = (None, None) if D <= 0 else (saved, saved) if guard else sorted((lost, saved))
    summ["verdict"] = ("no reading: shuffling everything loses less than the precondition" if D < PRE.get(year, PRE[2013]) else
                       "main carrier" if lo >= MAIN else "not a carrier" if hi < NOT else "partial carrier")
    summ["replicates_main"] = bool(D >= PRE.get(year, PRE[2013]) and lo >= MAIN_REP)
    return t, c, summ


def fixture(kind, seed=7):
    """Made-up tables in the layout of the prepared tables.
    'burst': customers use eight own merchants; now and then a trip of 8-15 consecutive normal rows at merchants never seen before.
             Fraud is a single row at a new merchant in the middle of home rows. Category, amount, channel and gap carry nothing.
             Expected: the whole loss is carried by NEW (lost-when-only-shuffled and saved-when-only-kept both near 1).
    'phase': phases of a home category and an amount level (25-60 rows, boundaries differ by customer); the merchant is drawn from
             sixty merchants whatever the phase, and there are no trips. Expected: NEW carries nothing.
    'phase_fixed': the same with a new phase exactly every 40 rows for every customer, so that the position itself tells where the
             amount level jumps. Expected: the guard fires (position alone explains the lost share) and NEW is still not a carrier."""
    rng = np.random.default_rng(seed); rows = []
    if kind.startswith("phase"):
        for u in range(600):
            n = int(rng.integers(160, 240)); home = rng.integers(0, 10, size=n // 25 + 2); level = rng.normal(3.5, .8, size=n // 25 + 2)
            edge = np.cumsum(rng.integers(25, 61, size=n // 25 + 2))
            for i in range(n):
                p = i // 40 if kind == "phase_fixed" else int(np.searchsorted(edge, i, side="right")); fraud = rng.random() < .012; cat = int(rng.integers(0, 10)) if (fraud or rng.random() > .85) else int(home[p])
                amt = float(np.exp(rng.normal(3.5, 1.2))) if fraud else float(np.exp(rng.normal(level[p], .25)))
                rows.append((u, i, float(rng.exponential(30000)) if i else np.nan, f"m{int(rng.integers(0, 60))}", amt, str(5000 + cat),
                             "Swipe Transaction" if rng.random() < .8 else "Online Transaction", int(fraud)))
    else:
        fresh = 0
        for u in range(600):
            n = int(rng.integers(260, 340)); own = [f"own{u}_{k}" for k in range(8)]; trip = 0; i = 0
            while i < n:
                fraud = False
                if trip == 0 and i > 30 and rng.random() < .012:
                    trip = int(rng.integers(8, 16))
                if trip > 0:
                    trip -= 1; fresh += 1; m = f"new{fresh}"
                elif i > 30 and rng.random() < .012:
                    fraud = True; fresh += 1; m = f"new{fresh}"
                else:
                    m = own[int(rng.integers(0, 8))]
                rows.append((u, i, float(rng.exponential(30000)) if i else np.nan, m, float(np.exp(rng.normal(3.5, 1.0))), str(5000 + int(rng.integers(0, 10))),
                             "Swipe Transaction" if rng.random() < .8 else "Online Transaction", int(fraud)))
                i += 1
    return pd.DataFrame(rows, columns=["entity_id", "event_index", "gap", fu.MERCHANT, fu.AMOUNT, "category", "use_chip", fu.LABEL])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw"); ap.add_argument("--selftest"); a = ap.parse_args()
    t0 = time.time(); out = Path(a.selftest) / "reports" if a.selftest else OUT; out.mkdir(parents=True, exist_ok=True)
    summary = dict(protocol="study1_state_first/new_merchant_share_v1/PROTOCOL.md", selftest=bool(a.selftest), detector=sd.DETECTOR, groups=GROUPS, blocks=BLOCKS,
                   rule=dict(precondition=PRE, main=MAIN, main_replication=MAIN_REP, not_a_carrier=NOT), years={}, rows_of_development_or_test_customers_used=0)
    ts, cs = [], []
    if a.selftest:
        jobs = [(k, fixture(k), [20261130]) for k in ("burst", "phase", "phase_fixed")]
    else:
        raw = Path(a.raw); h = oi.sha(raw)
        if h != oi.RAW_SHA:
            sys.exit(f"STOP: raw sha256 {h} differs from the recorded one")
        d, info = oi.load(raw); summary["load"] = info; print("loaded", info, round(time.time() - t0), "s", flush=True); jobs = []
        for year, seeds in YEARS.items():
            win, _ = oi.window(d, year)
            stats = dict(customers=int(win.user.nunique()), frauds=int(win.is_fraud.sum()), fraud_customers=int(win[win.is_fraud.eq(1)].user.nunique()))
            if year == 2013 and stats != oi.EXPECT_2013:
                sys.exit(f"STOP: 2013 train statistics {stats} differ from the recorded {oi.EXPECT_2013}")
            jobs.append((year, tod.frame(win).drop(columns=["timestamp"]), seeds))
    for key, fr, seeds in jobs:
        t, c, summ = measure(fr, key if isinstance(key, int) else 2013, seeds); t["table"] = key; c["set"] = key; ts.append(t); cs.append(c)
        summary["years"][str(key)] = summ; summary["seconds"] = round(time.time() - t0)
        print(key, json.dumps(dict(all=round(summ["arms"]["ALL"]["drop"], 4), verdict=summ["verdict"],
                                   shares={k: {a: (None if b is None else round(b, 3)) for a, b in v.items()} for k, v in summ["shares"].items()})), flush=True)
        (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")       # kept after every year so that a later failure loses nothing
        pd.concat(ts).to_csv(out / "ARMS.csv", index=False); pd.concat(cs).to_csv(out / "CLUSTERING.csv", index=False)
    if not a.selftest:
        y13, y10 = summary["years"]["2013"], summary["years"]["2010"]
        summary["judgement"] = dict(verdict_2013=y13["verdict"], replicated_in_2010=bool(y13["verdict"] == "main carrier" and y10["replicates_main"]),
                                    verdict_2010_by_the_2013_rule=y10["verdict"])
        (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n"); print(json.dumps(summary["judgement"]))
    print(summary["seconds"], "s")


if __name__ == "__main__":
    main()
