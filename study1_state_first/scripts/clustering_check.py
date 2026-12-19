"""clustering_check_v1: do the synthetic tables already lack the longer-range arrangement (temporal clustering) of the normal rows?

Diagnostic measurement only (no generator change, training of a generator or new generation). CPU.
Protocol: study1_state_first/clustering_check_v1/PROTOCOL.md (registered before any result).
Real side: the prepared 2013 train table (1,000 train customers) only. test.parquet, validation.parquet and the confirmation years are not opened.
Synthetic side: existing generated tables restored from the local backup (adopted stack RA, REaLTabFormer + table, native TabularARGN).

M2 (main): train the registered detector on a table as it is and on the same table with the order of its normal rows shuffled inside each
customer (the ORD operation of structure_damage_v1), score real train customers. A table that already lacks the arrangement loses nothing.
M1: five statistics of clustering, each as (statistic in the given order) - (statistic after the shuffle).

    python -I study1_state_first/scripts/clustering_check.py --root artifacts/local_from_backup
    python -I study1_state_first/scripts/clustering_check.py --selftest <dir>     # made-up tables, checks skipped
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

import benchmarks.fraud_utility as fu  # noqa: E402
import structure_damage_screen as sd  # noqa: E402

OUT = ROOT / "study1_state_first/clustering_check_v1/reports"
REAL = "ibm_tabformer_v1/prepared/train.parquet"
ARMS = {"RA": ("ibm_normal_impl_v1/runs/RA_2026110[89]/generated_validation_*.parquet", 1),               # all 24
        "rtf_table": ("ibm_realtabformer_v1/runs/rtf_table_2026110[89]/generated_validation_*.parquet", 2),   # every second: 14 of 28
        "argn_native": ("ibm_tabformer_v1/runs/native_2026110[89]/generated_validation_*.parquet", 1)}        # all 4
SUBSETS, SUBSET_CUSTOMERS, SEED = 12, 240, 20261130
EXPECT = dict(rows=1123517, customers=1000, frauds=1303)
STATS = ["category_run", "new_merchant_burst", "amount_coherence", "channel_run", "merchant_recency"]
PRE, SUPPORT, REJECT, LOST = .05, .5, .8, .5       # reading rule (PROTOCOL.md section 4)


def load(path):
    d = pd.read_parquet(path); d[fu.LABEL] = pd.to_numeric(d[fu.LABEL], errors="coerce").fillna(0).astype(int).clip(0, 1)
    d["gap"] = pd.to_numeric(d.gap, errors="coerce").astype(float)
    return d.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)


def shuffled(fr, rng):
    z = np.zeros(len(fr), dtype=np.int64)
    return sd.damage(fr, "ORD", z, z, rng)


def stats(feat):
    """Clustering statistics over the normal rows (labels only select the rows)."""
    n = feat.y.to_numpy() == 0; pos = feat.event_index.to_numpy(); g = feat.groupby("entity_id", sort=False)
    near = np.zeros(len(feat), dtype=bool); m = feat[fu.MERCHANT]
    for k in range(1, 6):
        near |= g[fu.MERCHANT].shift(k).eq(m).fillna(False).to_numpy(dtype=bool)     # a missing merchant value never counts as the same merchant
    same_chip = g.use_chip.shift(1).eq(feat.use_chip).fillna(False).to_numpy(dtype=bool); seen = feat.seen_merchant.to_numpy() == 1
    a = n & (pos >= 5); b = n & ~seen & (pos >= 20); c = n & seen & (pos >= 5)
    return dict(category_run=float(feat.same_category_5.to_numpy()[a].mean()),                        # earlier rows (of 5) with the same category
                new_merchant_burst=float((5 - feat.seen_merchants_5.to_numpy()[b]).mean()) if b.any() else float("nan"),  # first visits among the previous 5, at a first visit
                amount_coherence=float(-np.abs(feat.amount_vs_med20.to_numpy()[a]).mean()),            # minus the distance from the local median
                channel_run=float(same_chip[n & (pos >= 1)].mean()),                                  # same channel as the previous row
                merchant_recency=float(near[c].mean()) if c.any() else float("nan"))                  # a revisit whose merchant is among the previous 5


def one(fr, cols, Xt, yt, seed):
    """Statistics and utility of one table, as it is and with the order of its normal rows shuffled inside each customer."""
    rng = np.random.default_rng(seed); f0 = fu.features(fr); f1 = fu.features(shuffled(fr, rng)); s0, s1 = stats(f0), stats(f1)
    out = {f"{k}_given": s0[k] for k in STATS}; out.update({f"{k}_shuffled": s1[k] for k in STATS}); out.update({f"{k}_index": s0[k] - s1[k] for k in STATS})
    ap = []
    for f in (f0, f1):
        X = f[cols].to_numpy(dtype=float); y = f.y.to_numpy()
        if y.sum() < 5:
            ap.append(float("nan")); continue
        clf = fu.HistGradientBoostingClassifier(random_state=seed, **fu.DETECTORS[sd.DETECTOR]).fit(X, y)
        ap.append(float(average_precision_score(yt, clf.predict_proba(Xt)[:, 1])))
    out.update(rows=int(len(fr)), customers=int(fr.entity_id.nunique()), frauds=int(fr[fu.LABEL].sum()), auprc_given=ap[0], auprc_shuffled=ap[1], drop=ap[0] - ap[1])
    return out


def fixture(root, seed=5):
    """Made-up tables. Customers live in phases (about 40 rows): a home category and an amount level per phase. Fraud ignores the phase.
    'real' and arm RA are made with phases; arm rtf_table is made without (each row drawn from the customer's overall mix)."""
    rng = np.random.default_rng(seed)

    def table(customers, phases, first_id):
        rows = []
        for u in range(customers):
            n = int(rng.integers(160, 240)); home = rng.integers(0, 10, size=n // 40 + 2); level = rng.normal(3.5, .8, size=n // 40 + 2)
            for i in range(n):
                p = i // 40 if phases else int(rng.integers(0, len(home))); fraud = rng.random() < .012
                cat = int(rng.integers(0, 10)) if (fraud or rng.random() > .85) else int(home[p])
                amt = float(np.exp(rng.normal(3.5, 1.2))) if fraud else float(np.exp(rng.normal(level[p], .25)))
                rows.append((first_id + u, i, float(rng.exponential(30000)), f"m{cat}_{int(rng.integers(0, 6))}", amt, str(5000 + cat), "Swipe Transaction" if rng.random() < .8 else "Online Transaction", str(int(fraud))))
        return pd.DataFrame(rows, columns=["entity_id", "event_index", "gap", fu.MERCHANT, fu.AMOUNT, "category", "use_chip", fu.LABEL])

    root = Path(root); spec = {REAL: (600, True)}
    for i in range(4):
        spec[f"ibm_normal_impl_v1/runs/RA_20261108/generated_validation_{i}.parquet"] = (150, True)
        spec[f"ibm_realtabformer_v1/runs/rtf_table_20261108/generated_validation_{i}.parquet"] = (150, False)
    for k, (rel, (c, ph)) in enumerate(spec.items()):
        p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); table(c, ph, 10000 * k).to_parquet(p, index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root"); ap.add_argument("--selftest"); a = ap.parse_args()
    t0 = time.time(); out = OUT; subsets, subset_customers = SUBSETS, SUBSET_CUSTOMERS
    if a.selftest:
        root = Path(a.selftest); fixture(root); out = root / "reports"; subsets, subset_customers = 4, 150
    else:
        root = Path(a.root)
    out.mkdir(parents=True, exist_ok=True)
    real = load(root / REAL); info = dict(rows=int(len(real)), customers=int(real.entity_id.nunique()), frauds=int(real[fu.LABEL].sum()))
    if not a.selftest and info != EXPECT:
        sys.exit(f"STOP: real train table {info} differs from the recorded {EXPECT}")
    fu.configure(real); cols = list(fu.ROW) + list(fu.HISTORY); freal = fu.features(real)
    Xr = freal[cols].to_numpy(dtype=float); yr = freal.y.to_numpy(); ur = freal.entity_id.to_numpy(); print("real", info, round(time.time() - t0), "s", flush=True)
    rows = []; rng = np.random.default_rng(SEED); ids = np.sort(real.entity_id.unique())
    for k in range(subsets):     # real reference at the size of a synthetic table: train on a subset of customers, score the other real customers
        pick = rng.choice(ids, subset_customers, replace=False); m = np.isin(ur, pick)
        r = one(real[np.isin(real.entity_id.to_numpy(), pick)].reset_index(drop=True), cols, Xr[~m], yr[~m], SEED + k)
        rows.append(dict(arm="real_subset", table=f"subset_{k}", **r)); print("real_subset", k, round(r["auprc_given"], 4), round(r["drop"], 4), flush=True)
    for arm, (pattern, step) in ARMS.items():
        files = sorted(glob.glob(str(root / pattern)))[::step]
        if not files and not a.selftest:
            sys.exit(f"STOP: no table for arm {arm}")
        for k, p in enumerate(files):
            r = one(load(p), cols, Xr, yr, SEED + 100 + k)
            rows.append(dict(arm=arm, table="/".join(Path(p).parts[-2:]), **r)); print(arm, k, round(r["auprc_given"], 4), round(r["drop"], 4), flush=True)
        pd.DataFrame(rows).to_csv(out / "TABLES.csv", index=False)      # kept after every arm so that a later failure loses nothing
    t = pd.DataFrame(rows); t.to_csv(out / "TABLES.csv", index=False)
    g = t.groupby("arm"); mean = g.mean(numeric_only=True); sem = g.sem(numeric_only=True); cnt = g.size()
    ref = mean.loc["real_subset"]; summ = dict(protocol="study1_state_first/clustering_check_v1/PROTOCOL.md", selftest=bool(a.selftest), real=info,
                                              rule=dict(precondition=PRE, support=SUPPORT, reject=REJECT, lost=LOST), arms={}, test_or_development_rows_read=0)
    # the real tables "have" a kind of clustering when the index is clearly above zero and at least 2% of the statistic itself
    has = {s: bool(ref[f"{s}_index"] > 2 * sem.loc["real_subset", f"{s}_index"] and ref[f"{s}_index"] >= .02 * abs(ref[f"{s}_given"])) for s in STATS}
    for arm in mean.index:
        d = dict(tables=int(cnt[arm]), auprc_given=float(mean.loc[arm, "auprc_given"]), auprc_shuffled=float(mean.loc[arm, "auprc_shuffled"]), drop=float(mean.loc[arm, "drop"]),
                 drop_sem=float(sem.loc[arm, "drop"]), stats={})
        for s in STATS:
            lo = float(t[t.arm.eq("real_subset")][f"{s}_index"].min())
            d["stats"][s] = dict(given=float(mean.loc[arm, f"{s}_given"]), shuffled=float(mean.loc[arm, f"{s}_shuffled"]), index=float(mean.loc[arm, f"{s}_index"]),
                                 ratio_to_real=float(mean.loc[arm, f"{s}_index"] / ref[f"{s}_index"]) if ref[f"{s}_index"] else None,
                                 real_has_it=bool(has[s]),
                                 lost=bool(arm != "real_subset" and has[s] and mean.loc[arm, f"{s}_index"] < LOST * ref[f"{s}_index"] and mean.loc[arm, f"{s}_index"] < lo))
        if arm != "real_subset":
            diff = float(ref["drop"] - mean.loc[arm, "drop"]); se = float(np.hypot(sem.loc["real_subset", "drop"], sem.loc[arm, "drop"]))
            d["real_drop_minus_arm_drop"] = diff; d["se"] = se
            d["verdict"] = ("no reading: the real reference loses less than the precondition" if ref["drop"] < PRE else
                            "behaves as if the arrangement is already lost" if (mean.loc[arm, "drop"] <= SUPPORT * ref["drop"] and diff > 2 * se) else
                            "has the arrangement" if mean.loc[arm, "drop"] >= REJECT * ref["drop"] else "in between")
        summ["arms"][arm] = d
    summ["seconds"] = round(time.time() - t0)
    (out / "SUMMARY.json").write_text(json.dumps(summ, indent=1) + "\n")
    for arm, d in summ["arms"].items():
        print(arm, json.dumps(dict(given=round(d["auprc_given"], 4), drop=round(d["drop"], 4), verdict=d.get("verdict"), lost=[s for s in STATS if d["stats"][s]["lost"]],
                                   index={s: round(d["stats"][s]["index"], 4) for s in STATS})), flush=True)
    print(summ["seconds"], "s")


if __name__ == "__main__":
    main()
