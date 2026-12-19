"""novelty_gate_v1: if the decision "is this a first-visit merchant?" looks at the customer's recent first visits instead of being
drawn row by row, does the utility of the existing synthetic tables rise?

Screening of a candidate component in its table form. CPU. No generator is trained and no backbone output is regenerated: the
merchant column of an existing table is rebuilt from a sequence of new/known decisions. The registered detector sees the merchant
only through `seen_merchant` and `seen_merchants_5`, so for that detector the rebuilt column is exactly what a changed gate gives.
Protocol: study1_state_first/novelty_gate_v1/PROTOCOL.md (registered before any result).
Real side: the prepared 2013 train table (1,000 train customers) only. test.parquet, validation.parquet and the confirmation years are not opened.

Decision forms for the normal rows (fraud rows and the first row keep the decision they have in the table):
  pos   P(new | position)                                         - what the adopted stack does now (control)
  hist  P(new | position, first visits among the previous 5 rows)  - short memory
  long  P(new | position, the same, first visits among the previous 50 rows) - short and long memory (primary)
  real  the decisions of a real train customer copied row by row    - ceiling

    python -I study1_state_first/scripts/novelty_gate_screen.py --root artifacts/local_from_backup
    python -I study1_state_first/scripts/novelty_gate_screen.py --selftest <dir> --kind burst|flat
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
import clustering_check as cc  # noqa: E402
import structure_damage_screen as sd  # noqa: E402

OUT = ROOT / "study1_state_first/novelty_gate_v1/reports"
ARMS = {k: cc.ARMS[k] for k in ("RA", "rtf_table")}
EDGES = np.array([1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 170, 300, 500, 900, 1600])     # position bins
LONG, LEDGES, SMOOTH = 50, np.array([1, 2, 4, 8, 16]), 20.
FORMS = ["pos", "hist", "long"]
PRE, WORKS, WORKS_REP, DROP = .05, .03, .015, .02      # reading rule (PROTOCOL.md section 4)
EXPECT_GIVEN = dict(real_subset=.5198, RA=.3789, rtf_table=.3204)   # clustering_check_v1, same subsets, tables and seeds


def layout(fr):
    ent = pd.factorize(fr.entity_id)[0]; t = fr.event_index.to_numpy().astype(np.int64)
    if not np.array_equal(t, fr.groupby("entity_id", sort=False).cumcount().to_numpy()):
        sys.exit("STOP: event_index is not 0..n-1 inside a customer")
    return ent, t, np.bincount(ent)


def newflags(fr):
    return (~fr.duplicated(["entity_id", fu.MERCHANT])).to_numpy().astype(np.int8)


def matrix(values, ent, t, L):
    A = np.zeros((len(L), int(L.max())), dtype=np.int8); A[ent, t] = values
    return A


def fit(fr):
    """Tables P(new | position bin, first visits in the previous 5 rows, binned first visits in the previous LONG rows) from the
    normal rows after the first of a table; each level is smoothed towards the level above it."""
    new = newflags(fr); ent, t, L = layout(fr); y = fr[fu.LABEL].to_numpy(); mov = (y == 0) & (t > 0)
    cs = np.concatenate([np.zeros((len(L), 1), dtype=np.int32), matrix(new, ent, t, L).cumsum(1, dtype=np.int32)], axis=1)
    c5 = cs[ent, t] - cs[ent, np.maximum(t - 5, 0)]; cl = np.searchsorted(LEDGES, cs[ent, t] - cs[ent, np.maximum(t - LONG, 0)], side="right")
    b = np.searchsorted(EDGES, t, side="right"); shape = (len(EDGES) + 1, 6, len(LEDGES) + 1)
    k = np.zeros(shape); n = np.zeros(shape); np.add.at(k, (b[mov], c5[mov], cl[mov]), new[mov]); np.add.at(n, (b[mov], c5[mov], cl[mov]), 1)
    p0 = k.sum() / max(n.sum(), 1); pos = (k.sum((1, 2)) + SMOOTH * p0) / (n.sum((1, 2)) + SMOOTH)
    hist = (k.sum(2) + SMOOTH * pos[:, None]) / (n.sum(2) + SMOOTH); long = (k + SMOOTH * hist[:, :, None]) / (n + SMOOTH)
    return dict(pos=np.broadcast_to(pos[:, None, None], shape), hist=np.broadcast_to(hist[:, :, None], shape), long=long)


def rewrite(fr, rng, table=None, donor=None):
    """The table with its merchant column rebuilt from new/known decisions. Fraud rows and the first row keep their own decision.
    table: probabilities from fit(); donor: (decision matrix, lengths) of real customers; neither: every row keeps its decision.
    A known row takes the merchant of a uniformly chosen earlier row of the same customer; a new row takes a name never used."""
    new0 = newflags(fr); ent, t, L = layout(fr); y = fr[fu.LABEL].to_numpy(); N, T = len(L), int(L.max())
    F = np.zeros((N, T), dtype=bool); F[ent, t] = (y == 1) | (t == 0); O = matrix(new0, ent, t, L); A = O.copy()
    if donor is not None:
        R, LR = donor; D = np.zeros((N, T), dtype=np.int8); cols = np.arange(T)
        for c in range(N):
            ok = np.flatnonzero(LR >= L[c]); r = int(rng.choice(ok)) if len(ok) else int(np.argmax(LR)); D[c] = R[r, cols % LR[r]]
        A = np.where(F, O, D).astype(np.int8)
    elif table is not None:
        cs = np.zeros((N, T + 1), dtype=np.int32); cs[:, 1] = O[:, 0]
        for tt in range(1, T):
            c5 = cs[:, tt] - cs[:, max(tt - 5, 0)]; cl = np.searchsorted(LEDGES, cs[:, tt] - cs[:, max(tt - LONG, 0)], side="right")
            p = table[int(np.searchsorted(EDGES, tt, side="right")), c5, cl]
            A[:, tt] = np.where(F[:, tt], O[:, tt], rng.random(N) < p); cs[:, tt + 1] = cs[:, tt] + A[:, tt]
    ID = np.zeros((N, T), dtype=np.int64); base = np.arange(N, dtype=np.int64) * 1_000_000; ID[:, 0] = base; rows = np.arange(N)
    for tt in range(1, T):
        ID[:, tt] = np.where(A[:, tt] == 1, base + tt, ID[rows, (rng.random(N) * tt).astype(np.int64)])
    out = fr.copy(); out[fu.MERCHANT] = np.char.add("g", ID[ent, t].astype(str)); a = A[ent, t]
    if not np.array_equal(newflags(out), a):
        sys.exit("STOP: the rebuilt merchant column does not give the requested decisions")
    return out, a


def one(fr, cols, Xt, yt, seed, tables, donor=None):
    """Utility and statistics of one table under each decision form (same detector seed for every form)."""
    rng = np.random.default_rng(seed + 7); arms = {"given": fr}; same, _ = rewrite(fr, rng)
    f0 = fu.features(fr); fs = fu.features(same)
    if not (np.array_equal(f0.seen_merchant.to_numpy(), fs.seen_merchant.to_numpy()) and np.array_equal(f0.seen_merchants_5.to_numpy(), fs.seen_merchants_5.to_numpy())
            and np.array_equal(f0[cols].to_numpy(dtype=float), fs[cols].to_numpy(dtype=float))):
        sys.exit("STOP: rebuilding the merchant column from its own decisions changed the detector's features")
    for form in FORMS:
        arms[form], _ = rewrite(fr, rng, table=tables[form])
    if donor is not None:
        arms["real"], _ = rewrite(fr, rng, donor=donor)
    out = dict(rows=int(len(fr)), customers=int(fr.entity_id.nunique()), frauds=int(fr[fu.LABEL].sum()))
    for name, tab in arms.items():
        f = f0 if name == "given" else fu.features(tab); X = f[cols].to_numpy(dtype=float); y = f.y.to_numpy(); n = y == 0
        out[f"burst_{name}"] = cc.stats(f)["new_merchant_burst"]; out[f"new_rate_{name}"] = float(1 - f.seen_merchant.to_numpy()[n].mean())
        out[f"merchants_per_customer_{name}"] = float(tab.groupby("entity_id")[fu.MERCHANT].nunique().mean())
        if y.sum() < 5:
            out[f"auprc_{name}"] = float("nan"); continue
        clf = fu.HistGradientBoostingClassifier(random_state=seed, **fu.DETECTORS[sd.DETECTOR]).fit(X, y)
        out[f"auprc_{name}"] = float(average_precision_score(yt, clf.predict_proba(Xt)[:, 1]))
    return out


def fixture(root, kind, seed=11):
    """Made-up tables. Customers use eight own merchants. Fraud is a single row at a new merchant among home rows.
    'burst': in the real table the other new merchants come as trips of 8-15 consecutive rows; the synthetic tables have the same
             share of new merchants scattered row by row. Expected: pos changes nothing, long and real raise the synthetic tables.
    'flat':  the real table also has them scattered. Expected: the precondition fails (no reading) and no form changes anything."""
    rng = np.random.default_rng(seed); fresh = [0]

    def table(customers, burst, first_id):
        rows = []
        for u in range(customers):
            n = int(rng.integers(260, 340)); own = [f"own{first_id + u}_{k}" for k in range(8)]; trip = 0
            for i in range(n):
                fraud = False; new = False
                if burst and trip == 0 and i > 30 and rng.random() < .012:
                    trip = int(rng.integers(8, 16))
                if trip > 0:
                    trip -= 1; new = True
                elif i > 30 and rng.random() < .012:
                    fraud = True; new = True
                elif not burst and i > 30 and rng.random() < .12:
                    new = True
                if new:
                    fresh[0] += 1
                m = f"new{fresh[0]}" if new else own[int(rng.integers(0, 8))]
                rows.append((first_id + u, i, float(rng.exponential(30000)) if i else np.nan, m, float(np.exp(rng.normal(3.5, 1.0))), str(5000 + int(rng.integers(0, 10))),
                             "Swipe Transaction" if rng.random() < .8 else "Online Transaction", str(int(fraud))))
        return pd.DataFrame(rows, columns=["entity_id", "event_index", "gap", fu.MERCHANT, fu.AMOUNT, "category", "use_chip", fu.LABEL])

    root = Path(root); spec = {cc.REAL: (600, kind == "burst")}
    for i in range(4):
        spec[f"ibm_normal_impl_v1/runs/RA_20261108/generated_validation_{i}.parquet"] = (150, False)
        spec[f"ibm_realtabformer_v1/runs/rtf_table_20261108/generated_validation_{i}.parquet"] = (150, False)
    for k, (rel, (c, b)) in enumerate(spec.items()):
        p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); table(c, b, 10000 * (k + 1)).to_parquet(p, index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root"); ap.add_argument("--selftest"); ap.add_argument("--kind", default="burst"); a = ap.parse_args()
    t0 = time.time(); out = OUT; subsets, subset_customers = cc.SUBSETS, cc.SUBSET_CUSTOMERS
    if a.selftest:
        root = Path(a.selftest); fixture(root, a.kind); out = root / "reports"; subsets, subset_customers = 4, 150
    else:
        root = Path(a.root)
    out.mkdir(parents=True, exist_ok=True)
    real = cc.load(root / cc.REAL); info = dict(rows=int(len(real)), customers=int(real.entity_id.nunique()), frauds=int(real[fu.LABEL].sum()))
    if not a.selftest and info != cc.EXPECT:
        sys.exit(f"STOP: real train table {info} differs from the recorded {cc.EXPECT}")
    fu.configure(real); cols = list(fu.ROW) + list(fu.HISTORY); freal = fu.features(real)
    Xr = freal[cols].to_numpy(dtype=float); yr = freal.y.to_numpy(); ur = freal.entity_id.to_numpy(); print("real", info, round(time.time() - t0), "s", flush=True)
    ent, t, L = layout(real); donor = (matrix(newflags(real), ent, t, L), L); full = fit(real)
    rows = []; rng = np.random.default_rng(cc.SEED); ids = np.sort(real.entity_id.unique())
    for k in range(subsets):     # the same subsets and seeds as clustering_check_v1; the tables are fitted on the subset, the other customers are scored
        pick = rng.choice(ids, subset_customers, replace=False); m = np.isin(ur, pick); sub = real[np.isin(real.entity_id.to_numpy(), pick)].reset_index(drop=True)
        r = one(sub, cols, Xr[~m], yr[~m], cc.SEED + k, fit(sub))
        rows.append(dict(arm="real_subset", table=f"subset_{k}", **r)); print("real_subset", k, {f: round(r[f"auprc_{f}"], 4) for f in ["given"] + FORMS}, flush=True)
    for arm, (pattern, step) in ARMS.items():
        files = sorted(glob.glob(str(root / pattern)))[::step]
        if not files:
            sys.exit(f"STOP: no table for arm {arm}")
        for k, p in enumerate(files):
            r = one(cc.load(p), cols, Xr, yr, cc.SEED + 100 + k, full, donor)
            rows.append(dict(arm=arm, table="/".join(Path(p).parts[-2:]), **r)); print(arm, k, {f: round(r[f"auprc_{f}"], 4) for f in ["given"] + FORMS + ["real"]}, flush=True)
        pd.DataFrame(rows).to_csv(out / "TABLES.csv", index=False)
    tb = pd.DataFrame(rows); tb.to_csv(out / "TABLES.csv", index=False)
    summ = dict(protocol="study1_state_first/novelty_gate_v1/PROTOCOL.md", selftest=bool(a.selftest), real=info, rule=dict(precondition=PRE, works=WORKS, works_replicated=WORKS_REP, drop=DROP),
                arms={}, test_or_development_rows_read=0)
    for arm, g in tb.groupby("arm"):
        d = dict(tables=int(len(g)))
        for name in ["given"] + FORMS + ["real"]:
            if g[f"auprc_{name}"].notna().any() if f"auprc_{name}" in g else False:
                d[name] = dict(auprc=float(g[f"auprc_{name}"].mean()), burst=float(g[f"burst_{name}"].mean()), new_rate=float(g[f"new_rate_{name}"].mean()),
                               merchants_per_customer=float(g[f"merchants_per_customer_{name}"].mean()))
        for name in ["given", "hist", "long", "real"]:
            if name in d:
                x = g[f"auprc_{name}"] - g.auprc_pos; d[name]["minus_pos"] = float(x.mean()); d[name]["minus_pos_sem"] = float(x.sem()); d[name]["tables_above_pos"] = int((x > 0).sum())
        summ["arms"][arm] = d
    ref, ra, rt = summ["arms"]["real_subset"], summ["arms"]["RA"], summ["arms"]["rtf_table"]
    pre = ref["given"]["minus_pos"]; clear = lambda d, thr: bool(d["minus_pos"] >= thr and d["minus_pos"] > 2 * d["minus_pos_sem"])  # noqa: E731
    verdict = ("no reading: on real tables the row-by-row decision loses less than the precondition" if pre < PRE else
               "drop: even the real arrangement does not raise the synthetic tables" if ra["real"]["minus_pos"] < DROP else
               "works" if clear(ra["long"], WORKS) else "the arrangement matters but this form does not restore it")
    summ.update(precondition_real_given_minus_pos=pre, verdict=verdict, replicated_in_rtf_table=bool(verdict == "works" and clear(rt["long"], WORKS_REP)),
                short_memory_alone_works=bool(clear(ra["hist"], WORKS)),
                share_of_gap_to_real=dict(RA=float(ra["long"]["minus_pos"] / (ref["given"]["auprc"] - ra["pos"]["auprc"])), rtf_table=float(rt["long"]["minus_pos"] / (ref["given"]["auprc"] - rt["pos"]["auprc"]))),
                given_reproduces_clustering_check_v1=None if a.selftest else {k: bool(abs(summ["arms"][k]["given"]["auprc"] - v) < 5e-4) for k, v in EXPECT_GIVEN.items()},
                seconds=round(time.time() - t0))
    (out / "SUMMARY.json").write_text(json.dumps(summ, indent=1) + "\n")
    for arm, d in summ["arms"].items():
        print(arm, json.dumps({n: dict(auprc=round(v["auprc"], 4), minus_pos=round(v.get("minus_pos", 0), 4), burst=round(v["burst"], 3), new_rate=round(v["new_rate"], 3)) for n, v in d.items() if isinstance(v, dict)}), flush=True)
    print(json.dumps({k: summ[k] for k in ("precondition_real_given_minus_pos", "verdict", "replicated_in_rtf_table", "short_memory_alone_works", "share_of_gap_to_real", "given_reproduces_clustering_check_v1")}))
    print(summ["seconds"], "s")


if __name__ == "__main__":
    main()
