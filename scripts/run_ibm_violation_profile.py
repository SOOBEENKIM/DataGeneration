"""ibm_violation_profile_v1 (docs/ibm_violation_profile_v1/PROTOCOL.md): which per-entity rules does fraud break?
Diagnosis only: no model change, no training of generators, no sampling, CPU. The sealed test split and the
confirmation-year tables are never read. Detectors are fitted on REAL train and scored on REAL dev only.
    cd /home/ssd-990/soobeenkim/DataGeneration && ./run python scripts/run_ibm_violation_profile.py
"""
import hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import fraud_utility as fu  # noqa: E402

SF = ROOT / "artifacts"
IBM = SF / "ibm_tabformer_v1"
OUT = ROOT / "docs/ibm_violation_profile_v1"
C, M, A, CAT, CH, Y = "entity_id", "receiver_or_mark", "amount_or_numeric_value", "category", "use_chip", "event_is_fraud"
RULES = ["R1_habit", "R2_channel", "R3_category", "R4_amount", "R5_gap"]
FLOOR_SEED, FLOOR_DRAWS, N_DEV = 20261126, 200, 240
DET_SEEDS = (20261108, 20261109, 20261110)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prep(frame):
    d = frame.sort_values([C, "event_index"], kind="stable").reset_index(drop=True)
    d[M] = d[M].astype(str); d[CAT] = d[CAT].astype(str); d[CH] = d[CH].astype(str)
    lab = pd.to_numeric(d[Y], errors="coerce"); d["y"] = lab.where(lab.isin([0, 1]), 0).astype(int)
    return d


def reference_tables(train):
    """Counts over train NORMAL rows: per (merchant, value) and per (customer, merchant, value)."""
    n = train[train.y.eq(0)]
    ref = {}
    for col in (CH, CAT):
        tot = n.groupby([M, col]).size().rename("n_tot").reset_index()
        own = n.groupby([C, M, col]).size().rename("n_own").reset_index()
        ref[col] = (tot, own)
    return ref


def usual_value(d, col, ref, leave_own):
    """Usual value of `col` at the row's merchant: mode over train normal rows of OTHER customers (own rows removed when
    `leave_own`); fallback = the value this customer used at this merchant on the previous visit; else undefined (NaN)."""
    tot, own = ref[col]
    pairs = d[[C, M]].drop_duplicates()
    cand = pairs.merge(tot, on=M, how="inner")
    if leave_own:
        cand = cand.merge(own, on=[C, M, col], how="left"); cand["n"] = cand.n_tot - cand.n_own.fillna(0)
    else:
        cand["n"] = cand.n_tot
    cand = cand[cand.n > 0].sort_values([C, M, "n", col], ascending=[True, True, False, True], kind="stable")
    best = cand.drop_duplicates([C, M])[[C, M, col]].rename(columns={col: "usual"})
    out = d[[C, M]].merge(best, on=[C, M], how="left")["usual"]
    out.index = d.index
    prev = d.groupby([C, M], sort=False)[col].shift()
    return out.where(out.notna(), prev)


def rules(d, ref, tau, leave_own):
    """Adds keep flags (1 keep, 0 break, NaN undefined), signed deviations and directions."""
    d["R1_habit"] = d.duplicated([C, M]).astype(float)
    d.loc[d.event_index.eq(0), "R1_habit"] = np.nan  # no past at the first row
    for name, col in (("R2_channel", CH), ("R3_category", CAT)):
        u = usual_value(d, col, ref, leave_own)
        d[name] = np.where(u.isna(), np.nan, (d[col] == u).astype(float))
    amt = pd.to_numeric(d[A], errors="coerce").clip(lower=0).fillna(0); gap = pd.to_numeric(d.gap, errors="coerce").clip(lower=0).fillna(0)
    d["la"] = np.log1p(amt); d["lg"] = np.log1p(gap)
    g = d.groupby(C, sort=False)  # same windows as the registered detector's amount_vs_med20 / gap_vs_med20
    med_a = g.la.transform(lambda x: x.shift().rolling(20, min_periods=5).median())
    med_g = g.lg.transform(lambda x: x.shift().rolling(20, min_periods=5).median())
    d["dev_a"] = d.la - med_a; d["dev_g"] = d.lg - med_g
    if tau is None:
        nrm = d.y.eq(0)
        tau = dict(a=float(d.dev_a[nrm].abs().quantile(.9)), g=float(d.dev_g[nrm].abs().quantile(.9)))
    d["R4_amount"] = np.where(d.dev_a.isna(), np.nan, (d.dev_a.abs() <= tau["a"]).astype(float))
    d["R5_gap"] = np.where(d.dev_g.isna(), np.nan, (d.dev_g.abs() <= tau["g"]).astype(float))
    d["dir_a"] = np.where(d.dev_a.isna(), np.nan, np.sign(d.dev_a) * (d.dev_a.abs() > tau["a"]))
    d["dir_g"] = np.where(d.dev_g.isna(), np.nan, np.sign(d.dev_g) * (d.dev_g.abs() > tau["g"]))
    d["defined"] = d[RULES].notna().all(axis=1)
    k = d[RULES].fillna(0).astype(int)
    d["pattern"] = (k.R1_habit.astype(str) + k.R2_channel.astype(str) + k.R3_category.astype(str) + k.R4_amount.astype(str) + k.R5_gap.astype(str)).where(d.defined)
    d["pattern72"] = (d.pattern + "|a" + d.dir_a.fillna(0).astype(int).astype(str) + "|g" + d.dir_g.fillna(0).astype(int).astype(str)).where(d.defined)
    prev_y = g.y.shift().fillna(0)
    d["onset"] = (d.y.eq(1) & prev_y.ne(1)).astype(int)
    return d, tau


def dist(s, support):
    c = s.value_counts().reindex(support, fill_value=0).astype(float)
    return c / c.sum() if c.sum() else c


def tv(p, q):
    return float(0.5 * np.abs(p.to_numpy() - q.to_numpy()).sum())


def concentration(p):
    q = p.sort_values(ascending=False).to_numpy(); cum = np.cumsum(q)
    ent = float(-(q[q > 0] * np.log2(q[q > 0])).sum())
    return dict(n80=int(np.searchsorted(cum, .8 - 1e-12) + 1), n90=int(np.searchsorted(cum, .9 - 1e-12) + 1), entropy_bits=ent,
                top=[dict(pattern=k, share=float(v)) for k, v in p.sort_values(ascending=False).head(8).items()])


def independence(d, support):
    m = d[RULES].mean().to_numpy(); probs = {}
    for bits in itertools.product([0, 1], repeat=5):
        pr = 1.0
        for b, mk in zip(bits, m):
            pr *= mk if b else (1 - mk)
        probs["".join(map(str, bits))] = pr
    return pd.Series(probs).reindex(support, fill_value=0)


def detect(tr, dv, cols, name):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    rows = []
    for s in DET_SEEDS:
        clf = HistGradientBoostingClassifier(random_state=s, **fu.DETECTORS["stable"]).fit(tr[cols].to_numpy(dtype=float), tr.y.to_numpy())
        sc = clf.predict_proba(dv[cols].to_numpy(dtype=float))[:, 1]
        kth = int(np.ceil(len(sc) * .01)); top = np.argsort(-sc)[:kth]
        rows.append(dict(set=name, seed=s, n_features=len(cols), auprc=float(average_precision_score(dv.y.to_numpy(), sc)),
                         recall_top1pct=float(dv.y.to_numpy()[top].sum() / max(dv.y.sum(), 1))))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    src = dict(train=IBM / "prepared/train.parquet", dev=IBM / "prepared/validation.parquet")
    train = prep(pd.read_parquet(src["train"])); dev = prep(pd.read_parquet(src["dev"]))
    assert not set(train[C]) & set(dev[C]) and train[C].nunique() == 1000 and dev[C].nunique() == N_DEV
    ref = reference_tables(train)
    train, tau = rules(train, ref, None, leave_own=True)
    dev, _ = rules(dev, ref, tau, leave_own=False)
    support = ["".join(map(str, b)) for b in itertools.product([0, 1], repeat=5)]
    # V1 rule keep rates
    v1 = []
    for split, d in (("train", train), ("dev", dev)):
        for state, sub in (("normal", d[d.y.eq(0)]), ("fraud", d[d.y.eq(1)]), ("fraud_onset", d[d.onset.eq(1)]), ("fraud_continuation", d[d.y.eq(1) & d.onset.eq(0)])):
            row = dict(split=split, state=state, rows=len(sub), rows_all_defined=int(sub.defined.sum()))
            row.update({r: float(sub[r].mean()) for r in RULES}); row.update({f"{r}_defined": float(sub[r].notna().mean()) for r in RULES})
            row.update(amount_high=float((sub.dir_a > 0).mean()), amount_low=float((sub.dir_a < 0).mean()), gap_short=float((sub.dir_g < 0).mean()), gap_long=float((sub.dir_g > 0).mean()))
            v1.append(row)
    pd.DataFrame(v1).to_csv(OUT / "RULE_RATES.csv", index=False)
    # V2/V3 patterns
    pats, summary = {}, dict(tau=tau)
    for split, d in (("train", train), ("dev", dev)):
        for state, mask in (("normal", d.y.eq(0)), ("fraud", d.y.eq(1)), ("fraud_onset", d.onset.eq(1)), ("fraud_continuation", d.y.eq(1) & d.onset.eq(0))):
            sub = d[mask & d.defined]; p = dist(sub.pattern, support); pats[f"{split}_{state}"] = p
            pats[f"{split}_{state}_n"] = sub.pattern.value_counts().reindex(support, fill_value=0)
            s = concentration(p); s["rows"] = int(len(sub))
            if state == "fraud":
                ind = independence(sub, support); s["tv_vs_independence"] = tv(p, ind)
                p72 = sub.pattern72.value_counts(normalize=True); s["n80_of_72"] = int(np.searchsorted(np.cumsum(p72.to_numpy()), .8 - 1e-12) + 1); s["patterns72_observed"] = int(len(p72))
            summary[f"{split}_{state}"] = s
    pd.DataFrame(pats).to_csv(OUT / "PATTERNS_REAL.csv", index_label="pattern_R1R2R3R4R5_1keep")
    # V4 stability and floor
    summary["tv_train_dev_fraud"] = tv(pats["train_fraud"], pats["dev_fraud"]); summary["tv_train_dev_normal"] = tv(pats["train_normal"], pats["dev_normal"])
    summary["tv_onset_vs_continuation_train"] = tv(pats["train_fraud_onset"], pats["train_fraud_continuation"])
    summary["tv_onset_vs_continuation_dev"] = tv(pats["dev_fraud_onset"], pats["dev_fraud_continuation"])
    ids = np.sort(train[C].unique()); rng = np.random.default_rng(FLOOR_SEED); fl = []
    tf = train[train.defined]
    for b in range(FLOOR_DRAWS):
        pick = set(rng.choice(ids, size=N_DEV, replace=False).tolist()); inn = tf[C].isin(pick)
        a_f, b_f = tf[inn & tf.y.eq(1)], tf[~inn & tf.y.eq(1)]
        fl.append(dict(draw=b, fraud_rows_subset=len(a_f), tv_fraud=tv(dist(a_f.pattern, support), dist(b_f.pattern, support)) if len(a_f) else np.nan,
                       tv_normal=tv(dist(tf[inn & tf.y.eq(0)].pattern, support), dist(tf[~inn & tf.y.eq(0)].pattern, support))))
    fl = pd.DataFrame(fl); fl.to_csv(OUT / "FLOOR_DRAWS.csv", index=False)
    summary["floor_tv_fraud"] = dict(median=float(fl.tv_fraud.median()), p95=float(fl.tv_fraud.quantile(.95)), draws_without_fraud=int(fl.tv_fraud.isna().sum()))
    summary["floor_tv_normal"] = dict(median=float(fl.tv_normal.median()), p95=float(fl.tv_normal.quantile(.95)))
    # V5 information (real train -> real dev)
    for d in (train, dev):
        d["a_high"] = (d.dir_a > 0).astype(float).where(d.dir_a.notna()); d["a_low"] = (d.dir_a < 0).astype(float).where(d.dir_a.notna())
        d["g_short"] = (d.dir_g < 0).astype(float).where(d.dir_g.notna()); d["g_long"] = (d.dir_g > 0).astype(float).where(d.dir_g.notna())
    det = detect(train, dev, RULES, "a_flags5")
    det += detect(train, dev, RULES + ["a_high", "a_low", "g_short", "g_long"], "b_flags_directions")
    det += detect(train, dev, ["R1_habit", "R2_channel", "R3_category", "dev_a", "dev_g"], "e_magnitudes")
    fu.configure(dev); ftr = fu.features(train[[C, "event_index", "gap", M, A, CAT, CH, Y]]); fdv = fu.features(dev[[C, "event_index", "gap", M, A, CAT, CH, Y]])
    det += detect(ftr, fdv, list(fu.ROW) + list(fu.HISTORY), "c_registered_row_history")
    det = pd.DataFrame(det); det.to_csv(OUT / "DETECT.csv", index=False)
    dm = det.groupby("set")[["auprc", "recall_top1pct"]].mean(); summary["detect_mean"] = {k: dict(auprc=float(v.auprc), recall_top1pct=float(v.recall_top1pct)) for k, v in dm.iterrows()}
    ceil = dm.loc["c_registered_row_history", "auprc"]; summary["detect_share_of_ceiling"] = {k: float(v.auprc / ceil) for k, v in dm.iterrows()}
    # V7 generated tables: statistics only
    gens, grow, gp = [], [], {}
    for fs, seeds in {20261108: (20261100, 20261101), 20261109: (20261110, 20261111)}.items():
        for gs in (20261011, 20261012):
            gens.append(("ARGN_native", fs, gs, IBM / f"runs/native_{fs}/generated_validation_{gs}.parquet"))
        for gs in seeds:
            gens.append(("RA", fs, gs, SF / f"ibm_normal_impl_v1/runs/RA_{fs}/generated_validation_{gs}.parquet"))
            gens.append(("rtf_table", fs, gs, SF / f"ibm_realtabformer_v1/runs/rtf_table_{fs}/generated_validation_{gs}.parquet"))
    for model, fs, gs, path in gens:
        if not Path(path).exists():
            grow.append(dict(model=model, fit=fs, draw=gs, path=str(path), skipped=True)); continue
        gd, _ = rules(prep(pd.read_parquet(path)), ref, tau, leave_own=False)
        fr, nm = gd[gd.y.eq(1) & gd.defined], gd[gd.y.eq(0) & gd.defined]
        pf, pn = dist(fr.pattern, support), dist(nm.pattern, support); gp[f"{model}_{fs}_{gs}_fraud"] = pf; gp[f"{model}_{fs}_{gs}_normal"] = pn
        row = dict(model=model, fit=fs, draw=gs, path=str(path), sha256=sha(path), skipped=False, rows=len(gd), fraud_rows=int(gd.y.sum()), fraud_rows_defined=len(fr),
                   normal_defined_share=float(gd[gd.y.eq(0)].defined.mean()), fraud_defined_share=float(gd[gd.y.eq(1)].defined.mean()) if gd.y.sum() else np.nan,
                   tv_fraud_vs_dev=tv(pf, pats["dev_fraud"]) if len(fr) else np.nan, tv_normal_vs_dev=tv(pn, pats["dev_normal"]))
        row.update({f"fraud_{r}": float(gd[gd.y.eq(1)][r].mean()) if gd.y.sum() else np.nan for r in RULES}); row.update({f"normal_{r}": float(gd[gd.y.eq(0)][r].mean()) for r in RULES})
        grow.append(row); print(model, fs, gs, "fraud rows", row["fraud_rows"], "tv fraud", round(row["tv_fraud_vs_dev"], 3) if len(fr) else None, flush=True)
    gdf = pd.DataFrame(grow); gdf.to_csv(OUT / "GENERATIONS.csv", index=False)
    if gp:
        pd.DataFrame(gp).to_csv(OUT / "PATTERNS_GENERATED.csv", index_label="pattern_R1R2R3R4R5_1keep")
    if len(gdf) and "tv_fraud_vs_dev" in gdf:
        ok = gdf[~gdf.skipped.astype(bool)]
        summary["generated_mean"] = {m: {c: float(s[c].mean()) for c in s.columns if c.startswith(("tv_", "fraud_R", "normal_R")) or c in ("fraud_rows",)} for m, s in ok.groupby("model")}
    # pre-registered judgments
    r_dev = pd.DataFrame(v1).query("split == 'dev' and state == 'fraud'").iloc[0]
    p1 = bool((r_dev[RULES] < .5).any() and (r_dev[RULES] >= .9).any())
    p2 = bool(summary["train_fraud"]["n80"] <= 8 and summary["dev_fraud"]["n80"] <= 8)
    ratio = summary["tv_train_dev_fraud"] / summary["floor_tv_fraud"]["median"]; p3 = bool(ratio <= 3)
    best = max(summary["detect_share_of_ceiling"]["a_flags5"], summary["detect_share_of_ceiling"]["b_flags_directions"])
    p4 = "met" if best >= .5 else "lost" if best < .25 else "partial"
    overall = "stands" if (p1 and p2 and p3 and p4 == "met") else "dropped" if ((not p2) or p4 == "lost") else "partial"
    summary["judgment"] = dict(P1_selective=p1, P2_concentrated=p2, P3_stable=p3, P3_ratio_to_floor=float(ratio), P4_information=p4, P4_best_share=float(best), overall=overall)
    json.dump(summary, open(OUT / "SUMMARY.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(sources={k: str(v) for k, v in src.items()}, source_sha256={k: sha(v) for k, v in src.items()}, protocol_sha256=sha(OUT / "PROTOCOL.md"),
                   script_sha256=sha(__file__), fraud_utility_sha256=sha(ROOT / "benchmarks/fraud_utility.py"), floor_seed=FLOOR_SEED, floor_draws=FLOOR_DRAWS,
                   detector_seeds=list(DET_SEEDS), generations=int((~gdf.skipped.astype(bool)).sum()) if len(gdf) else 0, skipped=int(gdf.skipped.astype(bool).sum()) if len(gdf) else 0,
                   test_read=False, seconds=round(time.time() - t0), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "RUN.json", "w"), indent=1)
    print(json.dumps(summary["judgment"], indent=1)); print(pd.DataFrame(v1).round(3).to_string()); print(dm.round(4).to_string())


if __name__ == "__main__":
    main()
