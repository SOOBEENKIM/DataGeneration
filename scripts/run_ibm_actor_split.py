"""ibm_actor_split_v1 (docs/ibm_actor_split_v1/PROTOCOL.md): is a card's sequence written by two actors?
Diagnosis only: no model change, no training of generators, no sampling, CPU. The sealed test split and the
confirmation-year tables are never read. Detectors are the registered `stable` detector with the registered features.
    cd /home/ssd-990/soobeenkim/DataGeneration && ./run python scripts/run_ibm_actor_split.py
    python scripts/run_ibm_actor_split.py --smoke      # random toy frame, no data read, nothing written
"""
import bisect, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import fraud_utility as fu  # noqa: E402

SF = ROOT / "artifacts"
IBM = SF / "ibm_tabformer_v1"
OUT = ROOT / "docs/ibm_actor_split_v1"
C, M, A, Y = "entity_id", "receiver_or_mark", "amount_or_numeric_value", "event_is_fraud"
SEED, N_DEV, FLOOR_DRAWS = 20261127, 240, 200
WINDOW, B_FRAUD, B_NORMAL, SAMPLE_NORMAL, ZONE, NEAR = 50, 20, 5, 20000, 20, 10
KEYS = ["P_fn", "adopt_fraud", "F_ff"]  # the three statistics used by J3


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prep(frame):
    d = frame.sort_values([C, "event_index"], kind="stable").reset_index(drop=True)
    lab = pd.to_numeric(d[Y], errors="coerce"); d["y"] = lab.where(lab.isin([0, 1]), 0).astype(int)
    d["m"] = pd.factorize(d[M].astype(str))[0]
    d["la"] = np.log1p(pd.to_numeric(d[A], errors="coerce").clip(lower=0).fillna(0))
    return d


def actor_tables(d, seed):
    """Row-level and introduction-level tables for one frame (real or generated). Labels are used here on purpose:
    the question is who wrote which row. Returns (rows, intro)."""
    rng = np.random.default_rng(seed)
    cust = []
    for cid, g in d.groupby(C, sort=False):
        m = g.m.to_numpy(); y = g.y.to_numpy(); la = g.la.to_numpy(); n = len(m)
        nrank = np.concatenate([[0], np.cumsum(y == 0)[:-1]]); frank = np.concatenate([[0], np.cumsum(y == 1)[:-1]])
        first_any, first_n, first_f, occ_n = {}, {}, {}, {}
        for i in range(n):
            mi = m[i]
            if mi not in first_any:
                first_any[mi] = i
            if y[i] == 0:
                if mi not in first_n:
                    first_n[mi] = nrank[i]
                occ_n.setdefault(mi, []).append(nrank[i])
            elif mi not in first_f:
                first_f[mi] = frank[i]
        cust.append(dict(cid=cid, m=m, y=y, la=la, nrank=nrank, frank=frank, first_any=first_any, first_n=first_n, first_f=first_f, occ_n=occ_n,
                         n_normal=int((y == 0).sum()), fraud_set=set(first_f)))
    has_f = [k for k, c in enumerate(cust) if c["fraud_set"]]
    rows, intro = [], []
    for k, c in enumerate(cust):
        m, y, la, nrank, frank = c["m"], c["y"], c["la"], c["nrank"], c["frank"]; n = len(m)
        in_n = np.array([c["first_n"].get(m[i], 1 << 60) < nrank[i] for i in range(n)])
        in_f = np.array([c["first_f"].get(m[i], 1 << 60) < frank[i] for i in range(n)])
        # median log amount of the last 20 NORMAL rows strictly before each row (min 5)
        nl = la[y == 0]; medn = pd.Series(nl).rolling(20, min_periods=5).median().to_numpy()  # medn[j] = median of normal rows j-19..j
        ref = np.where(nrank >= 1, medn[np.clip(nrank - 1, 0, len(medn) - 1)], np.nan) if len(medn) else np.full(n, np.nan)
        # interleaving: a fraud row, next row normal, another fraud row within the next NEAR rows
        fpos = np.flatnonzero(y == 1); inter = np.zeros(n, bool)
        for i in fpos:
            if i + 1 < n and y[i + 1] == 0 and y[i + 2:i + 1 + NEAR].any():
                inter[i] = True
        # zones for normal rows: rows since the last fraud row / rows to the next fraud row
        since = np.full(n, 1 << 30); to_next = np.full(n, 1 << 30)
        if len(fpos):
            idx = np.arange(n); j = np.searchsorted(fpos, idx, side="right") - 1
            since = np.where(j >= 0, idx - fpos[np.clip(j, 0, None)], 1 << 30)
            j2 = np.searchsorted(fpos, idx, side="left"); to_next = np.where(j2 < len(fpos), fpos[np.clip(j2, None, len(fpos) - 1)] - idx, 1 << 30)
        # transplant baselines
        others = [q for q in range(len(cust)) if q != k]; others_f = [q for q in has_f if q != k]
        base_n = np.full(n, np.nan); base_f = np.full(n, np.nan)
        fr = np.flatnonzero(y == 1)
        take = np.flatnonzero(y == 0)
        for i in fr:
            if nrank[i] >= 1 and others:
                pick = rng.choice(others, size=B_FRAUD)
                base_n[i] = np.mean([cust[q]["first_n"].get(m[i], 1 << 60) < nrank[i] for q in pick])
            if frank[i] >= 1 and others_f:
                pick = rng.choice(others_f, size=B_FRAUD)
                base_f[i] = np.mean([m[i] in cust[q]["fraud_set"] for q in pick])
        r = pd.DataFrame(dict(cid=c["cid"], pos=np.arange(n), y=y, nrank=nrank, frank=frank, in_n=in_n, in_f=in_f, base_n=base_n, base_f=base_f,
                              la=la, ref=ref, inter=inter, since=since, to_next=to_next, k=k))
        rows.append(r)
        for mi, i in c["first_any"].items():  # introductions
            if i == 0:
                continue
            after = nrank[i] + (1 if y[i] == 0 else 0)
            if c["n_normal"] < after + WINDOW:
                intro.append(dict(cid=c["cid"], by=int(y[i]), eligible=False, adopted=np.nan)); continue
            o = c["occ_n"].get(mi, []); j = bisect.bisect_left(o, after)
            intro.append(dict(cid=c["cid"], by=int(y[i]), eligible=True, adopted=float(j < len(o) and o[j] < after + WINDOW)))
    rows = pd.concat(rows, ignore_index=True); intro = pd.DataFrame(intro, columns=["cid", "by", "eligible", "adopted"])
    # transplant baseline for a sample of normal rows
    cand = rows.index[(rows.y == 0) & (rows.nrank >= 1)].to_numpy()
    samp = rng.choice(cand, size=min(SAMPLE_NORMAL, len(cand)), replace=False) if len(cand) else np.array([], int)
    rows["samp"] = False; rows.loc[samp, "samp"] = True
    mm = d.m.to_numpy(); bn = rows.base_n.to_numpy().copy(); kk = rows.k.to_numpy(); nr = rows.nrank.to_numpy()
    if len(cust) > 1:
        for i in samp:
            pick = rng.integers(0, len(cust) - 1, size=B_NORMAL); pick = pick + (pick >= kk[i])
            bn[i] = np.mean([cust[q]["first_n"].get(mm[i], 1 << 60) < nr[i] for q in pick])
    rows["base_n"] = bn
    return rows, intro


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def stats(rows, intro):
    f = rows[rows.y == 1]; fn = f[f.nrank >= 1]; ff = f[f.frank >= 1]; ns = rows[rows.samp]
    nf = rows[(rows.y == 0) & (rows.frank >= 1)]
    P_fn = fn.in_n.mean() if len(fn) else np.nan; base_fn = fn.base_n.mean() if len(fn) else np.nan
    P_nn = ns.in_n.mean() if len(ns) else np.nan; base_nn = ns.base_n.mean() if len(ns) else np.nan
    D_fn, D_nn = P_fn - base_fn, P_nn - base_nn
    el = intro[intro.eligible.astype(bool)] if len(intro) else intro
    af = el[el.by == 1].adopted.mean() if len(el) else np.nan; an = el[el.by == 0].adopted.mean() if len(el) else np.nan
    return dict(rows=int(len(rows)), fraud_rows=int(len(f)), customers=int(rows.cid.nunique()), customers_with_fraud=int(f.cid.nunique()),
                P_fn=float(P_fn), base_fn=float(base_fn), D_fn=float(D_fn), P_nn=float(P_nn), base_nn=float(base_nn), D_nn=float(D_nn),
                rho_f=float(D_fn / D_nn) if D_nn and np.isfinite(D_nn) else np.nan,
                F_ff=float(ff.in_f.mean()) if len(ff) else np.nan, base_ff=float(ff.base_f.mean()) if len(ff) else np.nan, fraud_rows_with_fraud_past=int(len(ff)),
                fraud_new_to_card=float((~f.in_n & ~f.in_f).mean()) if len(f) else np.nan, fraud_only_in_fraud_past=float((~f.in_n & f.in_f).mean()) if len(f) else np.nan,
                adopt_fraud=float(af), adopt_normal=float(an), intro_fraud_eligible=int((el.by == 1).sum()) if len(el) else 0, intro_normal_eligible=int((el.by == 0).sum()) if len(el) else 0,
                adopt_ratio=float(af / an) if an and np.isfinite(an) else np.nan,
                leak_normal_at_intruder_only=float((nf.in_f & ~nf.in_n).mean()) if len(nf) else np.nan, normal_rows_after_fraud=int(len(nf)),
                corr_amount_fraud=spearman(fn.la.to_numpy(), fn.ref.to_numpy()), corr_amount_normal=spearman(ns.la.to_numpy(), ns.ref.to_numpy()),
                interleave=float(f.inter.mean()) if len(f) else np.nan)


def three(rows, intro, ids):
    """The three J3 statistics on a customer subset (fast path for the floor)."""
    r = rows[rows.cid.isin(ids)]; f = r[r.y == 1]; fn = f[f.nrank >= 1]; ff = f[f.frank >= 1]
    el = intro[intro.cid.isin(ids) & intro.eligible.astype(bool) & (intro.by == 1)]
    return dict(P_fn=fn.in_n.mean() if len(fn) else np.nan, adopt_fraud=el.adopted.mean() if len(el) else np.nan, F_ff=ff.in_f.mean() if len(ff) else np.nan)


def zone_readout(dev_rows, test, score, top=0.01):
    """Where the alerts fall on the REAL dev table. `dev_rows` and `test` are in the same (customer, event_index) order."""
    score = np.asarray(score, float); alert = score >= np.quantile(score, 1 - top); y = test.y.to_numpy()
    since = dev_rows.since.to_numpy(); to_next = dev_rows.to_next.to_numpy(); nm = y == 0
    post = nm & (since <= ZONE); pre = nm & ~post & (to_next <= ZONE); far = nm & ~post & ~pre
    out = fu.state_metrics(test, score, top); out = {k: out[k] for k in ("onset_recall_top1", "continuation_recall_top1")}
    fp = alert & nm
    for name, z in (("post", post), ("pre", pre), ("far", far)):
        out[f"alert_rate_{name}"] = float(alert[z].mean()) if z.any() else np.nan; out[f"fp_{name}"] = int((fp & z).sum()); out[f"rows_{name}"] = int(z.sum())
    out["fp_total"] = int(fp.sum()); out["alerts"] = int(alert.sum())
    from sklearn.metrics import average_precision_score
    out["auprc"] = float(average_precision_score(y, score))
    return out


def toy(seed, customers=30, n=260):
    rng = np.random.default_rng(seed); fr = []
    for c in range(customers):
        y = np.zeros(n, int)
        if c % 2 == 0:
            s = rng.integers(60, 150); y[[s, s + 1, s + 3]] = 1
        m = np.where(y == 1, rng.integers(900, 905, n), rng.integers(0, 12, n) + 20 * (c % 5))
        fr.append(pd.DataFrame({C: f"c{c}", "event_index": np.arange(n), "gap": rng.exponential(100, n), M: m.astype(str), A: rng.lognormal(3, 1, n) * (1 + 2 * y),
                                "category": rng.integers(0, 5, n).astype(str), "use_chip": np.where(y == 1, "online", "swipe"), Y: y}))
    return pd.concat(fr, ignore_index=True)


def main():
    smoke = "--smoke" in sys.argv; t0 = time.time()
    if smoke:
        train_raw, dev_raw = toy(1, 60), toy(2, 30); n_dev = 20; gens = [("toy", 0, 0, None)]
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        src = dict(train=IBM / "prepared/train.parquet", dev=IBM / "prepared/validation.parquet")
        train_raw = pd.read_parquet(src["train"]); dev_raw = pd.read_parquet(src["dev"]); n_dev = N_DEV
        assert not set(train_raw[C]) & set(dev_raw[C]) and train_raw[C].nunique() == 1000 and dev_raw[C].nunique() == N_DEV
        gens = []
        for fs, seeds in {20261108: (20261100, 20261101), 20261109: (20261110, 20261111)}.items():
            for gs in (20261011, 20261012):
                gens.append(("ARGN_native", fs, gs, IBM / f"runs/native_{fs}/generated_validation_{gs}.parquet"))
            for gs in seeds:
                gens.append(("RA", fs, gs, SF / f"ibm_normal_impl_v1/runs/RA_{fs}/generated_validation_{gs}.parquet"))
                gens.append(("rtf_table", fs, gs, SF / f"ibm_realtabformer_v1/runs/rtf_table_{fs}/generated_validation_{gs}.parquet"))
    # S1-S3, S5 on real tables
    summary, tabs = {}, {}
    for name, raw in (("train", train_raw), ("dev", dev_raw)):
        rows, intro = actor_tables(prep(raw), SEED + (0 if name == "train" else 1)); tabs[name] = (rows, intro); summary[name] = stats(rows, intro)
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary[name].items()}), flush=True)
    # floor: two disjoint subsets of n_dev train customers
    rows, intro = tabs["train"]; ids = np.sort(rows.cid.unique()); rng = np.random.default_rng(SEED + 2); fl = []
    rows_f = rows[rows.y == 1]; intro_f = intro[intro.by == 1]  # the three statistics only need fraud rows and fraud introductions
    for b in range(FLOOR_DRAWS if not smoke else 5):
        p = rng.permutation(ids); a, c = three(rows_f, intro_f, list(p[:n_dev])), three(rows_f, intro_f, list(p[n_dev:2 * n_dev]))
        fl.append(dict(draw=b, **{k: abs(a[k] - c[k]) for k in KEYS}))
    fl = pd.DataFrame(fl); floor = {k: dict(median=float(fl[k].median()), p95=float(fl[k].quantile(.95))) for k in KEYS}; summary["floor_abs_diff"] = floor
    # generated tables: statistics only
    grow = []
    for model, fs, gs, path in gens:
        if smoke:
            raw = toy(3, 30)
        elif not Path(path).exists():
            grow.append(dict(model=model, fit=fs, draw=gs, path=str(path), skipped=True)); continue
        else:
            raw = pd.read_parquet(path)
        r, it = actor_tables(prep(raw), SEED + 10 + len(grow)); s = stats(r, it)
        grow.append(dict(model=model, fit=fs, draw=gs, path=str(path), sha256=sha(path) if path else "", skipped=False, **s))
        print(model, fs, gs, {k: round(s[k], 3) for k in ("P_fn", "base_fn", "F_ff", "adopt_fraud", "adopt_normal", "rho_f")}, flush=True)
    gdf = pd.DataFrame(grow); ok = gdf[~gdf.skipped.astype(bool)] if len(gdf) else gdf
    num = [c for c in ok.columns if c not in ("model", "fit", "draw", "path", "sha256", "skipped")]
    summary["generated_mean"] = {m: {c: float(s[c].mean()) for c in num} for m, s in ok.groupby("model")}
    summary["generated_minus_dev"] = {m: {k: float((s[k] - summary["dev"][k]).mean()) for k in KEYS} for m, s in ok.groupby("model")}
    # S4 error location: registered detector, registered features, scored on REAL dev
    dev_p = prep(dev_raw); dev_rows = tabs["dev"][0]
    fu.configure(dev_raw); test = fu.features(dev_raw); cols = fu.select_columns(list(fu.ROW) + fu.HISTORY, "all")
    assert len(test) == len(dev_rows) and (test.entity_id.to_numpy() == dev_p[C].to_numpy()).all()
    det = []; tids = np.sort(train_raw[C].unique())
    for i in range(4 if not smoke else 1):
        pick = np.random.default_rng(SEED + 100 + i).choice(tids, size=n_dev, replace=False)
        clf = fu.fit(fu.features(train_raw[train_raw[C].isin(pick)]), cols, detector="stable")
        det.append(dict(source="real_train_subset", fit=0, draw=i, **zone_readout(dev_rows, test, clf.predict_proba(test[cols].to_numpy())[:, 1])))
    for model, fs, gs, path in gens:
        if smoke:
            raw = toy(3, 30)
        elif not Path(path).exists():
            continue
        else:
            raw = pd.read_parquet(path)
        tr = fu.features(raw)
        if tr.y.sum() < 2:
            continue
        clf = fu.fit(tr, cols, detector="stable")
        det.append(dict(source=model, fit=fs, draw=gs, **zone_readout(dev_rows, test, clf.predict_proba(test[cols].to_numpy())[:, 1])))
        print("detector", model, fs, gs, round(det[-1]["auprc"], 3), flush=True)
    det = pd.DataFrame(det); summary["error_location_mean"] = {m: {c: float(s[c].mean()) for c in s.columns if c not in ("source", "fit", "draw")} for m, s in det.groupby("source")}
    # pre-registered judgments
    j1 = bool(all(summary[s]["rho_f"] <= .25 for s in ("train", "dev")))
    j2 = bool(all(summary[s]["adopt_fraud"] <= .5 * summary[s]["adopt_normal"] for s in ("train", "dev")))
    ra = summary["generated_minus_dev"].get("RA" if not smoke else "toy", {})
    beyond = {k: bool(abs(ra.get(k, np.nan)) > floor[k]["p95"]) for k in KEYS}; j3 = bool(any(beyond.values()))
    overall = "premise_and_headroom" if (j1 and j2 and j3) else "premise_without_headroom" if (j1 and j2) else "premise_fails"
    summary["judgment"] = dict(J1_intruder_ignores_cardholder=j1, J2_cardholder_ignores_intruder=j2, J3_RA_beyond_floor=beyond, J3_headroom=j3, overall=overall)
    print(json.dumps(summary["judgment"], indent=1)); print(det.groupby("source").mean(numeric_only=True).round(4).T.to_string())
    if smoke:
        print("smoke ok", round(time.time() - t0, 1), "s"); return
    pd.DataFrame([dict(table=k, **summary[k]) for k in ("train", "dev")]).to_csv(OUT / "REAL.csv", index=False)
    fl.to_csv(OUT / "FLOOR_DRAWS.csv", index=False); gdf.to_csv(OUT / "GENERATIONS.csv", index=False); det.to_csv(OUT / "ERROR_LOCATION.csv", index=False)
    json.dump(summary, open(OUT / "SUMMARY.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(sources={k: str(v) for k, v in src.items()}, source_sha256={k: sha(v) for k, v in src.items()}, protocol_sha256=sha(OUT / "PROTOCOL.md"),
                   script_sha256=sha(__file__), fraud_utility_sha256=sha(ROOT / "benchmarks/fraud_utility.py"), seed=SEED, floor_draws=FLOOR_DRAWS, window=WINDOW,
                   generations=int(len(ok)), skipped=int(len(gdf) - len(ok)), test_read=False, seconds=round(time.time() - t0),
                   created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "RUN.json", "w"), indent=1)


if __name__ == "__main__":
    main()
