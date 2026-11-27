"""ibm_counterparty_v1 (docs/ibm_counterparty_v1/PROTOCOL.md): does the merchant side of a transaction matter for the
fraud-detection task on real data, and does the adopted stack fall short on it?
Diagnosis only: no model change, no training of generators, no sampling, CPU. The sealed test split and the
confirmation-year tables are never read. Detector = the registered `stable` detector; the feature extension below is
registered by this protocol before any table is scored with it.
    cd /home/ssd-990/soobeenkim/DataGeneration && ./run python scripts/run_ibm_counterparty.py
    python scripts/run_ibm_counterparty.py --smoke      # random toy frame, no data read, nothing written
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import fraud_utility as fu  # noqa: E402

SF = ROOT / "artifacts"
IBM = SF / "ibm_tabformer_v1"
OUT = ROOT / "docs/ibm_counterparty_v1"
C, M, A, Y = "entity_id", "receiver_or_mark", "amount_or_numeric_value", "event_is_fraud"
SEED, N_DEV, FLOOR_DRAWS, N_REAL = 20261128, 240, 100, 8
DAY = 86400; W7, W30, DELAY, MIN_OTHERS, BIG = 7 * DAY, 30 * DAY, 7 * DAY, 5, 10 ** 10
WINDOW_YEAR, WINDOW_START = 2013, 1356998400  # 2013-01-01 00:00:00 UTC, the clock of scripts/ibm_tabformer_profile.py
E0 = ["mo_log_cnt", "mo_log_cust", "mo_log_recent7", "mo_recent_share", "mo_amount_dev", "mo_chan_share", "mo_cat_share"]  # no labels
E1 = ["mo_log_fraud", "mo_fraud_rate", "mo_log_fraud30", "mo_log_fcust"]  # other customers' labels, at least DELAY old
KEYS = ["fraud_merchant_multi", "fraud_prior_others_30d", "amount_merchant_corr"]  # the three statistics used by K3
K1_GAIN, K1_WINS, K2_GAP, K2_BELOW = .03, 7, .03, 3


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def order(frame):
    return frame.sort_values([C, "event_index"], kind="stable").reset_index(drop=True)


def clock(d):
    """Seconds since the customer's first event in the window (the prepared tables carry gaps only, no shared calendar)."""
    g = pd.to_numeric(d["gap"], errors="coerce").astype("float64").fillna(0).clip(lower=0)
    return g.groupby(d[C].to_numpy(), sort=False).cumsum().round().to_numpy().astype(np.int64)


def prior(code, t, tq, mask=None):
    """For every row i: number of rows j with code_j == code_i (and mask_j) and t_j < tq_i."""
    code = code.astype(np.int64); comp = code * BIG + t
    src = np.sort(comp if mask is None else comp[mask]); base = code * BIG
    return np.searchsorted(src, base + np.clip(tq, 0, BIG - 1), "left") - np.searchsorted(src, base, "left")


def prior_sum(code, t, tq, v):
    code = code.astype(np.int64); comp = code * BIG + t; o = np.argsort(comp, kind="stable"); src = comp[o]
    cs = np.concatenate([[0.0], np.cumsum(v[o])]); base = code * BIG
    return cs[np.searchsorted(src, base + np.clip(tq, 0, BIG - 1), "left")] - cs[np.searchsorted(src, base, "left")]


def first_time(code, t, sel=None):
    """Mask of the earliest row of every code among `sel` (ties: table order) and the time of that row per code."""
    idx = np.arange(len(code)) if sel is None else np.flatnonzero(sel)
    o = idx[np.lexsort((idx, t[idx], code[idx]))]; keep = np.ones(len(o), bool); keep[1:] = code[o][1:] != code[o][:-1]
    mask = np.zeros(len(code), bool); mask[o[keep]] = True
    ft = np.full(int(code.max()) + 1 if len(code) else 1, BIG, np.int64); ft[code[mask]] = t[mask]
    return mask, ft


def merchant_side(frame, t=None, delay=DELAY):
    """Merchant-side view of every row, from OTHER customers' rows of the same table that are strictly earlier on the
    shared clock. Returns a frame in (customer, event_index) order, aligned with fu.features(frame)."""
    d = order(frame); n = len(d)
    lab = pd.to_numeric(d[Y], errors="coerce"); y = lab.where(lab.isin([0, 1]), 0).astype(int).to_numpy(); f = y == 1
    tt = clock(d) if t is None else np.asarray(t, np.int64); assert n == 0 or (tt.min() >= 0 and tt.max() < BIG)
    m = pd.factorize(d[M].astype(str))[0].astype(np.int64); cu = pd.factorize(d[C])[0].astype(np.int64)
    pm = pd.factorize(m * (cu.max() + 1) + cu)[0].astype(np.int64)
    la = np.log1p(pd.to_numeric(d[A], errors="coerce").astype("float64").clip(lower=0).fillna(0).to_numpy())
    ch = pd.factorize(d["use_chip"].astype(str))[0].astype(np.int64) if "use_chip" in d else np.zeros(n, np.int64)
    ca = pd.factorize(d["category"].astype(str))[0].astype(np.int64)

    def others(mask=None, tq=tt):  # other customers' rows at this row's merchant before tq
        return prior(m, tt, tq, mask) - prior(pm, tt, tq, mask)

    cnt = others(); first_pair, ft_pair = first_time(pm, tt)
    ncust = prior(m, tt, tt, first_pair) - (ft_pair[pm] < tt)
    recent = cnt - others(tq=tt - W7)
    enough = cnt >= MIN_OTHERS
    mean_o = np.where(enough, (prior_sum(m, tt, tt, la) - prior_sum(pm, tt, tt, la)) / np.maximum(cnt, 1), np.nan)

    def share(col):  # share of the other customers' earlier rows at this merchant that carry this row's value of `col`
        k = col.max() + 1; mc = pd.factorize(m * k + col)[0].astype(np.int64); pmc = pd.factorize(pm * k + col)[0].astype(np.int64)
        return np.where(enough, (prior(mc, tt, tt) - prior(pmc, tt, tt)) / np.maximum(cnt, 1), np.nan)

    tq = tt - delay; fr = others(f, tq); cntd = others(None, tq)
    first_fp, ft_fp = first_time(pm, tt, f) if f.any() else (np.zeros(n, bool), np.full(int(pm.max()) + 1 if n else 1, BIG, np.int64))
    fcust = prior(m, tt, tq, first_fp) - (ft_fp[pm] < tq)
    out = pd.DataFrame({C: d[C].to_numpy(), "event_index": d["event_index"].to_numpy(), "y": y, "m": m, "cu": cu, "la": la,
                        "mo_log_cnt": np.log1p(cnt), "mo_log_cust": np.log1p(ncust), "mo_log_recent7": np.log1p(recent),
                        "mo_recent_share": recent / (cnt + 1), "mo_amount_dev": la - mean_o, "mo_chan_share": share(ch), "mo_cat_share": share(ca),
                        "mo_log_fraud": np.log1p(fr), "mo_fraud_rate": fr / (cntd + 1), "mo_log_fraud30": np.log1p(fr - others(f, tq - W30)),
                        "mo_log_fcust": np.log1p(fcust),
                        # not features: undelayed versions for the structure statistics
                        "cnt": cnt, "mean_o": mean_o, "fr_now": others(f), "fr_now30": others(f) - others(f, tt - W30)})
    return out


def structure(ms):
    """Merchant-side structure of one table (statistics only)."""
    f = ms.y.to_numpy() == 1; nm = ~f; en = ms.cnt.to_numpy() >= MIN_OTHERS
    fm = ms[f].groupby("m").cu.nunique(); allm = ms.groupby("m").cu.nunique()
    a = ms[nm & en]
    return dict(rows=int(len(ms)), fraud_rows=int(f.sum()), merchants=int(len(allm)), merchants_shared=float((allm >= 2).mean()),
                rows_with_others=float(en.mean()), fraud_rows_with_others=float(en[f].mean()) if f.any() else np.nan,
                fraud_merchants=int(len(fm)), fraud_merchant_multi=float((fm >= 2).mean()) if len(fm) else np.nan,
                fraud_prior_others=float((ms.fr_now.to_numpy()[f] > 0).mean()) if f.any() else np.nan,
                fraud_prior_others_30d=float((ms.fr_now30.to_numpy()[f] > 0).mean()) if f.any() else np.nan,
                normal_at_fraud_merchant=float((ms.fr_now.to_numpy()[nm] > 0).mean()),
                amount_merchant_corr=float(a.la.rank().corr(a.mean_o.rank())) if len(a) > 2 else np.nan,
                chan_share_normal=float(np.nanmean(ms.mo_chan_share.to_numpy()[nm & en])) if (nm & en).any() else np.nan,
                chan_share_fraud=float(np.nanmean(ms.mo_chan_share.to_numpy()[f & en])) if (f & en).any() else np.nan,
                cat_share_normal=float(np.nanmean(ms.mo_cat_share.to_numpy()[nm & en])) if (nm & en).any() else np.nan)


def build(raw, t=None, delay=DELAY):
    ft = fu.features(raw); ms = merchant_side(raw, t, delay)
    assert len(ft) == len(ms) and (ft.entity_id.to_numpy() == ms[C].to_numpy()).all() and (ft.y.to_numpy() == ms.y.to_numpy()).all()
    return pd.concat([ft, ms[E0 + E1]], axis=1), ms


def score(train, test, cols, top=0.01):
    clf = fu.fit(train, cols, detector="stable"); p = clf.predict_proba(test[cols].to_numpy())[:, 1]; y = test.y.to_numpy()
    return float(average_precision_score(y, p)), float((p >= np.quantile(p, 1 - top))[y == 1].mean())


def true_clock(raw_frame, offsets):
    d = order(raw_frame); return clock(d) + d[C].map(offsets).to_numpy().astype(np.int64)


def toy(seed, customers=30, n=260):
    rng = np.random.default_rng(seed); fr = []
    for c in range(customers):
        y = np.zeros(n, int)
        if c % 2 == 0:
            s = rng.integers(60, 150); y[[s, s + 1, s + 3]] = 1
        m = np.where(y == 1, rng.integers(900, 905, n), rng.integers(0, 12, n) + 20 * (c % 5))
        fr.append(pd.DataFrame({C: c, "event_index": np.arange(n), "gap": rng.exponential(100000, n), M: m.astype(str), A: rng.lognormal(3, 1, n) * (1 + 2 * y),
                                "category": rng.integers(0, 5, n).astype(str), "use_chip": np.where(y == 1, "online", "swipe"), Y: y.astype(str)}))
    return pd.concat(fr, ignore_index=True)


def main():
    smoke = "--smoke" in sys.argv; t0 = time.time()
    if smoke:
        train_raw, dev_raw = toy(1, 90), toy(2, 30); n_dev, n_real, draws = 30, 2, 3; gens = [("RA", 0, 0, None), ("RA", 0, 1, None)]
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        src = dict(train=IBM / "prepared/train.parquet", dev=IBM / "prepared/validation.parquet")
        train_raw = pd.read_parquet(src["train"]); dev_raw = pd.read_parquet(src["dev"]); n_dev, n_real, draws = N_DEV, N_REAL, FLOOR_DRAWS
        assert not set(train_raw[C]) & set(dev_raw[C]) and train_raw[C].nunique() == 1000 and dev_raw[C].nunique() == N_DEV
        gens = []
        for fs, seeds in {20261108: (20261100, 20261101), 20261109: (20261110, 20261111)}.items():
            for gs in (20261011, 20261012):
                gens.append(("ARGN_native", fs, gs, IBM / f"runs/native_{fs}/generated_validation_{gs}.parquet"))
            for gs in seeds:
                gens.append(("RA", fs, gs, SF / f"ibm_normal_impl_v1/runs/RA_{fs}/generated_validation_{gs}.parquet"))
                gens.append(("rtf_table", fs, gs, SF / f"ibm_realtabformer_v1/runs/rtf_table_{fs}/generated_validation_{gs}.parquet"))
    summary = {}
    fu.configure(dev_raw); reg = fu.select_columns(list(fu.ROW) + fu.HISTORY, "all"); sets = dict(reg=reg, e0=reg + E0, e1=reg + E0 + E1)
    test, dev_ms = build(dev_raw); test_d0, _ = build(dev_raw, delay=0)
    tids = np.sort(train_raw[C].unique()); picks = [np.random.default_rng(SEED + 100 + i).choice(tids, size=n_dev, replace=False) for i in range(n_real)]
    # merchant-side structure: real dev, real train subsets of the same size, floor
    summary["dev"] = structure(dev_ms); subs = []
    rng = np.random.default_rng(SEED + 2); fl = []
    for b in range(draws):
        p = rng.permutation(tids); a, c = (structure(merchant_side(train_raw[train_raw[C].isin(p[i * n_dev:(i + 1) * n_dev])])) for i in (0, 1))
        fl.append(dict(draw=b, **{k: abs(a[k] - c[k]) for k in KEYS})); subs.append(a)
    fl = pd.DataFrame(fl); floor = {k: dict(median=float(fl[k].median()), p95=float(fl[k].quantile(.95))) for k in KEYS}; summary["floor_abs_diff"] = floor
    summary["train_subset_mean"] = {k: float(np.nanmean([s[k] for s in subs])) for k in subs[0]}
    print("dev", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary["dev"].items()}), flush=True)
    print("floor", json.dumps(floor), round(time.time() - t0), "s", flush=True)
    # detectors: registered features vs + merchant-side features, always scored on REAL dev
    det = []

    def run(source, fs, gs, raw):
        tr, ms = build(raw)
        if tr.y.sum() < 2:
            return None
        row = dict(source=source, fit=fs, draw=gs, train_rows=len(tr), train_fraud=int(tr.y.sum()))
        for name, cols in sets.items():
            row[f"auprc_{name}"], row[f"recall_top1_{name}"] = score(tr, test, cols)
        tr0, _ = build(raw, delay=0); row["auprc_e1_delay0"], row["recall_top1_e1_delay0"] = score(tr0, test_d0, sets["e1"])
        det.append(row); print("detector", source, fs, gs, {k: round(v, 3) for k, v in row.items() if k.startswith("auprc")}, round(time.time() - t0), "s", flush=True)
        return ms

    for i, pick in enumerate(picks):
        run("real_train_subset", 0, i, train_raw[train_raw[C].isin(pick)])
    grow = []
    for model, fs, gs, path in gens:
        if smoke:
            raw = toy(3 + gs, 30)
        elif not Path(path).exists():
            grow.append(dict(model=model, fit=fs, draw=gs, path=str(path), skipped=True)); continue
        else:
            raw = pd.read_parquet(path)
        ms = run(model, fs, gs, raw)
        if ms is None:
            grow.append(dict(model=model, fit=fs, draw=gs, path=str(path), skipped=True)); continue
        grow.append(dict(model=model, fit=fs, draw=gs, path=str(path), sha256=sha(path) if path else "", skipped=False, **structure(ms)))
    gdf = pd.DataFrame(grow); ok = gdf[~gdf.skipped.astype(bool)]
    num = [c for c in ok.columns if c not in ("model", "fit", "draw", "path", "sha256", "skipped")]
    summary["generated_mean"] = {m: {c: float(s[c].mean()) for c in num} for m, s in ok.groupby("model")}
    summary["generated_minus_dev"] = {m: {k: float((s[k] - summary["dev"][k]).mean()) for k in KEYS} for m, s in ok.groupby("model")}
    # sensitivity (real tables only): the true calendar clock recovered from the raw table, train and validation customers of the window year only
    cal = dict(done=False)
    if not smoke:
        try:
            roles = pd.read_parquet(IBM / "prepared/roles.parquet"); roles = roles[roles.split.isin(["train", "validation"])]
            rawt = pd.read_parquet(IBM / "raw_events.parquet", columns=["user", "year", "timestamp"],
                                   filters=[("year", "==", WINDOW_YEAR), ("user", "in", roles.user.tolist())])
            g = rawt.groupby("user").timestamp.agg(["min", "size"]).join(roles.set_index("user").customer_id)
            n_prep = pd.concat([train_raw, dev_raw]).groupby(C).size()
            assert (g.set_index("customer_id")["size"].reindex(n_prep.index) == n_prep).all(), "row counts differ from the prepared tables"
            off = (g.set_index("customer_id")["min"] - WINDOW_START).astype(np.int64); assert (off >= 0).all()
            cal.update(offset_days_median=float(off.median() / DAY), offset_days_p95=float(off.quantile(.95) / DAY), offset_days_max=float(off.max() / DAY))
            test_c, dev_ms_c = build(dev_raw, t=true_clock(dev_raw, off)); cal["dev_structure"] = {k: structure(dev_ms_c)[k] for k in KEYS + ["fraud_prior_others"]}
            for i, pick in enumerate(picks):
                sub = train_raw[train_raw[C].isin(pick)]; tr, _ = build(sub, t=true_clock(sub, off))
                a, r = score(tr, test_c, sets["e1"]); det[i]["auprc_e1_calendar"], det[i]["recall_top1_e1_calendar"] = a, r
            cal["done"] = True
        except Exception as e:  # the registered judgments do not depend on this block
            cal["error"] = repr(e)
    summary["calendar_clock"] = cal
    det = pd.DataFrame(det); summary["detector_mean"] = {m: {c: float(s[c].mean()) for c in s.columns if c not in ("source", "fit", "draw")} for m, s in det.groupby("source")}
    # pre-registered judgments
    real = det[det.source == "real_train_subset"]; d_real = (real.auprc_e1 - real.auprc_reg).to_numpy()
    ra = det[det.source == "RA"]; d_ra = (ra.auprc_e1 - ra.auprc_reg).to_numpy()
    k1 = bool(d_real.mean() >= K1_GAIN and (d_real > 0).sum() >= (K1_WINS if not smoke else 1))
    k2 = bool(len(d_ra) > 0 and d_real.mean() - d_ra.mean() >= K2_GAP and (d_ra < d_real.mean()).sum() >= (K2_BELOW if not smoke else 1))
    gm = summary["generated_minus_dev"].get("RA", {}); beyond = {k: bool(abs(gm.get(k, np.nan)) > floor[k]["p95"]) for k in KEYS}; k3 = bool(any(beyond.values()))
    overall = "relevant_and_headroom" if (k1 and k2) else "relevant_but_already_carried" if k1 else "not_relevant_to_task"
    summary["judgment"] = dict(K1_merchant_side_raises_real_ceiling=k1, gain_real_mean=float(d_real.mean()), gain_real_draws=[float(x) for x in d_real],
                               gain_real_e0_mean=float((real.auprc_e0 - real.auprc_reg).mean()), K2_adopted_stack_falls_short=k2,
                               gain_RA_mean=float(d_ra.mean()) if len(d_ra) else None, gain_RA_draws=[float(x) for x in d_ra],
                               K3_RA_structure_beyond_floor=beyond, K3=k3, overall=overall)
    print(json.dumps(summary["judgment"], indent=1)); print(det.groupby("source").mean(numeric_only=True).round(4).T.to_string())
    if smoke:
        print("smoke ok", round(time.time() - t0, 1), "s"); return
    pd.DataFrame([dict(table="dev", **summary["dev"]), dict(table="train_subset_mean", **summary["train_subset_mean"])]).to_csv(OUT / "REAL_STRUCTURE.csv", index=False)
    fl.to_csv(OUT / "FLOOR_DRAWS.csv", index=False); gdf.to_csv(OUT / "GENERATIONS.csv", index=False); det.to_csv(OUT / "DETECTORS.csv", index=False)
    json.dump(summary, open(OUT / "SUMMARY.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(sources={k: str(v) for k, v in src.items()}, source_sha256={k: sha(v) for k, v in src.items()}, protocol_sha256=sha(OUT / "PROTOCOL.md"),
                   script_sha256=sha(__file__), fraud_utility_sha256=sha(ROOT / "benchmarks/fraud_utility.py"), seed=SEED, floor_draws=FLOOR_DRAWS, real_draws=N_REAL,
                   delay_days=DELAY // DAY, min_others=MIN_OTHERS, generations=int(len(ok)), skipped=int(len(gdf) - len(ok)), test_read=False,
                   seconds=round(time.time() - t0), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "RUN.json", "w"), indent=1)


if __name__ == "__main__":
    main()
