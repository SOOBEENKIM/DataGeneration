"""aml_screen_v1 (docs/aml_screen_v1/PROTOCOL.md): is the IBM anti-money-laundering table (HI-Small) a dataset on which
the structure of a transaction matters for the detection task? Real table only: no generator, no training of generators,
no sampling, CPU. The last 20 percent of the table in time is the sealed test period: its rows are dropped right after
the timestamps are parsed and nothing is computed on them.
    cd /home/ssd-990/soobeenkim/DataGeneration && OMP_NUM_THREADS=16 ./run python scripts/run_aml_screen.py
    python scripts/run_aml_screen.py --smoke      # random toy table, no data read, nothing written
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import fraud_utility as fu  # noqa: E402  (only the registered `stable` detector settings are used)

RAW = ROOT / "artifacts/aml_world_v1/raw/HI-Small_Trans.csv"; OUT = ROOT / "docs/aml_screen_v1"
HEADER = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
DAY, BIG, MIN_PRIOR, SEEDS, TOP = 86400, 10 ** 10, 3, (20261130, 20261131, 20261132), 0.01
T1, T2, LONG = .60, .80, 20                      # temporal split by row order; an account "has a sequence" from LONG outgoing rows
Q1_SHARE, Q2_GAIN, Q3_RATIO = .50, .03, .50


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cnt(src_code, src_t, q_code, q_t, mask=None):
    """For every query row: number of source rows with the same code (and mask) and time strictly before the query time."""
    comp = src_code.astype(np.int64) * BIG + src_t
    src = np.sort(comp if mask is None else comp[mask]); base = q_code.astype(np.int64) * BIG
    return np.searchsorted(src, base + np.clip(q_t, 0, BIG - 1), "left") - np.searchsorted(src, base, "left")


def tot(src_code, src_t, q_code, q_t, v):
    comp = src_code.astype(np.int64) * BIG + src_t; o = np.argsort(comp, kind="stable"); src = comp[o]
    cs = np.concatenate([[0.0], np.cumsum(v[o])]); base = q_code.astype(np.int64) * BIG
    return cs[np.searchsorted(src, base + np.clip(q_t, 0, BIG - 1), "left")] - cs[np.searchsorted(src, base, "left")]


def first_rows(code, t):
    """Mask of the earliest row of every code (ties: table order) and that time per code."""
    idx = np.arange(len(code)); o = idx[np.lexsort((idx, t, code))]; keep = np.ones(len(o), bool); keep[1:] = code[o][1:] != code[o][:-1]
    mask = np.zeros(len(code), bool); mask[o[keep]] = True; ft = np.full(int(code.max()) + 1, BIG, np.int64); ft[code[mask]] = t[mask]
    return mask, ft


def load(path):
    d = pd.read_csv(path, dtype=str); assert list(d.columns) == HEADER, f"unexpected header {list(d.columns)}"
    ts = pd.to_datetime(d["Timestamp"], format="%Y/%m/%d %H:%M"); d["t"] = ((ts - ts.min()) // pd.Timedelta("1s")).astype(np.int64)
    d["hour"] = ts.dt.hour.astype(float); d["dow"] = ts.dt.dayofweek.astype(float)
    return d.sort_values("t", kind="stable").reset_index(drop=True)


def table(d):
    """Feature views of every row, from rows strictly earlier in time. Returns the frame and the column lists."""
    n = len(d); t = d.t.to_numpy(); y = pd.to_numeric(d["Is Laundering"]).astype(int).to_numpy(); L = y == 1
    snd = d["From Bank"] + "_" + d["Account"]; rcv = d["To Bank"] + "_" + d["Account.1"]
    acc = pd.factorize(pd.concat([snd, rcv], ignore_index=True))[0].astype(np.int64); s, r = acc[:n], acc[n:]; A = int(acc.max()) + 1
    pk = np.unique(np.concatenate([s * A + r, r * A + s]), return_inverse=True)[1].astype(np.int64); p, prev = pk[:n], pk[n:]  # pair (s -> r) and its reverse
    la = np.log1p(pd.to_numeric(d["Amount Paid"]).clip(lower=0).to_numpy(dtype=float)); lr = np.log1p(pd.to_numeric(d["Amount Received"]).clip(lower=0).to_numpy(dtype=float))
    fmt = pd.factorize(d["Payment Format"])[0].astype(np.int64); cur = d["Payment Currency"]
    f = pd.DataFrame({"y": y, "t": t, "s": s})
    # v0: the row itself
    f["la_paid"] = la; f["la_recv"] = lr; f["cur_mismatch"] = (d["Payment Currency"] != d["Receiving Currency"]).astype(int).to_numpy()
    f["same_bank"] = (d["From Bank"] == d["To Bank"]).astype(int).to_numpy(); f["self_tx"] = (s == r).astype(int); f["hour"] = d.hour.to_numpy(); f["dow"] = d.dow.to_numpy()
    row = ["la_paid", "la_recv", "cur_mismatch", "same_bank", "self_tx", "hour", "dow"]; groups = {c: [c] for c in row}
    for name, col, k in (("fmt", d["Payment Format"], 12), ("cur", cur, 15)):
        cols = []
        for v in col.value_counts().index[:k]:
            c = f"{name}_{v}".replace(" ", "_"); f[c] = (col == v).astype(int).to_numpy(); cols.append(c)
        row += cols; groups[name] = cols
    # v1: the sender's own earlier outgoing rows
    sc = cnt(s, t, s, t); f["s_log_cnt"] = np.log1p(sc); f["s_log_recent"] = np.log1p(sc - cnt(s, t, s, t - DAY))
    last = pd.Series(t).groupby(s).shift().to_numpy(); f["s_log_gap"] = np.log1p(np.where(np.isnan(last), np.nan, t - np.nan_to_num(last)))
    f["s_amount_dev"] = la - np.where(sc >= MIN_PRIOR, tot(s, t, s, t, la) / np.maximum(sc, 1), np.nan)
    pc = cnt(p, t, p, t); f["s_log_pair"] = np.log1p(pc); fp, ftp = first_rows(p, t); f["s_log_nrecv"] = np.log1p(cnt(s, t, s, t, fp) - (ftp[p] < t))
    sf = pd.factorize(s * (fmt.max() + 1) + fmt)[0].astype(np.int64); f["s_fmt_share"] = np.where(sc >= MIN_PRIOR, cnt(sf, t, sf, t) / np.maximum(sc, 1), np.nan)
    send = ["s_log_cnt", "s_log_recent", "s_log_gap", "s_amount_dev", "s_log_pair", "s_log_nrecv", "s_fmt_share"]
    # v2: the other side - what other senders did to this receiver, what this receiver does itself, what the sender received
    rin = cnt(r, t, r, t) - pc; f["r_log_in"] = np.log1p(rin); f["r_log_nsend"] = np.log1p(cnt(r, t, r, t, fp) - (ftp[p] < t))
    f["r_log_in_recent"] = np.log1p(rin - (cnt(r, t, r, t - DAY) - cnt(p, t, p, t - DAY)))
    f["r_amount_dev"] = la - np.where(rin >= MIN_PRIOR, (tot(r, t, r, t, la) - tot(p, t, p, t, la)) / np.maximum(rin, 1), np.nan)
    rf = pd.factorize(r * (fmt.max() + 1) + fmt)[0].astype(np.int64); pf = pd.factorize(p * (fmt.max() + 1) + fmt)[0].astype(np.int64)
    f["r_fmt_share"] = np.where(rin >= MIN_PRIOR, (cnt(rf, t, rf, t) - cnt(pf, t, pf, t)) / np.maximum(rin, 1), np.nan)
    ro = cnt(s, t, r, t); f["r_log_out"] = np.log1p(ro); f["r_log_out_recent"] = np.log1p(ro - cnt(s, t, r, t - DAY))   # the receiver as a sender
    f["recip"] = np.log1p(cnt(p, t, prev, t))                                                                       # the receiver paid this sender before
    si = cnt(r, t, s, t); f["s_log_in"] = np.log1p(si); f["s_log_in_recent"] = np.log1p(si - cnt(r, t, s, t - DAY))  # the sender as a receiver
    other = ["r_log_in", "r_log_nsend", "r_log_in_recent", "r_amount_dev", "r_fmt_share", "r_log_out", "r_log_out_recent", "recip", "s_log_in", "s_log_in_recent"]
    # v3: labels of earlier rows, at least one day old
    tq = t - DAY; rl = cnt(r, t, r, tq, L) - cnt(p, t, p, tq, L); f["r_log_laund"] = np.log1p(rl)
    f["r_laund_rate"] = rl / (cnt(r, t, r, tq) - cnt(p, t, p, tq) + 1); f["s_log_laund_in"] = np.log1p(cnt(r, t, s, tq, L)); f["s_log_laund_out"] = np.log1p(cnt(s, t, s, tq, L))
    risk = ["r_log_laund", "r_laund_rate", "s_log_laund_in", "s_log_laund_out"]
    for c in send + other:
        groups[c] = [c]
    return f, dict(v0=row, v1=row + send, v2=row + send + other, v3=row + send + other + risk), groups


def fit_score(tr, te, cols, seed):
    clf = HistGradientBoostingClassifier(random_state=seed, **fu.DETECTORS["stable"]); clf.fit(tr[cols].to_numpy(dtype=float), tr.y.to_numpy())
    p = clf.predict_proba(te[cols].to_numpy(dtype=float))[:, 1]; y = te.y.to_numpy()
    return float(average_precision_score(y, p)), float((p >= np.quantile(p, 1 - TOP))[y == 1].mean())


def toy(seed=0, n=60000, accounts=1500):
    rng = np.random.default_rng(seed); t = np.sort(rng.integers(0, 10 * 1440, n)); s = rng.zipf(1.6, n) % accounts; r = rng.integers(0, accounts, n)
    y = np.zeros(n, int); hub = rng.choice(accounts, 15, replace=False); k = rng.choice(n, 400, replace=False); r[k] = rng.choice(hub, 400); y[k] = (rng.random(400) < .6).astype(int)
    amt = rng.lognormal(6, 2, n) * (1 + y); ts = pd.Timestamp("2022-09-01") + pd.to_timedelta(t, unit="m")
    return pd.DataFrame({"Timestamp": ts.strftime("%Y/%m/%d %H:%M"), "From Bank": (s % 30).astype(str), "Account": [f"A{x}" for x in s], "To Bank": (r % 30).astype(str), "Account.1": [f"A{x}" for x in r],
                         "Amount Received": amt.round(2).astype(str), "Receiving Currency": "US Dollar", "Amount Paid": amt.round(2).astype(str), "Payment Currency": "US Dollar",
                         "Payment Format": rng.choice(["ACH", "Cheque", "Wire", "Cash"], n), "Is Laundering": y.astype(str)})[HEADER]


def main():
    smoke = "--smoke" in sys.argv; t0 = time.time()
    if smoke:
        tmp = ROOT / "artifacts"; d = toy(); d["t"] = ((pd.to_datetime(d["Timestamp"], format="%Y/%m/%d %H:%M") - pd.Timestamp("2022-09-01")) // pd.Timedelta("1s")).astype(np.int64)
        ts = pd.to_datetime(d["Timestamp"], format="%Y/%m/%d %H:%M"); d["hour"] = ts.dt.hour.astype(float); d["dow"] = ts.dt.dayofweek.astype(float); seeds = SEEDS[:1]
    else:
        OUT.mkdir(parents=True, exist_ok=True); d = load(RAW); seeds = SEEDS
    n_all = len(d); c1, c2 = d.t.iloc[int(T1 * n_all)], d.t.iloc[int(T2 * n_all)]
    d = d[d.t < c2].reset_index(drop=True)             # the sealed test period is dropped here and never used
    f, views, groups = table(d); tr = f[f.t < c1]; dev = f[f.t >= c1]
    # A1: does a per-account sequence frame stand?
    per = f.groupby("s").size(); long_acc = per.index[per >= LONG]; in_long = f.s.isin(long_acc).to_numpy(); yv = f.y.to_numpy() == 1
    facts = dict(rows_total=int(n_all), rows_used=int(len(f)), rows_train=int(len(tr)), rows_dev=int(len(dev)), days_used=float(f.t.max() / DAY), sender_accounts=int(per.size),
                 laundering_train=int(tr.y.sum()), laundering_dev=int(dev.y.sum()), laundering_rate_used=float(f.y.mean()),
                 rows_per_sender={q: float(per.quantile(v)) for q, v in (("median", .5), ("p90", .9), ("p99", .99), ("max", 1.0))},
                 senders_with_long_sequence=float((per >= LONG).mean()), rows_in_long_sequences=float(in_long.mean()), laundering_rows_in_long_sequences=float(in_long[yv].mean()),
                 laundering_senders=int(f.s[yv].nunique()), laundering_rows_per_laundering_sender_median=float(f[yv].groupby("s").size().median()))
    print(json.dumps(facts, indent=1), flush=True)
    # A2: what each view of a transaction is worth for the task
    det = []
    for name, cols in views.items():
        for sd in seeds:
            a, r = fit_score(tr, dev, cols, sd); det.append(dict(view=name, seed=sd, features=len(cols), auprc=a, recall_top1=r))
            print("view", name, sd, round(a, 4), round(r, 4), round(time.time() - t0), "s", flush=True)
    det = pd.DataFrame(det); vm = det.groupby("view").auprc.mean()
    # A3: is one feature the whole story?
    single = []
    for gname, cols in groups.items():
        a, r = fit_score(tr, dev, cols, seeds[0]); single.append(dict(feature=gname, auprc=a, recall_top1=r))
    single = pd.DataFrame(single).sort_values("auprc", ascending=False); print(single.head(8).round(4).to_string(), flush=True)
    q1 = bool(facts["rows_in_long_sequences"] >= Q1_SHARE and facts["laundering_rows_in_long_sequences"] >= Q1_SHARE)
    q2 = bool(vm["v2"] - vm["v1"] >= Q2_GAIN); q3 = bool(single.auprc.max() <= Q3_RATIO * vm["v2"])
    summary = dict(facts=facts, view_auprc_mean={k: float(v) for k, v in vm.items()}, view_recall_top1_mean={k: float(v) for k, v in det.groupby("view").recall_top1.mean().items()},
                   gain_v1_over_v0=float(vm["v1"] - vm["v0"]), gain_v2_over_v1=float(vm["v2"] - vm["v1"]), gain_v3_over_v2=float(vm["v3"] - vm["v2"]),
                   best_single_feature=dict(feature=str(single.feature.iloc[0]), auprc=float(single.auprc.iloc[0]), share_of_v2=float(single.auprc.iloc[0] / vm["v2"])),
                   judgment=dict(Q1_sequence_frame_stands=q1, Q2_other_side_matters=q2, Q3_not_one_feature=q3, overall="pass" if (q1 and q2 and q3) else "fail"))
    print(json.dumps(summary["judgment"], indent=1), json.dumps({k: round(v, 4) for k, v in summary["view_auprc_mean"].items()}))
    if smoke:
        print("smoke ok", round(time.time() - t0, 1), "s"); return
    det.to_csv(OUT / "VIEWS.csv", index=False); single.to_csv(OUT / "SINGLE_FEATURE.csv", index=False); json.dump(summary, open(OUT / "SUMMARY.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(source=str(RAW), source_sha256=sha(RAW), source_bytes=RAW.stat().st_size, protocol_sha256=sha(OUT / "PROTOCOL.md"), script_sha256=sha(__file__),
                   fraud_utility_sha256=sha(ROOT / "benchmarks/fraud_utility.py"), seeds=list(SEEDS), split=[T1, T2], test_period_used=False, seconds=round(time.time() - t0),
                   created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "RUN.json", "w"), indent=1)


if __name__ == "__main__":
    main()
