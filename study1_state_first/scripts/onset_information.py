"""onset_information_v1: is there information about fraud onset that the count table cannot see?

Diagnostic measurement only (no generator change, training, generation or utility evaluation). CPU.
Protocol: study1_state_first/onset_information_v1/PROTOCOL.md (registered before any result).
Only rows of the 1,000 train customers are kept; development / test rows are dropped while loading.

    python -I study1_state_first/scripts/onset_information.py --raw <card_transaction.v1.csv>
    python -I study1_state_first/scripts/onset_information.py --selftest <dir>     # synthetic fixture, checks skipped
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/ibm_tabformer_v1.json").read_text())
OUT = ROOT / "study1_state_first/onset_information_v1/reports"
RAW_SHA = "68c438319cf27614d5564b7b520814036f0d7e087b3a17d8c15081848e0f02de"
EXPECT_2013 = dict(customers=1000, frauds=1303, fraud_customers=116)
YEARS = [2013, 2010, 2011, 2012]
A_SEEDS = [20261130, 20261131, 20261132, 20261133, 20261134]
B_SEEDS = [20261130, 20261131, 20261132]
A_NULL, B_NULL = 200, 20
STATIC = ["first_year", "cards_before", "events_per_year_before", "home_state"]
B0 = ["ever", "n_frauds", "since_last", "position"]
B2_NEW = ["prev_gap", "prev_amount", "prev_category", "prev_channel", "prev_hour", "prev_dow", "prev_elapsed_days",
          "prev_merchant_new", "amount_mean5", "gap_mean5", "online_share10", "new_merchant_share10", "count_24h",
          "merchants_so_far", "prev_amount_vs_usual"]
B3_NEW = ["cur_gap", "cur_hour", "cur_dow", "cur_elapsed_days"]
CATS = {"home_state", "prev_category", "prev_channel"}
COLS = ["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip", "Merchant Name", "Merchant State", "MCC", "Is Fraud?"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def model(seed):
    return dict(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=50, l2_regularization=1.0, early_stopping=False, random_state=seed)


def fit_predict(Xtr, ytr, Xte, cat_idx, seed, weight=None):
    clf = HistGradientBoostingClassifier(categorical_features=cat_idx or None, **model(seed))
    clf.fit(Xtr, ytr, sample_weight=weight)
    return clf.predict_proba(Xte)[:, 1], clf


# ---------------------------------------------------------------- loading (train customers only)
def load(raw):
    # pass 1: per-customer 2013 event counts over all customers (the same count the preparation step makes)
    n13 = pd.Series(dtype="int64")
    for ch in pd.read_csv(raw, usecols=["User", "Year"], chunksize=2_000_000):
        n13 = n13.add(ch[ch.Year.eq(CFG["window_year"])].groupby("User").size(), fill_value=0)
    n13 = n13.astype(int)
    eligible = np.sort(n13[n13.ge(CFG["min_events_in_window"])].index.to_numpy())
    perm = np.random.default_rng(CFG["split_seed"]).permutation(eligible)
    train_users = set(perm[: CFG["train_customers"]].tolist())
    # pass 2: keep train customers' rows up to the window year; everything else is dropped unread
    parts = []
    for ch in pd.read_csv(raw, usecols=COLS, chunksize=2_000_000, dtype={"Merchant State": "string"}):
        ch = ch[ch.User.isin(train_users) & ch.Year.le(CFG["window_year"])]
        if len(ch):
            parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    d.columns = ["user", "card", "year", "month", "day", "time", "amount", "use_chip", "merchant", "state", "mcc", "is_fraud"]
    hh = d.time.str.slice(0, 2).astype(int); mm = d.time.str.slice(3, 5).astype(int)
    ts = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day, hour=hh, minute=mm))
    d["timestamp"] = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    d["amount"] = d.amount.astype(str).str.replace("$", "", regex=False).astype(float)
    d["is_fraud"] = d.is_fraud.eq("Yes").astype(int)
    d = d.drop(columns=["time", "month", "day"]).sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
    return d, dict(eligible_customers=int(len(eligible)), train_customers=len(train_users), rows_kept=int(len(d)))


def window(d, year):
    """Events of one year for customers with enough events, plus static context from strictly earlier years."""
    win = d[d.year.eq(year)].copy()
    n = win.groupby("user").size()
    keep = n[n.ge(CFG["min_events_in_window"])].index
    win = win[win.user.isin(keep)].sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
    b = d[d.year.lt(year) & d.user.isin(keep)]; g = b.groupby("user")
    ctx = pd.DataFrame(dict(first_year=g.year.min(), cards_before=g.card.nunique(), events_before=g.size(),
                            home_state=g.state.agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "NONE"))).reindex(np.sort(keep.to_numpy()))
    ctx["first_year"] = ctx.first_year.fillna(year).astype(int)
    ctx["cards_before"] = ctx.cards_before.fillna(0).astype(int)
    ctx["events_per_year_before"] = (ctx.events_before.fillna(0) / (year - ctx.first_year).clip(lower=1)).astype(float)
    ctx["home_state"] = ctx.home_state.fillna("NONE").astype(str)
    return win, ctx.drop(columns=["events_before"])


def code(s):
    """Category -> small integer code; codes above 250 are merged (HistGradientBoosting allows 255 categories)."""
    vc = s.astype(str).value_counts()
    m = {k: i for i, k in enumerate(vc.index[:250])}
    return s.astype(str).map(m).fillna(250).astype(float)


# ---------------------------------------------------------------- features
def event_features(win, ctx, year):
    w = win; g = w.groupby("user", sort=False)
    y = w.is_fraud.to_numpy()
    w["position"] = g.cumcount()
    prev_label = g.is_fraud.shift(1).fillna(0).to_numpy()
    cum = g.is_fraud.cumsum().to_numpy() - y                       # frauds strictly before this event
    w["n_frauds"] = cum; w["ever"] = (cum > 0).astype(int)
    last_idx = pd.Series(np.where(y == 1, w.position.to_numpy(), np.nan)).groupby(w.user.to_numpy(), sort=False).ffill()
    last_before = last_idx.groupby(w.user.to_numpy(), sort=False).shift(1)
    w["since_last"] = (w.position.to_numpy() - last_before.to_numpy())    # NaN when no fraud before
    start = (pd.Timestamp(year=year, month=1, day=1) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    gap = g.timestamp.diff()
    w["cur_gap"] = gap; w["cur_hour"] = (w.timestamp % 86400) // 3600
    w["cur_dow"] = ((w.timestamp // 86400) + 4) % 7; w["cur_elapsed_days"] = (w.timestamp - start) / 86400
    amt = np.sign(w.amount) * np.log1p(w.amount.abs())
    seen = w.groupby(["user", "merchant"], sort=False).cumcount().eq(0).astype(int)   # first visit to this merchant in the year
    online = w.use_chip.astype(str).str.contains("Online").astype(int)
    tmp = pd.DataFrame(dict(user=w.user.to_numpy(), gap=gap.to_numpy(), amt=amt.to_numpy(), new=seen.to_numpy(), online=online.to_numpy(),
                            cat=code(w.mcc).to_numpy(), ch=code(w.use_chip).to_numpy(), hour=w.cur_hour.to_numpy(), dow=w.cur_dow.to_numpy(),
                            el=w.cur_elapsed_days.to_numpy(), ts=w.timestamp.to_numpy()))
    tg = tmp.groupby("user", sort=False)
    # running statistics that include the event itself, then shifted by one so that only strictly preceding events are used
    run = pd.DataFrame(dict(
        amount_mean5=tg.amt.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True),
        gap_mean5=tg.gap.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True),
        online_share10=tg.online.rolling(10, min_periods=1).mean().reset_index(level=0, drop=True),
        new_merchant_share10=tg.new.rolling(10, min_periods=1).mean().reset_index(level=0, drop=True),
        merchants_so_far=tg.new.cumsum(),
        usual=tg.amt.expanding().mean().reset_index(level=0, drop=True))).sort_index()
    # events in the 24 hours up to and including each event (two-pointer per customer)
    c24 = np.zeros(len(tmp)); ts = tmp.ts.to_numpy(); bounds = np.flatnonzero(np.r_[True, tmp.user.to_numpy()[1:] != tmp.user.to_numpy()[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = ts[a:b]; c24[a:b] = np.arange(1, b - a + 1) - np.searchsorted(t, t - 86400, side="left")
    run["count_24h"] = c24
    run["prev_amount_vs_usual"] = tmp.amt - run.usual.groupby(tmp.user, sort=False).shift(1)   # this event's amount vs the mean before it
    cur = pd.DataFrame(dict(prev_gap=tmp.gap, prev_amount=tmp.amt, prev_category=tmp.cat, prev_channel=tmp.ch, prev_hour=tmp.hour,
                            prev_dow=tmp.dow, prev_elapsed_days=tmp.el, prev_merchant_new=tmp.new))
    full = pd.concat([cur, run.drop(columns=["usual"])], axis=1)
    shifted = full.groupby(tmp.user, sort=False).shift(1)             # move everything one event back: features of event i-1 and before
    for c in B2_NEW:
        w[c] = shifted[c].to_numpy()
    st = ctx.copy(); st["home_state"] = code(st.home_state)
    w = w.join(st, on="user")
    at_risk = prev_label == 0
    onset = ((y == 1) & at_risk).astype(int)
    X = w.loc[at_risk, B0 + STATIC + B2_NEW + B3_NEW].astype(float).reset_index(drop=True)
    return X, onset[at_risk], w.user.to_numpy()[at_risk]


def customer_features(win, ctx):
    g = win.groupby("user")
    normal = win[win.is_fraud.eq(0)]; gn = normal.groupby("user")
    A = pd.DataFrame(dict(n_events=g.size(), y=g.is_fraud.max()))
    A = A.join(ctx); A["home_state"] = code(A.home_state)
    A["online_share"] = gn.use_chip.agg(lambda s: s.astype(str).str.contains("Online").mean())
    A["n_merchants"] = gn.merchant.nunique(); A["n_categories"] = gn.mcc.nunique()
    A["amount_median"] = gn.amount.median(); A["gap_median"] = gn.timestamp.agg(lambda s: s.diff().median())
    return A.reset_index()


# ---------------------------------------------------------------- measurement A
def run_a(A, year):
    sets = dict(A0=["n_events"], A1=["n_events"] + STATIC, A2=["n_events"] + STATIC + ["online_share", "n_merchants", "n_categories", "amount_median", "gap_median"])
    y = A.y.to_numpy(); rows = []

    def cv(cols, frame, seed):
        X = frame[cols].astype(float).to_numpy(); cat = [i for i, c in enumerate(cols) if c in CATS]; p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            p[te], _ = fit_predict(X[tr], y[tr], X[te], cat, seed)
        return roc_auc_score(y, p), average_precision_score(y, p)

    for seed in A_SEEDS:
        for name, cols in sets.items():
            au, ap = cv(cols, A, seed); rows.append(dict(year=year, model=name, seed=seed, auroc=au, auprc=ap))
    t = pd.DataFrame(rows); m = t.groupby("model")[["auroc", "auprc"]].mean()
    rng = np.random.default_rng(20261130 + year); null = []
    base = {s: cv(sets["A0"], A, s)[0] for s in A_SEEDS[:1]}
    for _ in range(A_NULL):
        S = A.copy(); S[STATIC] = A[STATIC].to_numpy()[rng.permutation(len(A))]
        null.append(cv(sets["A1"], S, A_SEEDS[0])[0] - base[A_SEEDS[0]])
    diff = float(m.loc["A1", "auroc"] - m.loc["A0", "auroc"]); q95 = float(np.quantile(null, .95))
    summ = dict(year=year, customers=int(len(A)), fraud_customers=int(y.sum()), auroc={k: float(v) for k, v in m.auroc.items()}, auprc={k: float(v) for k, v in m.auprc.items()},
                a1_minus_a0_auroc=diff, null_q95=q95, null_mean=float(np.mean(null)), passes=bool(diff >= .05 and diff > q95))
    return t, summ


# ---------------------------------------------------------------- measurement B
def top_share(y, p, frac=.01):
    k = max(1, int(round(frac * len(y)))); idx = np.argpartition(-p, k - 1)[:k]
    return float(y[idx].sum() / max(1, y.sum()))


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def run_b(X, y, users, year, first_only=False):
    sets = dict(B0=B0, B1=B0 + STATIC, B2=B0 + STATIC + B2_NEW, B3=B0 + STATIC + B2_NEW + B3_NEW)
    if first_only:
        keep = X.ever.to_numpy() == 0; X, y, users = X[keep].reset_index(drop=True), y[keep], users[keep]
    rows = []; imp = []

    def cv(cols, frame, seed, want_imp=False):
        M = frame[cols].to_numpy(); cat = [i for i, c in enumerate(cols) if c in CATS]; out = []
        for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(M, y, users)):
            rng = np.random.default_rng(seed * 10 + f)
            neg = tr[y[tr] == 0]; pos = tr[y[tr] == 1]; sub = rng.choice(neg, size=max(1, len(neg) // 10), replace=False)
            idx = np.r_[pos, sub]; wgt = np.r_[np.ones(len(pos)), np.full(len(sub), 10.0)]
            p, clf = fit_predict(M[idx], y[idx], M[te], cat, seed, wgt)
            res = dict(fold=f, onsets=int(y[te].sum()), top1=top_share(y[te], p), auprc=float(average_precision_score(y[te], p)) if y[te].sum() else float("nan"),
                       auroc=float(roc_auc_score(y[te], p)) if 0 < y[te].sum() else float("nan"), logloss=logloss(y[te], p))
            out.append(res)
            if want_imp and y[te].sum():
                for j, c in enumerate(cols):
                    Mp = M[te].copy(); Mp[:, j] = rng.permutation(Mp[:, j])
                    imp.append(dict(year=year, seed=seed, fold=f, feature=c, auprc_drop=res["auprc"] - float(average_precision_score(y[te], clf.predict_proba(Mp)[:, 1]))))
        return out

    for seed in B_SEEDS:
        for name, cols in sets.items():
            for r in cv(cols, X, seed, want_imp=(name == "B2" and not first_only)):
                rows.append(dict(year=year, model=name, seed=seed, first_only=first_only, **r))
    t = pd.DataFrame(rows); m = t.groupby("model")[["top1", "auprc", "auroc", "logloss"]].mean()
    summ = dict(year=year, first_only=first_only, at_risk_events=int(len(y)), onsets=int(y.sum()), customers=int(len(np.unique(users))),
                **{k: {a: float(b) for a, b in m[k].items()} for k in ["top1", "auprc", "auroc", "logloss"]})
    if not first_only:
        per_seed = t.groupby(["seed", "model"]).auroc.mean().unstack("model"); d_seed = (per_seed.B2 - per_seed.B1).tolist()
        diff = summ["auroc"]["B2"] - summ["auroc"]["B1"]
        # null: shuffle the new B2 columns within each customer (keeps "which customer", removes "when")
        rng = np.random.default_rng(20261130 + year); order = np.argsort(users, kind="stable"); null = []
        starts = np.flatnonzero(np.r_[True, users[order][1:] != users[order][:-1], True])
        for _ in range(B_NULL):
            perm = np.arange(len(y))
            for a, b in zip(starts[:-1], starts[1:]):
                perm[order[a:b]] = order[a:b][rng.permutation(b - a)]
            S = X.copy(); S[B2_NEW] = X[B2_NEW].to_numpy()[perm]
            null.append(float(np.nanmean([r["auroc"] for r in cv(sets["B2"], S, B_SEEDS[0])])))
        q95 = float(np.quantile(null, .95)); b2_seed0 = float(per_seed.B2.loc[B_SEEDS[0]])
        summ.update(b2_minus_b1_auroc=float(diff), b2_minus_b1_auroc_by_seed=[float(v) for v in d_seed],
                    b2_auroc_seed0=b2_seed0, shuffled_within_customer_b2_auroc_mean=float(np.mean(null)), shuffled_within_customer_b2_auroc_q95=q95,
                    passes=bool(diff >= .05 and min(d_seed) > 0), timing=bool(b2_seed0 > q95))
    return t, summ, pd.DataFrame(imp)


# ---------------------------------------------------------------- fixture for the self-test
def fixture(path, seed=7):
    rng = np.random.default_rng(seed); rows = []
    for u in range(1400):
        risky = u % 7 == 0
        for yr in range(2009, 2014):
            n = int(rng.integers(40, 90)); t = np.sort(rng.integers(0, 365 * 24 * 60, n)); fraud_left = 0
            for k in range(n):
                day = int(t[k] // 1440); month = min(12, day // 31 + 1); dom = day % 28 + 1; hh, mm = int(t[k] % 1440 // 60), int(t[k] % 60)
                online = rng.random() < (.5 if risky else .2)
                if fraud_left == 0 and rng.random() < (.004 if risky else .0005) * (3 if online else 1):
                    fraud_left = int(rng.integers(1, 4))
                f = fraud_left > 0; fraud_left = max(0, fraud_left - 1)
                rows.append((u, u % 3, yr, month, dom, f"{hh:02d}:{mm:02d}", f"${rng.gamma(2, 30):.2f}", "Online Transaction" if online else "Swipe Transaction",
                             int(rng.integers(0, 60)), ["CA", "NY", "TX"][u % 3], int(5000 + rng.integers(0, 20)), "Yes" if f else "No"))
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw"); ap.add_argument("--selftest"); a = ap.parse_args()
    global A_NULL, B_NULL, YEARS
    t0 = time.time(); out = OUT
    if a.selftest:
        d = Path(a.selftest); d.mkdir(parents=True, exist_ok=True); raw = d / "fixture.csv"; fixture(raw)
        out = d / "reports"; A_NULL, B_NULL, YEARS = 5, 2, [2013, 2012]
        CFG["train_customers"] = 1000
    else:
        raw = Path(a.raw); h = sha(raw)
        if h != RAW_SHA:
            sys.exit(f"STOP: raw sha256 {h} differs from the recorded one")
    out.mkdir(parents=True, exist_ok=True)
    d, info = load(raw); print("loaded", info, round(time.time() - t0), "s", flush=True)
    summary = dict(protocol="study1_state_first/onset_information_v1/PROTOCOL.md", selftest=bool(a.selftest), load=info, years={},
                   rows_of_development_or_test_customers_used=0)
    ta, tb, ti = [], [], []
    for year in YEARS:
        win, ctx = window(d, year)
        stats = dict(customers=int(win.user.nunique()), frauds=int(win.is_fraud.sum()), fraud_customers=int(win[win.is_fraud.eq(1)].user.nunique()))
        if year == 2013 and not a.selftest and stats != EXPECT_2013:
            sys.exit(f"STOP: 2013 train statistics {stats} differ from the recorded {EXPECT_2013}")
        A = customer_features(win, ctx); t, sa = run_a(A, year); ta.append(t); print(year, "A", json.dumps(sa), flush=True)
        X, y, users = event_features(win, ctx, year)
        t, sb, imp = run_b(X, y, users, year); tb.append(t); ti.append(imp); print(year, "B", json.dumps(sb), flush=True)
        t, sf, _ = run_b(X, y, users, year, first_only=True); tb.append(t); print(year, "B first onset", json.dumps(sf), flush=True)
        summary["years"][str(year)] = dict(window=stats, A=sa, B=sb, B_first_onset_only=sf)
        (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    rep = [y for y in YEARS if y != 2013]
    summary["judgement"] = dict(
        customer_information=bool(summary["years"]["2013"]["A"]["passes"] and sum(summary["years"][str(y)]["A"]["passes"] for y in rep) >= min(2, len(rep))),
        preceding_context=bool(summary["years"]["2013"]["B"]["passes"] and sum(summary["years"][str(y)]["B"]["passes"] for y in rep) >= min(2, len(rep))),
        preceding_context_tells_when=bool(summary["years"]["2013"]["B"]["timing"] and sum(summary["years"][str(y)]["B"]["timing"] for y in rep) >= min(2, len(rep))))
    summary["seconds"] = round(time.time() - t0)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    pd.concat(ta).to_csv(out / "A_customer.csv", index=False); pd.concat(tb).to_csv(out / "B_event.csv", index=False)
    imp = pd.concat(ti)
    if len(imp):
        imp.groupby(["year", "feature"]).auprc_drop.mean().reset_index().sort_values(["year", "auprc_drop"], ascending=[True, False]).to_csv(out / "B2_importance.csv", index=False)
    print(json.dumps(summary["judgement"]), summary["seconds"], "s")


if __name__ == "__main__":
    main()
