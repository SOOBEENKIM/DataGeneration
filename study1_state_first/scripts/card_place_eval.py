"""card_place_v1, step 3 (PROTOCOL.md sections 10-11): the amount stage and the registered evaluation on the task table with card and place.

    python -I study1_state_first/scripts/card_place_eval.py prepare_dev          # writes the development table with the two columns (preparation only; nothing about it is printed but row counts)
    python -I ... decode --seed 20261108 [--arms B L]                            # amount stage of the adopted stack for normal rows (as argn_year_generate.py), card and place carried over
    python -I ... evaluate --seed 20261108 [--arms BA LA]                        # THE evaluation: detector `stable` trained on a generated table, scored on the development customers
    python -I ... real                                                           # reference: the same detector trained on the real train table
    python -I ... summary
Feature sets (fixed in the protocol before any generated table was scored):
  old   = the registered features (benchmarks/fraud_utility.py: ROW + HISTORY)
  v2    = old + place (4) + card (5)            <- the judged one
The development table is read only by `prepare_dev` (to write it), `evaluate` and `real`. No test file is read.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import win_engine_shim  # noqa: E402
win_engine_shim.apply()
import argn_year as ay  # noqa: E402
from argn_year import ROOT  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import card_place_stack as cs  # noqa: E402

OUT = cs.OUT; REPORTS = ROOT / "study1_state_first/card_place_v1/reports"; DEV = OUT / "task/prepared/validation.parquet"; TRAIN = OUT / "task/prepared/train.parquet"; ONLINE = "Online Transaction"
PLACE_F = ["away", "same_state_prev", "same_state_5", "away_5"]; CARD_F = ["seen_merchant_card", "same_card_prev", "card_share_past", "rows_since_card", "same_card_5"]
DECODED = {"BA": "B", "LA": "L", "LpA": "Lp", "LfA": "Lf"}; FITS = cs.FITS


def seeds_of(fs):
    i = FITS.index(fs); return [20261100 + 10 * i + j for j in range(4)] + [20261200 + 100 * i + j for j in range(8)]      # the 12 seeds per fit of the registered development evaluation


def cmd_prepare_dev(a):
    """The development customers of 2013 with the two columns, row for row the registered development table. Rows of other customers and years are discarded while reading."""
    raw = ROOT / "artifacts/ibm_tabformer_v1/raw_local/extracted/card_transaction.v1.csv"; roles = pd.read_parquet(ROOT / "artifacts/ibm_tabformer_v1/prepared/roles.parquet"); dv = roles[roles.split.eq("validation")]; users = set(dv.user.tolist()); parts = []
    for ch in pd.read_csv(raw, chunksize=2_000_000, dtype=str):
        ch = ch[ch["Year"].eq("2013")]; ch = ch[ch["User"].astype(int).isin(users)]
        if len(ch):
            parts.append(ch)
    d = pd.concat(parts, ignore_index=True); d.columns = ["user", "card", "year", "month", "day", "time", "amount", "use_chip", "merchant", "city", "state", "zip", "mcc", "errors", "is_fraud"]; d["user"] = d.user.astype(int)
    d["timestamp"] = pd.to_datetime(d.year + "-" + d.month.str.zfill(2) + "-" + d.day.str.zfill(2) + " " + d.time).astype("int64") // 10**9
    d = d.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True); d["event_index"] = d.groupby("user", sort=False).cumcount(); d = d.merge(dv[["user", "customer_id"]], on="user", validate="many_to_one").rename(columns={"customer_id": "entity_id"})
    old = pd.read_parquet(ROOT / "artifacts/ibm_tabformer_v1/prepared/validation.parquet")
    m = old.merge(d[["entity_id", "event_index", "card", "state", "mcc", "use_chip", "is_fraud"]], on=["entity_id", "event_index"], how="left", suffixes=("", "_raw"), validate="one_to_one")
    assert m.card.notna().all() and (m.category.astype(str) == m.mcc.astype(str)).all() and (m.use_chip.astype(str) == m.use_chip_raw.astype(str)).all()
    assert (pd.to_numeric(m.event_is_fraud, errors="coerce").fillna(0).astype(int) == m.is_fraud.eq("Yes").astype(int)).all()
    on = m.use_chip.astype(str).eq(ONLINE); assert m.state[~on].notna().all() and m.state[on].isna().all()
    m["place"] = m.state.where(~on, "ONLINE").astype(str); m["card"] = m.card.astype(int).astype(str)
    from card_place_run import CORE2
    m[["entity_id", "event_index", *CORE2]].to_parquet(DEV, index=False)
    rep = dict(development_customers=int(m.entity_id.nunique()), development_events=int(len(m)), same_rows_and_order_as_the_registered_development_table=True, sha256=ay.digest(DEV), statistics_computed="none")
    ay.write(REPORTS / "PREPARE_DEV.json", rep); print(json.dumps(rep))


def table_path(arm, fs, gs):
    return OUT / "stack/gen" / f"{arm}_{fs}" / f"generated_validation_{gs}.parquet"


def cmd_decode(a):
    from sim_normal_rows import base_frame, finish
    from sim_normal_rows_v2 import apply_amt3
    L = cs.Layout(); rd = lambda q: json.loads(Path(q).read_text()); T = rd(L.parts / "tables_v2.json"); T["map"] = rd(L.parts / "tables_v3.json"); fs = a.seed; res = []
    for name in (a.arms or ["B", "L"]):
        dec = {v: k for k, v in DECODED.items()}[name]
        for gs in (a.gens or seeds_of(fs)):
            src, dest = table_path(name, fs, gs), table_path(dec, fs, gs)
            if dest.exists() or not src.exists():
                continue
            raw = pd.read_parquet(src); ref = raw.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); OLD_COLS = ["entity_id", "event_index", "gap", "receiver_or_mark", "amount_or_numeric_value", "category", "use_chip", "event_is_fraud"]
            dd, used = apply_amt3(base_frame(raw[OLD_COLS]), T, np.random.default_rng([20261115, fs, gs])); out = finish(dd, ref[OLD_COLS])
            out = out.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); assert (out.entity_id.to_numpy() == ref.entity_id.to_numpy()).all() and (out.event_index.to_numpy() == ref.event_index.to_numpy()).all()
            fr = pd.to_numeric(ref.event_is_fraud, errors="coerce").eq(1).to_numpy()
            for col in ("receiver_or_mark", "category", "use_chip", "event_is_fraud"):
                assert (out[col].astype(str).to_numpy() == ref[col].astype(str).to_numpy()).all(), f"{col} changed"
            assert np.allclose(pd.to_numeric(out.loc[fr, "amount_or_numeric_value"]).to_numpy(dtype=float), pd.to_numeric(ref.loc[fr, "amount_or_numeric_value"]).to_numpy(dtype=float), equal_nan=True), "fraud amounts changed"
            out["card"] = ref.card.to_numpy(); out["place"] = ref.place.to_numpy(); dest.parent.mkdir(parents=True, exist_ok=True); out.to_parquet(dest, index=False)
            res.append(dict(arm=dec, fit_seed=fs, generation_seed=gs, events=int(len(out)), frauds=int(fr.sum()), decode=used)); print("DECODED", dec, fs, gs, flush=True)
    ay.write(REPORTS / f"DECODE_{a.tag + '_' if a.tag else ''}{fs}.json", res)


def feats_v2(frame):
    """The registered features plus the place and card features. `home` = the customer's most frequent place among the card-present rows of the table itself."""
    import benchmarks.fraud_utility as fu
    f = fu.features(frame); g = f.entity_id; pres = ~f.use_chip.astype(str).eq(ONLINE); st = f.place.astype(str).where(pres)
    home = st.groupby(g).agg(lambda x: x.value_counts().index[0] if x.notna().any() else None); f["away"] = (pres & st.ne(g.map(home))).astype(int)
    ps = st.groupby(g).ffill().groupby(g).shift(); f["same_state_prev"] = (pres & st.eq(ps)).astype(int)
    pp = f[pres]; gp = pp.entity_id; sp = st[pres]; cnt = pd.Series(0.0, index=pp.index); aw = pd.Series(0.0, index=pp.index)
    for k in range(1, 6):
        cnt += sp.groupby(gp).shift(k).eq(sp).astype(float); aw += pp.away.groupby(gp).shift(k).fillna(0)
    f["same_state_5"] = cnt.reindex(f.index).fillna(-1); f["away_5"] = aw.reindex(f.index).fillna(-1); card = f.card.astype(str)
    f["seen_merchant_card"] = f.assign(card=card).duplicated(["entity_id", "card", "receiver_or_mark"]).astype(int); f["same_card_prev"] = card.eq(card.groupby(g).shift()).astype(int)
    n_card = f.assign(card=card).groupby(["entity_id", "card"]).cumcount(); f["card_share_past"] = (n_card / f.event_index.clip(lower=1)).clip(upper=1)
    last = f.assign(card=card).groupby(["entity_id", "card"]).event_index.shift(); f["rows_since_card"] = np.log1p((f.event_index - last).fillna(2000)); sc5 = pd.Series(0.0, index=f.index)
    for k in range(1, 6):
        sc5 += card.groupby(g).shift(k).eq(card).astype(float)
    f["same_card_5"] = sc5
    return f


_TEST = None; _SETS = None


def _init(threads):
    global _TEST, _SETS
    from threadpoolctl import threadpool_limits
    import benchmarks.fraud_utility as fu
    threadpool_limits(threads); dev = pd.read_parquet(DEV); fu.configure(dev); _TEST = feats_v2(dev); base = fu.select_columns(list(fu.ROW) + fu.HISTORY)
    _SETS = {"old": base, "v2": base + PLACE_F + CARD_F, "place": base + PLACE_F, "card": base + CARD_F}


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.metrics import average_precision_score, roc_auc_score
    arm, fs, gs, src = job; t0 = time.time(); tr = feats_v2(pd.read_parquet(src)); t = _TEST; y = t.y.to_numpy(); out = dict(arm=arm, fit_seed=fs, generation_seed=gs, train_events=int(len(tr)), train_fraud=int(tr.y.sum()))
    online = t[f"chan_{ONLINE}"].to_numpy() == 1; k = int(round(.01 * len(t)))
    for name, cols in _SETS.items():
        clf = fu.fit(tr, cols, detector="stable"); p = clf.predict_proba(t[cols].to_numpy())[:, 1]; out[f"{name}_auprc"] = float(average_precision_score(y, p)); out[f"{name}_auroc"] = float(roc_auc_score(y, p))
        if name in ("old", "v2"):
            for kk, v in fu.episode_metrics(t, p).items():
                out[f"{name}_{kk}"] = v
            al = np.zeros(len(t), bool); al[np.argsort(-p, kind="stable")[:k]] = True; yb = y.astype(bool); out[f"{name}_caught_online"] = float(al[yb & online].mean()); out[f"{name}_caught_card_present"] = float(al[yb & ~online].mean())
    out["seconds"] = round(time.time() - t0, 1); return out


def cmd_evaluate(a):
    from concurrent.futures import ProcessPoolExecutor
    fs = a.seed; jobs = [(arm, fs, gs, str(table_path(arm, fs, gs))) for gs in (a.gens or seeds_of(fs)) for arm in (a.arms or ["BA", "LA"]) if table_path(arm, fs, gs).exists()]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(a.threads,)) as pool:
        rows = list(pool.map(_score, jobs))
    t = pd.DataFrame(rows); t.to_csv(REPORTS / f"UTILITY_{a.tag + '_' if a.tag else ''}{fs}.csv", index=False); print(t.groupby("arm")[["v2_auprc", "old_auprc", "place_auprc", "card_auprc"]].agg(["mean", "std", "size"]).round(4).to_string())


def cmd_real(a):
    _init(a.threads); r = _score(("real_train", 0, 0, str(TRAIN))); ay.write(REPORTS / "UTILITY_REAL.json", r); print(json.dumps(r, indent=1))


def cmd_summary(a):
    from scipy import stats as ss
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_2*.csv")) + (sorted(REPORTS.glob(f"UTILITY_{a.tag}_2*.csv")) if a.tag else [])], ignore_index=True)

    def contrast(d):
        d = np.asarray(d.dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
        return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))
    num = [c for c in t.columns if c not in ("arm", "fit_seed", "generation_seed", "seconds")]; res = dict(arms=t.groupby("arm")[num].mean().to_dict(orient="index"), tables=t.groupby("arm").size().to_dict(), contrasts={})
    real = REPORTS / "UTILITY_REAL.json"
    if real.exists():
        res["real_train"] = json.loads(real.read_text())
    arms = sorted(t.arm.unique())
    for x in arms:
        if x == "BA":
            continue
        for metric in ("v2_auprc", "old_auprc", "place_auprc", "card_auprc", "v2_caught_card_present", "v2_caught_online"):
            w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values=metric)
            if "BA" in w and x in w:
                res["contrasts"][f"{x}-BA:{metric}"] = dict(all=contrast(w[x] - w["BA"]), by_fit={str(fs): contrast((w[x] - w["BA"])[w.index.get_level_values(0) == fs]) for fs in sorted(set(w.index.get_level_values(0)))})
    c = res["contrasts"].get("LA-BA:v2_auprc", {}).get("all")
    if c and c["n"] == 24:
        res["verdict"] = "works" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "no gain" if c["ci95"][1] < .02 else "not decided"
    ay.write(REPORTS / (f"SUMMARY_{a.tag}.json" if a.tag else "SUMMARY.json"), res); print(json.dumps({k: res[k] for k in ("tables", "contrasts", "verdict") if k in res}, indent=1)); print(pd.DataFrame(res["arms"]).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare_dev", "decode", "evaluate", "real", "summary"]); ap.add_argument("--seed", type=int, default=FITS[0]); ap.add_argument("--gens", nargs="*", type=int)
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--tag", default=""); a = ap.parse_args()
    {"prepare_dev": cmd_prepare_dev, "decode": cmd_decode, "evaluate": cmd_evaluate, "real": cmd_real, "summary": cmd_summary}[a.command](a)
