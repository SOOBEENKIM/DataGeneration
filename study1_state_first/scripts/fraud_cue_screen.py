"""fraud_cue_screen_v1: a short screen before any model change (study1_state_first/fraud_cue_screen_v1/PROTOCOL.md).
Real train table and existing generated tables only; the development and test tables are not opened; nothing is trained
except the registered detector; no backbone output is regenerated.

On the tables of arms RA and GA of explore_state_v1 two redraws are applied, both from the EVEN half of the real train customers:
  F  fraud rows: the category is redrawn from the real fraud rows of the same channel; the gap is redrawn as (the median log gap
     of the customer's normal rows) + (the log gap of a real fraud row minus the median of its own customer), from real fraud rows
     of the same channel and the same row kind (first fraud row after a normal row / fraud row after a fraud row).
  N  normal rows at a first-visit merchant (not the first row of a customer): the gap is redrawn the same way from real normal
     first-visit rows of the same channel and the same state of the label rule.
The registered detector ("stable", history features) is trained on each table and scores the ODD half of the real train customers
(the harness of explore_state_errors.py). The AUPRC here is not the registered utility.

    python -I study1_state_first/scripts/fraud_cue_screen.py --seeds 6
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))

NATIVE = ROOT / "artifacts/ibm_tabformer_v1"; RUNS = ROOT / "artifacts/study1/explore_state_v1/runs"; REPORTS = ROOT / "study1_state_first/fraud_cue_screen_v1/reports"
ARMS = (("RA", ""), ("GA", ""), ("GA", "F"), ("GA", "N"), ("GA", "FN"), ("RA", "FN"))
ONLINE = "Online Transaction"; TOP = ("5300", "5310", "5411")
_T = None; _COLS = None; _SRC = None


def annotate(frame):
    """Rows in order with: y, online, first visit, label of the previous row, state of the label rule, log gap, median log gap of the normal rows of the customer."""
    import explore_state as es
    d = frame.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
    d["y"] = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int); d["on"] = d.use_chip.astype(str).eq(ONLINE).astype(int)
    d["new"] = (~d.duplicated(["entity_id", "receiver_or_mark"])).astype(int); g = d.groupby("entity_id", sort=False)
    d["prev_y"] = g.y.shift(1).fillna(0).astype(int); d["first_row"] = g.cumcount().eq(0); d["lg"] = np.log1p(pd.to_numeric(d.gap, errors="coerce").clip(lower=0))
    s = np.zeros(len(d), int)
    for _, ix in g.indices.items():
        s[ix] = es.state_labels(d.new.to_numpy()[ix], d.y.to_numpy()[ix])
    d["s"] = s; med = d[d.y.eq(0)].groupby("entity_id").lg.median(); d["med"] = d.entity_id.map(med).fillna(float(d.lg.median())); d["rel"] = d.lg - d.med
    return d


def source(train):
    d = annotate(train[train.entity_id % 2 == 0]); d = d[~d.first_row & d.rel.notna()]; f = d[d.y.eq(1)]; n = d[d.y.eq(0) & d.new.eq(1)]
    return dict(fraud_rel={k: v.rel.to_numpy() for k, v in f.groupby(["on", "prev_y"])}, fraud_cat={k: v.category.astype(str).to_numpy() for k, v in f.groupby("on")},
                normal_rel={k: v.rel.to_numpy() for k, v in n.groupby(["on", "s"])})


def redraw(frame, form, src, seed):
    if not form:
        return frame
    rng = np.random.default_rng(seed); d = annotate(frame); lg = d.lg.to_numpy().copy(); cat = d.category.astype(str).to_numpy().copy(); ok = ~d.first_row.to_numpy()
    if "F" in form or "G" in form:                                    # amendment 1: "G" = the gap part of F alone, "C" = the category part alone (same draws as in F)
        for (on, prev), pool in src["fraud_rel"].items():
            m = (d.y.eq(1) & d.on.eq(on) & d.prev_y.eq(prev)).to_numpy() & ok; draw = d.med.to_numpy()[m] + rng.choice(pool, int(m.sum()))
            lg[m] = draw
    if "F" in form or "C" in form:
        if "C" in form:                                                # keep the random stream where F has it: the gap draws come first
            for (on, prev), pool in src["fraud_rel"].items():
                rng.choice(pool, int(((d.y.eq(1) & d.on.eq(on) & d.prev_y.eq(prev)).to_numpy() & ok).sum()))
        for on, pool in src["fraud_cat"].items():
            m = (d.y.eq(1) & d.on.eq(on)).to_numpy(); cat[m] = rng.choice(pool, int(m.sum()))
    if "N" in form:
        for (on, s), pool in src["normal_rel"].items():
            m = (d.y.eq(0) & d.new.eq(1) & d.on.eq(on) & d.s.eq(s)).to_numpy() & ok
            lg[m] = d.med.to_numpy()[m] + rng.choice(pool, int(m.sum()))
    out = d[list(frame.columns)].copy(); out["gap"] = np.where(np.isnan(lg), np.nan, np.expm1(np.clip(lg, 0, None))); out["category"] = cat
    return out


def _init(threads):
    global _T, _COLS, _SRC
    from threadpoolctl import threadpool_limits
    import benchmarks.fraud_utility as fu
    threadpool_limits(threads); train = pd.read_parquet(NATIVE / "prepared/train.parquet"); fu.configure(train)
    _T = fu.features(train[train.entity_id % 2 == 1]); _COLS = fu.select_columns(list(fu.ROW) + fu.HISTORY); _SRC = source(train)


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.metrics import average_precision_score
    arm, form, fs, gs, src = job; t0 = time.time(); tr = fu.features(redraw(pd.read_parquet(src), form, _SRC, gs + 13))
    clf = fu.fit(tr, _COLS, detector="stable"); t = _T; p = clf.predict_proba(t[_COLS].to_numpy())[:, 1]
    k = int(round(.01 * len(t))); alert = np.zeros(len(t), bool); alert[np.argsort(-p, kind="stable")[:k]] = True
    y = t.y.to_numpy().astype(bool); online = t[f"chan_{ONLINE}"].to_numpy() == 1; new = t.seen_merchant.to_numpy() == 0; fa = alert & ~y
    q = tr[tr.event_index >= 20]; sf = q[q.y.eq(1) & q[f"chan_{ONLINE}"].eq(0)]; nn = q[q.y.eq(0) & q[f"chan_{ONLINE}"].eq(0) & q.seen_merchant.eq(0)]
    return dict(arm=arm + ("+" + form if form else ""), fit_seed=fs, generation_seed=gs, auprc=float(average_precision_score(y, p)), caught=float(alert[y].mean()),
                caught_swipe=float(alert[y & ~online].mean()), caught_online=float(alert[y & online].mean()), false_first_visit=float(new[fa].mean()), false_online=float(online[fa].mean()),
                table_swipe_fraud_gap_vs_median=float(sf.gap_vs_med20.mean()), table_swipe_fraud_top3_categories=float(sf.category.astype(str).isin(TOP).mean()),
                table_normal_first_visit_gap_vs_median=float(nn.gap_vs_med20.mean()), seconds=round(time.time() - t0, 1))


def contrast(d):
    from scipy import stats as ss
    d = np.asarray(d.dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
    return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--check", action="store_true"); ap.add_argument("--amendment1", action="store_true"); a = ap.parse_args()
    jobs = []
    for fs in (20261108, 20261109):
        for arm, form in ((("RA", "C"), ("RA", "G"), ("RA", "F")) if a.amendment1 else ARMS):
            jobs += [(arm, form, fs, int(p.stem.split("_")[-1]), str(p)) for p in sorted((RUNS / f"{arm}_{fs}").glob("generated_validation_*.parquet"))[:a.seeds]]
    if a.check:                                                        # one table per arm: prints only what the redraw did to the table; no detection number is printed or kept
        jobs = [j for j in jobs if j[2] == 20261108][::a.seeds]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(a.threads,)) as ex:
        rows = list(ex.map(_score, jobs))
    t = pd.DataFrame(rows); pd.set_option("display.width", 250)
    if a.check:
        print(t[["arm", "table_swipe_fraud_gap_vs_median", "table_swipe_fraud_top3_categories", "table_normal_first_visit_gap_vs_median"]].round(3).to_string()); return
    if a.amendment1:                                                   # after the registered result was seen: which part of F carries the gain on RA (exploratory)
        t.to_csv(REPORTS / "SCREEN_A1.csv", index=False); t = pd.concat([pd.read_csv(REPORTS / "SCREEN.csv"), t], ignore_index=True)
        w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="auprc"); c = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="caught_swipe")
        pairs = (("RA+C", "RA"), ("RA+G", "RA"), ("RA+F", "RA"), ("RA+FN", "RA+F"))
        res = dict(note="amendment 1, after the registered result was seen; exploratory", auprc={f"{x} - {y}": contrast(w[x] - w[y]) for x, y in pairs}, caught_swipe={f"{x} - {y}": contrast(c[x] - c[y]) for x, y in pairs},
                   means=t.groupby("arm")[["auprc", "caught_swipe", "caught_online"]].mean().to_dict())
        (REPORTS / "SUMMARY_A1.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: {q: [round(v["mean"], 4), round(v["se"], 4), [round(x, 4) for x in v["ci95"]]] for q, v in res[k].items()} for k in ("auprc", "caught_swipe")}, indent=1)); return
    REPORTS.mkdir(parents=True, exist_ok=True); t.to_csv(REPORTS / "SCREEN.csv", index=False)
    m = t.drop(columns=["fit_seed", "generation_seed", "seconds"]).groupby("arm").mean(); print(m.T.round(4).to_string())
    w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="auprc"); c = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="caught_swipe")
    pairs = (("GA+FN", "RA"), ("GA+FN", "GA"), ("GA+F", "GA"), ("GA+N", "GA"), ("GA+FN", "RA+FN"), ("RA+FN", "RA"), ("GA", "RA"))
    res = dict(seeds_per_arm_and_fit=a.seeds, means=m.to_dict(), auprc={f"{x} - {y}": contrast(w[x] - w[y]) for x, y in pairs}, caught_swipe={f"{x} - {y}": contrast(c[x] - c[y]) for x, y in pairs})
    p = res["auprc"]["GA+FN - RA"]; res["verdict"] = "go" if p["mean"] >= .02 and p["ci95"][0] > 0 else "drop" if p["ci95"][1] < .02 else "not decided"
    (REPORTS / "SUMMARY.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(auprc={k: [round(v["mean"], 4), round(v["se"], 4)] for k, v in res["auprc"].items()}, caught_swipe={k: [round(v["mean"], 4), round(v["se"], 4)] for k, v in res["caught_swipe"].items()}, verdict=res["verdict"]), indent=1))


if __name__ == "__main__":
    main()
