"""Diagnostic after the judgement of explore_state_v1 (not part of the registered judgement; real train table and generated
tables only; the development and test tables are not opened).

Question: the state makes first visits cluster as in the real table and utility does not move - which real rows does a
detector trained on each arm get wrong?

The registered detector ("stable", history features) is trained on a generated table and scores one half of the real train
customers (odd entity_id). The reference is the same detector trained on the other half of the real train customers. The category
vocabulary is taken from the real train table (the registered evaluation takes it from the development table), so the AUPRC here
is not the registered utility and is not compared with it.

Per detector: AUPRC on that half; with the top 1% of rows as alerts - the share of fraud rows caught, split by first visit / known
merchant; among the false alerts the share that are first visits, the share inside the state of the label rule, the share online.

    python -I study1_state_first/scripts/explore_state_errors.py --seeds 6
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))

NATIVE = ROOT / "artifacts/ibm_tabformer_v1"; OUT = ROOT / "artifacts/study1/explore_state_v1"; REPORTS = ROOT / "study1_state_first/explore_state_v1/reports"
_T = None; _COLS = None


def _init(threads):
    global _T, _COLS
    from threadpoolctl import threadpool_limits
    import benchmarks.fraud_utility as fu
    import explore_state as es
    threadpool_limits(threads); train = pd.read_parquet(NATIVE / "prepared/train.parquet"); fu.configure(train)
    t = fu.features(train[train.entity_id % 2 == 1]); s = np.zeros(len(t), int)
    for _, ix in t.groupby("entity_id", sort=False).indices.items():
        s[ix] = es.state_labels(1 - t.seen_merchant.to_numpy()[ix], t.y.to_numpy()[ix])
    t["state"] = s; _T = t; _COLS = fu.select_columns(list(fu.ROW) + fu.HISTORY)


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.metrics import average_precision_score
    arm, fs, gs, src = job; t0 = time.time()
    frame = pd.read_parquet(NATIVE / "prepared/train.parquet") if src == "real" else pd.read_parquet(src)
    if src == "real":
        frame = frame[frame.entity_id % 2 == 0]
    clf = fu.fit(fu.features(frame), _COLS, detector="stable"); t = _T; p = clf.predict_proba(t[_COLS].to_numpy())[:, 1]
    k = int(round(.01 * len(t))); alert = np.zeros(len(t), bool); alert[np.argsort(-p, kind="stable")[:k]] = True
    y = t.y.to_numpy().astype(bool); new = t.seen_merchant.to_numpy() == 0; online = t["chan_Online Transaction"].to_numpy() == 1; st = t.state.to_numpy() == 1; fa = alert & ~y
    return dict(arm=arm, fit_seed=fs, generation_seed=gs, auprc=float(average_precision_score(y, p)), alerts=k, frauds=int(y.sum()),
                caught=float(alert[y].mean()), caught_first_visit=float(alert[y & new].mean()), caught_known=float(alert[y & ~new].mean()),
                caught_online=float(alert[y & online].mean()), caught_swipe=float(alert[y & ~online].mean()),
                false_alerts=int(fa.sum()), false_first_visit=float(new[fa].mean()), false_in_state=float(st[fa].mean()), false_online=float(online[fa].mean()),
                false_first_visit_in_state=float((new & st)[fa].mean()), false_first_visit_outside=float((new & ~st)[fa].mean()),
                normal_first_visit_in_state_alerted=float(alert[~y & new & st].mean()), normal_first_visit_outside_alerted=float(alert[~y & new & ~st].mean()),
                seconds=round(time.time() - t0, 1))


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=2); a = ap.parse_args()
    jobs = [("real_half", 0, 0, "real")]
    for fs in (20261108, 20261109):
        for arm in ("RA", "GA", "EA"):
            jobs += [(arm, fs, int(p.stem.split("_")[-1]), str(p)) for p in sorted((OUT / "runs" / f"{arm}_{fs}").glob("generated_validation_*.parquet"))[:a.seeds]]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(a.threads,)) as ex:
        rows = list(ex.map(_score, jobs))
    t = pd.DataFrame(rows); t.to_csv(REPORTS / "ERRORS_ON_REAL_TRAIN_HALF.csv", index=False)
    m = t.drop(columns=["fit_seed", "generation_seed", "seconds"]).groupby("arm").mean(); pd.set_option("display.width", 250); print(m.T.round(4).to_string())
    w = t[t.arm.ne("real_half")].pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="auprc"); d = (w.GA - w.RA).dropna(); e = (w.EA - w.RA).dropna()
    res = dict(note="diagnostic after the judgement; real train table and generated tables only; not the registered utility", seeds_per_arm_and_fit=a.seeds, means=m.to_dict(),
               ga_minus_ra_auprc=dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), n=len(d)), ea_minus_ra_auprc=dict(mean=float(e.mean()), se=float(e.std(ddof=1) / np.sqrt(len(e))), n=len(e)))
    (REPORTS / "ERRORS_ON_REAL_TRAIN_HALF.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("ga_minus_ra_auprc", "ea_minus_ra_auprc")}))


if __name__ == "__main__":
    main()
