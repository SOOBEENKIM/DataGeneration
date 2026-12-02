"""swipe_cue_v1: what does a detector trained on REAL customers use to catch card-present fraud rows? (diagnostic; not a registered
judgement; real train table and existing generated tables only; the development and test tables are not opened; no model change)

Background: the exploration state (explore_state_v1) reproduces the clustering of first visits in normal rows but loses card-present
fraud rows (caught .338 -> .199; a real-trained detector catches .465), and resampling category and gap of fraud rows did not bring
them back (fraud_cue_screen_v1). "What the real-trained detector uses for these rows" was left unknown.

S = card-present fraud rows, N = card-present NORMAL rows at a first-visit merchant (the rows they are confused with).
Per source table (real even half; RA, GA, TA generated tables) the registered detector is trained and scores the odd half of the real
train customers (alerts = top 1%). Reported per source:
  caught_S, alerted_N
  drop_<group>   share of S still alerted after the feature group is replaced by that of random N rows (20 draws) -> what the detector leans on
  lift_<group>   share of 2,000 N rows alerted after the feature group is replaced by that of random S rows
  sep_<feature>  within the SOURCE table: AUC of the single feature between S and N; tv_category: TV of the category mix of S against N
                 -> whether the cue exists in the table the detector learns from

    python -I study1_state_first/scripts/swipe_cue.py --seeds 6
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NATIVE = ROOT / "artifacts/ibm_tabformer_v1"; EXPLORE = ROOT / "artifacts/study1/explore_state_v1/runs"; BRANCH = ROOT / "artifacts/study1/fraud_branch_v1/runs"
REPORTS = ROOT / "study1_state_first/swipe_cue_v1/reports"; ARMS = {"RA": EXPLORE, "GA": EXPLORE, "TA": BRANCH}; ONLINE = "chan_Online Transaction"
_T = None; _COLS = None
SINGLE = ["log_amount", "amount_vs_med20", "mean_log_amount_5", "log_amount_lag1", "log_gap", "gap_vs_med20", "seen_merchants_5", "same_category_5", "log_position", "chan_Swipe Transaction"]


def groups(cols):
    g = {"amount_now": ["log_amount", "amount_vs_med20"], "amount_past": ["mean_log_amount_5", "log_amount_lag1", "log_amount_lag2", "log_amount_lag3"], "gap": ["log_gap", "gap_vs_med20"],
         "merchants_past5": ["seen_merchants_5"], "category": [c for c in cols if c.startswith("cat_")], "same_category_5": ["same_category_5"],
         "chip_or_swipe": [c for c in cols if c.startswith("chan_")], "position": ["log_position"]}
    g["amount_all"] = g["amount_now"] + g["amount_past"]; g["category_all"] = g["category"] + g["same_category_5"]
    return {k: [cols.index(c) for c in v] for k, v in g.items()}


def _init(threads):
    global _T, _COLS
    from threadpoolctl import threadpool_limits
    import benchmarks.fraud_utility as fu
    threadpool_limits(threads); train = pd.read_parquet(NATIVE / "prepared/train.parquet"); fu.configure(train)
    _T = fu.features(train[train.entity_id % 2 == 1]); _COLS = fu.select_columns(list(fu.ROW) + fu.HISTORY)


def _sets(t):
    y = t.y.to_numpy().astype(bool); present = t[ONLINE].to_numpy() == 0; new = t.seen_merchant.to_numpy() == 0
    return y & present, ~y & present & new


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.metrics import roc_auc_score
    arm, fs, gs, src = job; t0 = time.time(); rng = np.random.default_rng(20261202 + gs % 1000)
    frame = pd.read_parquet(NATIVE / "prepared/train.parquet") if src == "real" else pd.read_parquet(src)
    if src == "real":
        frame = frame[frame.entity_id % 2 == 0]
    f = fu.features(frame); clf = fu.fit(f, _COLS, detector="stable"); t = _T; X = t[_COLS].to_numpy(dtype=float); p = clf.predict_proba(X)[:, 1]
    k = int(round(.01 * len(t))); thr = np.sort(p)[-k]; S, N = _sets(t); XS = X[S]; XN = X[N]; g = groups(_COLS)
    out = dict(arm=arm, fit_seed=fs, generation_seed=gs, rows_S=int(S.sum()), rows_N=int(N.sum()), caught_S=float((p[S] >= thr).mean()), alerted_N=float((p[N] >= thr).mean()))
    sub = XN[rng.choice(len(XN), 2000, replace=False)]
    for name, ix in g.items():
        d = []; u = []
        for _ in range(20):
            a = XS.copy(); a[:, ix] = XN[rng.integers(0, len(XN), len(XS))][:, ix]; d.append(float((clf.predict_proba(a)[:, 1] >= thr).mean()))
        for _ in range(5):
            b = sub.copy(); b[:, ix] = XS[rng.integers(0, len(XS), len(sub))][:, ix]; u.append(float((clf.predict_proba(b)[:, 1] >= thr).mean()))
        out[f"drop_{name}"] = float(np.mean(d)); out[f"lift_{name}"] = float(np.mean(u))
    s, n = _sets(f); out["source_S"] = int(s.sum()); out["source_N"] = int(n.sum()); lab = np.r_[np.ones(s.sum()), np.zeros(n.sum())]
    for c in SINGLE:
        v = np.nan_to_num(f[c].to_numpy(dtype=float)); out[f"sep_{c}"] = float(roc_auc_score(lab, np.r_[v[s], v[n]]))
    cat = f.category.astype(str); a = cat[s].value_counts(normalize=True); b = cat[n].value_counts(normalize=True); ix = a.index.union(b.index)
    out["tv_category"] = float(.5 * (a.reindex(ix, fill_value=0) - b.reindex(ix, fill_value=0)).abs().sum())
    for c in ("5300", "5310", "5311", "5411", "5912", "4829"):
        out[f"S_cat_{c}"] = float(cat[s].eq(c).mean()); out[f"N_cat_{c}"] = float(cat[n].eq(c).mean())
    for c in ("log_amount", "amount_vs_med20", "log_gap", "gap_vs_med20", "seen_merchants_5", "same_category_5", "chan_Swipe Transaction", "seen_merchant"):
        v = np.nan_to_num(f[c].to_numpy(dtype=float)); out[f"S_mean_{c}"] = float(v[s].mean()); out[f"N_mean_{c}"] = float(v[n].mean())
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=2); a = ap.parse_args()
    jobs = [("real_half", 0, 0, "real")]
    for fs in (20261108, 20261109):
        for arm, base in ARMS.items():
            jobs += [(arm, fs, int(p.stem.split("_")[-1]), str(p)) for p in sorted((base / f"{arm}_{fs}").glob("generated_validation_*.parquet"))[:a.seeds]]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(a.threads,)) as ex:
        rows = list(ex.map(_score, jobs))
    REPORTS.mkdir(parents=True, exist_ok=True); t = pd.DataFrame(rows); t.to_csv(REPORTS / "SWIPE_CUE.csv", index=False)
    m = t.drop(columns=["fit_seed", "generation_seed", "seconds"]).groupby("arm").mean().T[["real_half", "RA", "GA", "TA"]]
    se = t[t.arm.ne("real_half")].drop(columns=["fit_seed", "generation_seed", "seconds"]).groupby("arm").sem().T
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); print(m.round(3).to_string())
    (REPORTS / "SWIPE_CUE.json").write_text(json.dumps(dict(note="diagnostic; real train table and existing generated tables only; not the registered utility", seeds_per_arm_and_fit=a.seeds,
                                                            means=m.to_dict(), standard_errors=se.to_dict()), indent=1))


if __name__ == "__main__":
    main()
