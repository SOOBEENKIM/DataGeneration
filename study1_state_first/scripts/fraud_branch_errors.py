"""Diagnostic after the adoption of fraud_branch_v1 (not a registered judgement; real train table and generated tables only; the
development and test tables are not opened).

Question: with the fraud-branch corrections in the stack, which real rows does a detector trained on the generated table still get
wrong against a detector trained on real customers? Same procedure as explore_state_errors.py (registered detector trained on a
generated table, scored on the odd half of the real train customers; reference trained on the even half), so the AUPRC here is not
the registered utility.

    python -I study1_state_first/scripts/fraud_branch_errors.py --seeds 6
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))
import explore_state_errors as ee

EXPLORE = ROOT / "artifacts/study1/explore_state_v1/runs"; RUNS = ROOT / "artifacts/study1/fraud_branch_v1/runs"; REPORTS = ROOT / "study1_state_first/fraud_branch_v1/reports"
ARMS = {"RA": EXPLORE, "TA": RUNS, "MA": RUNS, "CA": RUNS}


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=2); a = ap.parse_args()
    jobs = [("real_half", 0, 0, "real")]
    for fs in (20261108, 20261109):
        for arm, base in ARMS.items():
            jobs += [(arm, fs, int(p.stem.split("_")[-1]), str(p)) for p in sorted((base / f"{arm}_{fs}").glob("generated_validation_*.parquet"))[:a.seeds]]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=ee._init, initargs=(a.threads,)) as ex:
        rows = list(ex.map(ee._score, jobs))
    t = pd.DataFrame(rows); t.to_csv(REPORTS / "ERRORS_ON_REAL_TRAIN_HALF.csv", index=False)
    m = t.drop(columns=["fit_seed", "generation_seed", "seconds"]).groupby("arm").mean(); pd.set_option("display.width", 250); print(m.T.round(4).to_string())
    cols = ["auprc", "caught", "caught_first_visit", "caught_known", "caught_online", "caught_swipe", "false_first_visit", "false_online"]; con = {}
    for c in cols:
        w = t[t.arm.ne("real_half")].pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values=c)
        for b in ("TA", "MA", "CA"):
            d = (w[b] - w.RA).dropna(); con[f"{b}-RA:{c}"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), positive=int((d > 0).sum()), n=len(d))
    res = dict(note="diagnostic after the adoption; real train table and generated tables only; not the registered utility", seeds_per_arm_and_fit=a.seeds, means=m.to_dict(), contrasts=con)
    (REPORTS / "ERRORS_ON_REAL_TRAIN_HALF.json").write_text(json.dumps(res, indent=1))
    for k, v in con.items():
        print(f"{k:28s} {v['mean']:+.4f} +/- {v['se']:.4f}  {v['positive']}/{v['n']}")


if __name__ == "__main__":
    main()
