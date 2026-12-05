"""card_place_v1 section 14.1: the adopted model (LfA) against REaLTabFormer (arm R) on the same columns. Reads only the stored score tables.

    python -I study1_state_first/scripts/card_place_compare_rtf.py
Unpaired: the two models are separate fits, so the difference of the table means is read with a Welch 95% interval.
Verdict on LfA - R, v2 AUPRC: mean >= +.02 and lower > 0 "ahead" / upper < 0 "behind" / else upper < +.02 "no difference" / else "not decided".
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

REPORTS = Path(__file__).resolve().parents[1] / "card_place_v1/reports"
METRICS = ["v2_auprc", "old_auprc", "place_auprc", "card_auprc", "v2_caught_card_present", "v2_caught_online", "old_caught_card_present", "old_caught_online"]


def welch(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); m = float(x.mean() - y.mean()); vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y); se = float(np.sqrt(vx + vy))
    df = float((vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))) if se > 0 else float("nan"); h = float(ss.t.ppf(.975, df) * se) if se > 0 else 0.0
    return dict(n=[len(x), len(y)], means=[float(x.mean()), float(y.mean())], difference=m, se=se, df=df, ci95=[m - h, m + h])


def main():
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))], ignore_index=True).drop_duplicates(["arm", "fit_seed", "generation_seed"]); r = t[t.arm.eq("R")]; assert len(r), "no scored table of arm R"
    res = dict(tables=t.groupby("arm").size().to_dict(), r_by_fit=r.groupby("fit_seed")[METRICS + ["train_events", "train_fraud"]].mean().to_dict(orient="index"), contrasts={})
    for other in ("LfA", "BA"):
        o = t[t.arm.eq(other)]
        for metric in METRICS:
            res["contrasts"][f"{other}-R:{metric}"] = welch(o[metric], r[metric])
    c = res["contrasts"]["LfA-R:v2_auprc"]; lo, hi = c["ci95"]
    res["verdict"] = "ahead" if (c["difference"] >= .02 and lo > 0) else "behind" if hi < 0 else "no difference" if hi < .02 else "not decided"
    (REPORTS / "COMPARE_RTF.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("tables", "verdict")}, indent=1))
    for k, v in res["contrasts"].items():
        print(f"{k:38s} {v['means'][0]:.4f} - {v['means'][1]:.4f} = {v['difference']:+.4f}  CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  n {v['n']}")


if __name__ == "__main__":
    main()
