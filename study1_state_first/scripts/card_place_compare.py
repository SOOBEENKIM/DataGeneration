"""card_place_v1 section 13: the adopted model on the columns card and place (LfA) against the original TabularARGN on the same columns (N).

Reads only the stored score tables of the registered evaluations (reports/UTILITY_*.csv); no table and no customer row is opened here.
  python -I study1_state_first/scripts/card_place_compare.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

ROOT = Path(__file__).resolve().parents[2]; REPORTS = ROOT / "study1_state_first/card_place_v1/reports"
PAIRS = [("LfA", "N"), ("BA", "N"), ("LA", "N"), ("LpA", "N"), ("LfA", "BA")]
METRICS = ("v2_auprc", "old_auprc", "place_auprc", "card_auprc", "v2_caught_card_present", "v2_caught_online", "old_caught_card_present", "old_caught_online")


def contrast(d):
    d = np.asarray(pd.Series(d).dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
    return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))


def main():
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))], ignore_index=True); assert not t.duplicated(["arm", "fit_seed", "generation_seed"]).any()
    num = [c for c in t.columns if c not in ("arm", "fit_seed", "generation_seed", "seconds")]; res = dict(tables=t.groupby("arm").size().to_dict(), arms=t.groupby("arm")[num].mean().to_dict(orient="index"), contrasts={})
    for x, b in PAIRS:
        for metric in METRICS:
            w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values=metric)
            if x in w and b in w:
                d = w[x] - w[b]; res["contrasts"][f"{x}-{b}:{metric}"] = dict(all=contrast(d), by_fit={str(fs): contrast(d[d.index.get_level_values(0) == fs]) for fs in sorted(set(d.index.get_level_values(0)))})
    c = res["contrasts"].get("LfA-N:v2_auprc", {}).get("all")
    if c and c["n"] == 24:      # the registered rule, unchanged
        res["verdict"] = "works" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "no gain" if c["ci95"][1] < .02 else "not decided"
    real = REPORTS / "UTILITY_REAL.json"
    if real.exists():
        res["real_train"] = json.loads(real.read_text())
    (REPORTS / "COMPARE_NATIVE.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("tables", "verdict") if k in res})); print(pd.DataFrame({k: {**{kk: round(vv, 4) for kk, vv in v["all"].items() if kk != "ci95"}, "lo": round(v["all"]["ci95"][0], 4), "hi": round(v["all"]["ci95"][1], 4)} for k, v in res["contrasts"].items()}).T.to_string())
    print(pd.DataFrame(res["arms"]).round(4).loc[[m for m in METRICS]].to_string())


if __name__ == "__main__":
    main()
