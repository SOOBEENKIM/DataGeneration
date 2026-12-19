"""card_place_v1 section 15: the result table in the form of the prior papers. Reads only the stored score tables.

    python -I study1_state_first/scripts/card_place_table3.py
One training run's score = the mean over the tables generated from that run. Each cell = mean +/- standard deviation (n - 1) over the training runs.
"""
import json
from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "card_place_v1/reports"
METRICS = ["v2_auprc", "old_auprc", "v2_caught_card_present", "v2_caught_online"]; ARMS = ["LgA", "LfA", "LncA", "LnfA", "LnpA", "BA", "RLg", "RLf", "R", "CTG", "PAR", "N"]       # RLf: PROTOCOL section 16 (2026-12-07)


def main():
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))], ignore_index=True).drop_duplicates(["arm", "fit_seed", "generation_seed"]); t = t[t.arm.isin(ARMS)]
    run = t.groupby(["arm", "fit_seed"])[METRICS].mean(); run["tables"] = t.groupby(["arm", "fit_seed"]).size(); run["train_fraud"] = t.groupby(["arm", "fit_seed"]).train_fraud.mean()
    res = dict(real_train=json.loads((REPORTS / "UTILITY_REAL.json").read_text()), per_run={f"{a}:{f}": r.to_dict() for (a, f), r in run.iterrows()}, table={})
    for arm in ARMS:
        if arm in run.index.get_level_values(0):
            r = run.loc[arm]; res["table"][arm] = dict(runs=int(len(r)), tables=int(r.tables.sum()), **{m: dict(mean=float(r[m].mean()), std=float(r[m].std(ddof=1)) if len(r) > 1 else None) for m in METRICS})
    nf = max(v["runs"] for v in res["table"].values())                                                        # section 20: with 5 training runs the table goes to TABLE3_5runs.json (the 3-run file is kept)
    (REPORTS / ("TABLE3.json" if nf == 3 else f"TABLE3_{nf}runs.json" if "CTG" not in res["table"] else f"TABLE3_{nf}runs_cmp.json" if "LncA" not in res["table"] else f"TABLE3_{nf}runs_abl.json")).write_text(json.dumps(res, indent=1)); pd.set_option("display.width", 200)
    print(run.round(4).to_string()); print()
    for arm, v in res["table"].items():
        print(f"{arm:4s} runs {v['runs']} tables {v['tables']:3d}  " + "  ".join(f"{m} {v[m]['mean']:.3f} +/- {(v[m]['std'] or 0):.3f}" for m in METRICS))


if __name__ == "__main__":
    main()
