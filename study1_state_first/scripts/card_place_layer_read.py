"""card_place_v1, PROTOCOL section 24, stage 1: the trained-layer arm LtA against the adopted model LfA and the arm before the idea BA,
on the same (fit, generation seed) tables - 5 fits x the first 4 registered seeds. Reads the score files only (no table, no development row)."""
import json
from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "card_place_v1/reports"
METRICS = ["v2_auprc", "old_auprc", "v2_caught_card_present", "v2_caught_online"]


def main():
    lay = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_lay_2*.csv"))], ignore_index=True); lay = lay[lay.arm.eq("LtA")]
    ref = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv")) if "_lay_" not in p.name and "_det_" not in p.name], ignore_index=True).drop_duplicates(["arm", "fit_seed", "generation_seed"])
    keys = lay[["fit_seed", "generation_seed"]]; res = dict(section="PROTOCOL 24, stage 1", tables=int(len(lay)), fits=int(lay.fit_seed.nunique()), arms={}, pairs={}); run = {}
    for arm, t in (("LtA", lay), ("LfA", ref[ref.arm.eq("LfA")].merge(keys)), ("BA", ref[ref.arm.eq("BA")].merge(keys))):
        assert len(t) == len(lay), (arm, len(t), len(lay)); run[arm] = t.groupby("fit_seed")[METRICS].mean()
        res["arms"][arm] = {m: dict(mean=float(run[arm][m].mean()), std=float(run[arm][m].std(ddof=1)), per_run=[float(x) for x in run[arm][m]]) for m in METRICS}; res["arms"][arm]["train_fraud_mean"] = float(t.train_fraud.mean())
    for x, z in (("LtA", "LfA"), ("LtA", "BA"), ("LfA", "BA")):
        d = run[x] - run[z]; res["pairs"][f"{x}-{z}"] = {m: dict(mean=float(d[m].mean()), std=float(d[m].std(ddof=1)), per_run=[float(v) for v in d[m]], fits_above_0=int((d[m] > 0).sum())) for m in METRICS}
    d = res["pairs"]["LtA-LfA"]["v2_auprc"]; res["registered_reading"] = "higher: stage 2" if d["mean"] > 0 and d["fits_above_0"] >= 4 else "not higher: discarded"
    (REPORTS / "LAYER_STAGE1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for arm, v in res["arms"].items():
        print(f"{arm:4s} " + "  ".join(f"{m} {v[m]['mean']:.3f} +/- {v[m]['std']:.3f}" for m in METRICS))
    for k, v in res["pairs"].items():
        print(k, {m: (round(q["mean"], 3), q["fits_above_0"]) for m, q in v.items()})
    print(res["registered_reading"])


if __name__ == "__main__":
    main()
