"""card_place_v1, PROTOCOL.md section 19.1: what the existing score files support (post hoc; the values had been seen).

    python -I study1_state_first/scripts/card_place_stats.py

Reads reports/UTILITY_*.csv only. Writes reports/STATS_POSTHOC.json.
"""
import itertools, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

REPORTS = Path(__file__).resolve().parents[1] / "card_place_v1/reports"
M = ["v2_auprc", "old_auprc", "v2_caught_card_present", "v2_caught_online"]
PAIRED = [("LfA", "BA"), ("LgA", "LfA"), ("LgA", "BA"), ("RLf", "R"), ("RLg", "RLf"), ("RLg", "R")]; UNPAIRED = [("LfA", "R"), ("LgA", "R"), ("LfA", "RLf"), ("LgA", "RLg")]


def main():
    d = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))]).drop_duplicates(["arm", "fit_seed", "generation_seed"]); res = dict(section="PROTOCOL 19.1 (post hoc)", variance={}, paired={}, unpaired={})
    for a in ["BA", "LfA", "LgA", "R", "RLf", "RLg"]:
        g = d[d.arm.eq(a)].groupby("fit_seed").v2_auprc; n = int(g.size().iloc[0]); w = float(np.sqrt(g.var(ddof=1).mean()))
        res["variance"][a] = dict(tables_per_fit=n, fit_means=g.mean().round(4).tolist(), sd_between_fit_means=float(g.mean().std(ddof=1)), sd_of_tables_within_a_fit=w, sd_expected_for_a_fit_mean_from_tables_alone=w / np.sqrt(n))
    for a, b in PAIRED:
        for m in M:
            w = d[d.arm.isin([a, b])].pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values=m).dropna(); x = w[a] - w[b]; f = x.groupby(level=0).mean(); n = len(f); se = f.std(ddof=1) / np.sqrt(n); t = f.mean() / se; h = ss.t.ppf(.975, n - 1) * se
            perm = [abs(np.mean(np.array(s) * f.to_numpy())) for s in itertools.product([1, -1], repeat=n)]; pos = int((x > 0).sum()); neg = int((x < 0).sum())
            res["paired"][f"{a}-{b}:{m}"] = dict(tables=int(len(x)), mean=float(x.mean()), sd_of_table_differences=float(x.std(ddof=1)), fit_differences=f.round(4).tolist(), t_over_fits=float(t), p_t_over_fits=float(2 * ss.t.sf(abs(t), n - 1)), ci95_over_fits=[float(f.mean() - h), float(f.mean() + h)],
                                                 p_sign_flip_over_fits=float(np.mean(np.array(perm) >= abs(f.mean()) - 1e-12)), tables_higher=pos, tables_lower=neg, p_sign_over_tables=float(ss.binomtest(pos, pos + neg, .5).pvalue) if pos + neg else 1.0,
                                                 pairs_for_80pct_power_at_this_mean=float(((1.96 + .84) * x.std(ddof=1) / x.mean()) ** 2) if x.mean() else None)
    for a, b in UNPAIRED:
        for m in ("v2_auprc", "v2_caught_card_present"):
            fa = d[d.arm.eq(a)].groupby("fit_seed")[m].mean(); fb = d[d.arm.eq(b)].groupby("fit_seed")[m].mean(); t = ss.ttest_ind(fa, fb, equal_var=False)
            res["unpaired"][f"{a}-{b}:{m}"] = dict(difference=float(fa.mean() - fb.mean()), welch_t=float(t.statistic), p=float(t.pvalue))
    nf = int(d[d.arm.eq("LfA")].fit_seed.nunique()); res["training_runs"] = nf; res["note"] = f"With {nf} paired training runs the smallest two-sided p of a sign, signed-rank or sign-flip test is 2/{2 ** nf} = {2 / 2 ** nf:.4f}. Table-level tests are conditional on the trained backbones. Several tests, no correction: p values are descriptive."
    (REPORTS / ("STATS_POSTHOC.json" if nf == 3 else f"STATS_{nf}runs.json")).write_text(json.dumps(res, indent=1), encoding="utf-8"); print("written")
    for k, v in res["variance"].items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
