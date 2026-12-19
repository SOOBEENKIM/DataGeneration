"""onset_information_v1, additional measurement 1 (added after the registered results were seen; descriptive, no judgement).

Which of the current event's time columns carries the gain seen for first onsets when B3 is used instead of B2?
    python -I study1_state_first/scripts/onset_information_extra.py --raw <card_transaction.v1.csv>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import onset_information as oi  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); a = ap.parse_args()
    if oi.sha(a.raw) != oi.RAW_SHA:
        sys.exit("STOP: raw sha256 differs from the recorded one")
    d, _ = oi.load(a.raw); rows = []
    base = oi.B0 + oi.STATIC + oi.B2_NEW
    sets = {"B2": base, **{f"B2+{c}": base + [c] for c in oi.B3_NEW}, "B3": base + oi.B3_NEW}
    for year in [2013, 2010, 2012]:
        win, ctx = oi.window(d, year); X, y, users = oi.event_features(win, ctx, year)
        keep = X.ever.to_numpy() == 0; X, y, users = X[keep].reset_index(drop=True), y[keep], users[keep]
        for seed in oi.B_SEEDS:
            for name, cols in sets.items():
                M = X[cols].to_numpy(); cat = [i for i, c in enumerate(cols) if c in oi.CATS]; au = []
                for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(M, y, users)):
                    rng = np.random.default_rng(seed * 10 + f); neg = tr[y[tr] == 0]; pos = tr[y[tr] == 1]
                    sub = rng.choice(neg, size=max(1, len(neg) // 10), replace=False); idx = np.r_[pos, sub]
                    p, _ = oi.fit_predict(M[idx], y[idx], M[te], cat, seed, np.r_[np.ones(len(pos)), np.full(len(sub), 10.0)])
                    if y[te].sum():
                        au.append(roc_auc_score(y[te], p))
                rows.append(dict(year=year, seed=seed, model=name, first_onsets=int(y.sum()), auroc=float(np.mean(au))))
        print(year, json.dumps(pd.DataFrame(rows).query("year == @year").groupby("model").auroc.mean().round(3).to_dict()), flush=True)
    t = pd.DataFrame(rows); t.to_csv(oi.OUT / "EXTRA1_first_onset_time_columns.csv", index=False)
    print(t.groupby(["year", "model"]).auroc.mean().unstack("year").round(3).to_string())


if __name__ == "__main__":
    main()
