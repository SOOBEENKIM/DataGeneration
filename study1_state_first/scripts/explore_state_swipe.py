"""Diagnostic after the judgement of explore_state_v1 (not part of the registered judgement; real train table and generated
tables only; the development and test tables are not opened; no utility is computed).

Profile, with the registered detector's features, of three groups of rows at position >= 20: card-present (swipe) fraud rows,
online fraud rows, and normal swipe rows at a first-visit merchant - in the real train table and in the tables of arms RA and GA.

    python -I study1_state_first/scripts/explore_state_swipe.py --fit 20261108 --tables 6
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import benchmarks.fraud_utility as fu  # noqa: E402

NATIVE = ROOT / "artifacts/ibm_tabformer_v1"; OUT = ROOT / "artifacts/study1/explore_state_v1"; REPORTS = ROOT / "study1_state_first/explore_state_v1/reports"


def profile(frames, cats):
    out = []
    for fr in frames:
        t = fu.features(fr); g = t.groupby("entity_id", sort=False); t["prev_fraud"] = g.y.shift(1).fillna(0); t["next_fraud"] = g.y.shift(-1).fillna(0)
        t = t[t.event_index >= 20]; sw = t["chan_Swipe Transaction"].eq(1)
        for name, m in (("swipe_fraud", t.y.eq(1) & sw), ("online_fraud", t.y.eq(1) & ~sw), ("swipe_normal_first_visit", t.y.eq(0) & sw & t.seen_merchant.eq(0))):
            r = t[m]; top = r.category.astype(str).value_counts(normalize=True)
            out.append(dict(group=name, rows=len(r), first_visit=1 - r.seen_merchant.mean(), known_of_previous_5=r.seen_merchants_5.mean(), log_amount=r.log_amount.mean(),
                            amount_vs_median_20=r.amount_vs_med20.mean(), log_gap=r.log_gap.mean(), gap_vs_median_20=r.gap_vs_med20.mean(), same_category_5=r.same_category_5.mean(),
                            previous_row_fraud=r.prev_fraud.mean(), next_row_fraud=r.next_fraud.mean(), **{f"cat_{c}": float(top.get(c, 0)) for c in cats}))
    return pd.DataFrame(out).groupby("group").mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fit", type=int, default=20261108); ap.add_argument("--tables", type=int, default=6); a = ap.parse_args()
    train = pd.read_parquet(NATIVE / "prepared/train.parquet"); fu.configure(train); t0 = fu.features(train)
    cats = t0[(t0.y == 1) & (t0["chan_Swipe Transaction"] == 1) & (t0.event_index >= 20)].category.astype(str).value_counts().index[:8].tolist()
    res = {"real_train": profile([train], cats)}
    for arm in ("RA", "GA"):
        res[arm] = profile([pd.read_parquet(p) for p in sorted((OUT / "runs" / f"{arm}_{a.fit}").glob("generated_validation_*.parquet"))[:a.tables]], cats)
    pd.set_option("display.width", 250); table = {}
    for grp in ("swipe_fraud", "online_fraud", "swipe_normal_first_visit"):
        d = pd.DataFrame({k: v.loc[grp] for k, v in res.items()}); table[grp] = d.to_dict(); print(grp); print(d.round(3).to_string())
    (REPORTS / f"SWIPE_FRAUD_PROFILE_{a.fit}.json").write_text(json.dumps(dict(note="diagnostic after the judgement; real train table and generated tables only", tables_per_arm=a.tables, table=table), indent=1))


if __name__ == "__main__":
    main()
