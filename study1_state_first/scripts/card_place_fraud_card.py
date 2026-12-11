"""card_place_v1, PROTOCOL.md section 18: the exponent alpha_F of the first fraud card, fitted on train customers.

    python -I study1_state_first/scripts/card_place_fraud_card.py fit

At a fraud customer's first fraud row the fraud card is one of the cards used before; P(card c) is proportional to n_c ** alpha_F
(n_c = rows on that card before the first fraud row). alpha_F = maximum likelihood over the registered grid on the train fraud customers
with two or more cards used before. Reads the train table only. Writes stack/fraud_card.json (the value) and reports/FIT_FRAUD_CARD.json.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/study1/card_place_v1"; TRAIN = OUT / "task/prepared/train.parquet"; VALUE = OUT / "stack/fraud_card.json"; REPORT = ROOT / "study1_state_first/card_place_v1/reports/FIT_FRAUD_CARD.json"
GRID = np.round(np.arange(-2.0, 2.0001, .05), 2); CURRENT = .7


def cases(train):
    d = train.sort_values(["entity_id", "event_index"], kind="stable"); d = d.assign(card=d.card.astype(str), y=pd.to_numeric(d.event_is_fraud, errors="coerce").eq(1)); out = []; info = dict(fraud_customers=0, no_row_before=0, new_card=0, one_card_before=0)
    for e, g in d[d.entity_id.isin(d.entity_id[d.y].unique())].groupby("entity_id", sort=False):
        i = int(np.argmax(g.y.to_numpy())); past = g.card.iloc[:i].value_counts(); f = g.card.iloc[i]; info["fraud_customers"] += 1
        if i == 0:
            info["no_row_before"] += 1
        elif f not in past.index:
            info["new_card"] += 1
        elif len(past) < 2:
            info["one_card_before"] += 1
        else:
            out.append((e, np.log(past.to_numpy(dtype=float)), int(list(past.index).index(f))))
    return out, info


def loglik(cs):
    """Sum over the customers of the log likelihood of the fraud card, for every exponent of the grid."""
    ll = np.zeros(len(GRID))
    for _, ln, k in cs:
        z = GRID[:, None] * ln[None, :]; m = z.max(1, keepdims=True); ll += z[:, k] - (m[:, 0] + np.log(np.exp(z - m).sum(1)))
    return ll


def main():
    cs, info = cases(pd.read_parquet(TRAIN)); n = len(cs); ll = loglik(cs); best = int(np.argmax(ll)); at = lambda v: int(np.argmin(np.abs(GRID - v)))
    even = [c for c in cs if int(c[0]) % 2 == 0]; odd = [c for c in cs if int(c[0]) % 2 == 1]; be = int(np.argmax(loglik(even))); lo = loglik(odd) / len(odd)
    rng = np.random.default_rng(20261212); boot = [float(GRID[int(np.argmax(loglik([cs[j] for j in rng.integers(0, n, n)])))]) for _ in range(2000)]
    top = float(np.mean([int(np.argmax(ln)) == k for _, ln, k in cs]))
    rep = dict(section="PROTOCOL 18", customers=info, customers_used=n, fraud_card_is_the_most_used_card=top, alpha_F=float(GRID[best]), grid=[float(GRID[0]), float(GRID[-1]), .05],
               mean_log_likelihood=dict(alpha_F=float(ll[best] / n), current_exponent_0_7=float(ll[at(CURRENT)] / n), uniform=float(ll[at(0.0)] / n)),
               held_out=dict(fit_customers=len(even), scored_customers=len(odd), exponent_fitted_on_even=float(GRID[be]), fitted=float(lo[be]), current_exponent_0_7=float(lo[at(CURRENT)]), uniform=float(lo[at(0.0)])),
               bootstrap_95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], bootstrap_draws=2000, development_or_test_rows_read=0)
    VALUE.write_text(json.dumps(dict(fraud_card_alpha=float(GRID[best]), fitted_on="train fraud customers with two or more cards used before the first fraud row", customers=n), indent=1))
    rep["value_sha256"] = hashlib.sha256(VALUE.read_bytes()).hexdigest(); REPORT.write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    assert len(sys.argv) > 1 and sys.argv[1] == "fit"; main()
