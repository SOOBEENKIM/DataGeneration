"""C1 (study1_state_first/c1_confirmation_years): the registered train-side check before the sealed years are opened.

docs/RESEARCH_DECISIONS.md (2026-11-26) left one item to be checked on TRAINING data before opening: a report that the character of
fraud in this simulator changes from late 2017 (fraud happening abroad, not online). This script describes the fraud rows of the TRAIN
customers of 2013 and of each confirmation year: channel, where the merchant is, and how long fraud runs are. It reads the raw event
table restricted to customers whose role is `train` in that year's roles file; no development or test customer is read.
    ./run python <abs>/study1_state_first/scripts/c1_train_checks.py
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from argn_year import A13, REPORTS, YEARS, Layout, write  # noqa: E402
import numpy as np
import pandas as pd


def main():
    raw = pd.read_parquet(A13 / "ibm_tabformer_v1/raw_events.parquet", columns=["user", "year", "timestamp", "use_chip", "state", "is_fraud"]); out = {}
    for y in (2013, *YEARS):
        roles = pd.read_parquet(Layout(y).prep / "roles.parquet"); users = roles[roles.split.eq("train")].user
        d = raw[raw.year.eq(y) & raw.user.isin(users)].sort_values(["user", "timestamp"], kind="stable"); f = d.is_fraud.astype(int).eq(1); st = d.state.astype("string")
        online = d.use_chip.astype(str).eq("Online Transaction"); abroad = st.notna() & st.str.len().ne(2) & ~online; prev = f.groupby(d.user, sort=False).shift()
        runs = (f & ~prev.fillna(False).astype(bool)).sum(); q = pd.to_datetime(d.timestamp, unit="s").dt.quarter if np.issubdtype(d.timestamp.dtype, np.number) else pd.to_datetime(d.timestamp).dt.quarter
        out[str(y)] = dict(train_customers=int(d.user.nunique()), rows=int(len(d)), fraud_rows=int(f.sum()), fraud_customers=int(d[f].user.nunique()), fraud_runs=int(runs), mean_run_length=float(f.sum() / max(runs, 1)),
                           continuation=float(f[prev.eq(True)].mean()) if prev.eq(True).any() else None,
                           fraud=dict(online=float(online[f].mean()), merchant_abroad=float(abroad[f].mean()), chip=float(d.use_chip.astype(str).eq("Chip Transaction")[f].mean()), swipe=float(d.use_chip.astype(str).eq("Swipe Transaction")[f].mean())),
                           normal=dict(online=float(online[~f].mean()), merchant_abroad=float(abroad[~f].mean())),
                           fraud_rows_by_quarter={int(k): int(v) for k, v in f.groupby(q).sum().items()}, fraud_abroad_by_quarter={int(k): float(v) for k, v in abroad[f].groupby(q[f]).mean().items()})
        print(y, json.dumps(out[str(y)]), flush=True)
    out["note"] = "train-role customers of each year only; no development or test customer read; nothing here was used to choose or change any setting"
    write(REPORTS / "TRAIN_CHECKS.json", out)


if __name__ == "__main__":
    main()
