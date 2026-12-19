"""Train customers of 2013 only, with the raw columns that the prepared table dropped (card, city, state, zip, errors). Rows of other customers and years are discarded while reading."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(sys.argv[1]); RAW = ROOT / "artifacts/ibm_tabformer_v1/raw_local/extracted/card_transaction.v1.csv"
roles = pd.read_parquet(ROOT / "artifacts/ibm_tabformer_v1/prepared/roles.parquet"); tr = roles[roles.split.eq("train")]; users = set(tr.user.tolist()); print("train users", len(users))
parts = []
for ch in pd.read_csv(RAW, chunksize=2_000_000, dtype=str):
    ch = ch[ch["Year"].eq("2013")]; ch = ch[ch["User"].astype(int).isin(users)]
    if len(ch):
        parts.append(ch)
d = pd.concat(parts, ignore_index=True); print(d.columns.tolist(), len(d))
d.columns = ["user", "card", "year", "month", "day", "time", "amount", "use_chip", "merchant", "city", "state", "zip", "mcc", "errors", "is_fraud"]
d["user"] = d.user.astype(int); d["card"] = d.card.astype(int)
d["timestamp"] = pd.to_datetime(d.year + "-" + d.month.str.zfill(2) + "-" + d.day.str.zfill(2) + " " + d.time).astype("int64") // 10**9
d = d.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True); d["event_index"] = d.groupby("user", sort=False).cumcount()
d = d.merge(tr[["user", "customer_id"]], on="user", validate="many_to_one").rename(columns={"customer_id": "entity_id"})
t = pd.read_parquet(ROOT / "artifacts/ibm_tabformer_v1/prepared/train.parquet")
m = t.merge(d[["entity_id", "event_index", "card", "mcc", "use_chip", "city", "state", "zip", "errors", "is_fraud", "timestamp"]], on=["entity_id", "event_index"], how="left", suffixes=("", "_raw"), validate="one_to_one")
print("prepared rows", len(t), "raw rows", len(d), "unmatched", int(m.card.isna().sum()), "category equal", float((m.category.astype(str) == m.mcc.astype(str)).mean()), "channel equal", float((m.use_chip.astype(str) == m.use_chip_raw.astype(str)).mean()),
      "label equal", float((pd.to_numeric(m.event_is_fraud, errors="coerce").fillna(0).astype(int) == m.is_fraud.eq("Yes").astype(int)).mean()))
m.drop(columns=["mcc", "use_chip_raw", "is_fraud"]).to_parquet(ROOT / "artifacts/study1/card_streams_v1/train_2013_with_card.parquet", index=False)
