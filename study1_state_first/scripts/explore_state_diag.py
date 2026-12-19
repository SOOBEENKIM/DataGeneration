"""Diagnostic for explore_state_v1 (not part of the registered judgement; reads the real train table and generated tables only;
the development and test tables are not opened; no utility is computed).

For the real train table and each generated table of one fit it reports, with the registered label rule (explore_state.state_labels):
  - the share of normal rows in the state, the length of its runs, the first-visit rate inside / outside;
  - what the rows of the state look like against the other normal rows: log amount, log gap, channel shares, the ten most
    over-represented categories of the real table;
  - where fraud rows sit: the share of fraud rows whose three preceding rows contain at least two first visits, the first-visit
    rate of fraud rows, and the same two numbers for the normal rows that are first visits;
  - the fraud rate (per 1,000 rows) in each cell of the detector's two merchant features (first visit or not, number of
    known merchants among the previous five rows), with the features computed as in benchmarks/fraud_utility.py.

    python -I study1_state_first/scripts/explore_state_diag.py --fit 20261108
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))
import explore_state as es  # noqa: E402

NATIVE = ROOT / "artifacts/ibm_tabformer_v1"; OUT = ROOT / "artifacts/study1/explore_state_v1"; REPORTS = ROOT / "study1_state_first/explore_state_v1/reports"


def rows(frame):
    d = frame.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
    lab = pd.to_numeric(d["is_fraud"] if "is_fraud" in d else d[[c for c in d.columns if "fraud" in c.lower()][0]], errors="coerce").fillna(0).astype(int).to_numpy()
    mcol = "merchant" if "merchant" in d else [c for c in d.columns if "merchant" in c.lower() or "receiver" in c.lower()][0]
    acol = "amount" if "amount" in d else [c for c in d.columns if "amount" in c.lower()][0]
    new = np.zeros(len(d), int); s = np.zeros(len(d), int); prev3 = np.zeros(len(d), int); pos = np.zeros(len(d), int)
    for _, ix in d.groupby("entity_id", sort=False).indices.items():
        nw = es.first_visits(d[mcol].to_numpy()[ix]); new[ix] = nw; s[ix] = es.state_labels(nw, lab[ix]); pos[ix] = np.arange(len(ix))
        c = np.concatenate([[0], np.cumsum(nw)]); i = np.arange(len(ix)); prev3[ix] = c[i] - c[np.maximum(i - 3, 0)]
    out = pd.DataFrame(dict(fraud=lab, new=new, s=s, prev3=prev3, pos=pos, la=np.log1p(pd.to_numeric(d[acol], errors="coerce").clip(lower=0).fillna(0)),
                            lg=np.log1p(pd.to_numeric(d.gap, errors="coerce").clip(lower=0).fillna(0)), category=d.category.astype(str).to_numpy(),
                            chan=(d.use_chip.astype(str).to_numpy() if "use_chip" in d else "")))
    return out[out.pos >= es.MIN_POS]


def describe(r, cats):
    n = r[r.fraud.eq(0)]; a = n[n.s.eq(1)]; b = n[n.s.eq(0)]; f = r[r.fraud.eq(1)]; nn = n[n.new.eq(1)]
    runs = (n.s.diff().ne(0)).cumsum()[n.s.eq(1)].value_counts()
    res = dict(share=float(n.s.mean()), run_length=float(runs.mean()) if len(runs) else 0.0, first_in=float(a.new.mean()), first_out=float(b.new.mean()),
               log_amount_in=float(a.la.mean()), log_amount_out=float(b.la.mean()), log_amount_sd_in=float(a.la.std()), log_gap_in=float(a.lg.mean()), log_gap_out=float(b.lg.mean()),
               fraud_first=float(f.new.mean()), fraud_prev3_two=float((f.prev3 >= 2).mean()), fraud_log_amount=float(f.la.mean()),
               normal_first_prev3_two=float((nn.prev3 >= 2).mean()), normal_first_log_amount=float(nn.la.mean()))
    for k in sorted(set(r.chan)):
        res[f"chan_{k}_in"] = float(a.chan.eq(k).mean()); res[f"chan_{k}_out"] = float(b.chan.eq(k).mean()); res[f"chan_{k}_fraud"] = float(f.chan.eq(k).mean())
    for c in cats:
        res[f"cat_{c}_in"] = float(a.category.eq(c).mean()); res[f"cat_{c}_out"] = float(b.category.eq(c).mean())
    return res


def cells(frame):
    d = frame.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
    d["y"] = pd.to_numeric(d[[c for c in d.columns if "fraud" in c.lower()][0]], errors="coerce").fillna(0).astype(int)
    d["seen"] = d.duplicated(["entity_id", [c for c in d.columns if "merchant" in c.lower() or "receiver" in c.lower()][0]]).astype(int)
    d["s5"] = d.groupby("entity_id", sort=False).seen.transform(lambda x: x.shift().rolling(5, min_periods=1).sum()).fillna(0).astype(int)
    return d[d.event_index >= es.MIN_POS].groupby(["seen", "s5"]).y.agg(["size", "sum"])


def cell_table(frames):
    t = sum(cells(f) for f in frames)
    return {f"seen{a}_known{b}": dict(share_of_normal=float((r["size"] - r["sum"]) / (t["size"] - t["sum"]).sum()), share_of_fraud=float(r["sum"] / t["sum"].sum()),
                                      fraud_per_1000=float(1000 * r["sum"] / r["size"])) for (a, b), r in t.iterrows()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fit", type=int, default=20261108); ap.add_argument("--tables", type=int, default=4); a = ap.parse_args()
    real = rows(pd.read_parquet(NATIVE / "prepared/train.parquet")); n = real[real.fraud.eq(0)]
    lift = (n[n.s.eq(1)].category.value_counts(normalize=True) / n[n.s.eq(0)].category.value_counts(normalize=True)).dropna()
    big = n[n.s.eq(1)].category.value_counts(normalize=True); cats = list(lift[big.reindex(lift.index).fillna(0) > .01].sort_values(ascending=False).index[:6])
    train = pd.read_parquet(NATIVE / "prepared/train.parquet"); table = {"real_train": describe(real, cats)}; cell = {"real_train": cell_table([train])}
    for arm in ("RA", "GA", "EA"):
        frames = [pd.read_parquet(p) for p in sorted((OUT / "runs" / f"{arm}_{a.fit}").glob("generated_validation_*.parquet"))[:a.tables]]
        got = [describe(rows(f), cats) for f in frames]; cell[arm] = cell_table(frames)
        table[arm] = {k: float(np.mean([g[k] for g in got if k in g])) for k in table["real_train"]} | dict(tables=len(got))
    out = pd.DataFrame(table); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200); print(out.round(4).to_string())
    print(pd.DataFrame({k: {c: v["fraud_per_1000"] for c, v in t.items()} for k, t in cell.items()}).round(2).to_string())
    (REPORTS / f"DIAG_{a.fit}.json").write_text(json.dumps(dict(note="diagnostic, not part of the registered judgement; real train table and generated tables only", tables_per_arm=a.tables, table=table, merchant_feature_cells=cell), indent=1))


if __name__ == "__main__":
    main()
