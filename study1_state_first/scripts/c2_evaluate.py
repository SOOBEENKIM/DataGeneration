"""C2 (study1_state_first/c2_other_families/PROTOCOL.md §4 step 2): utility of the 2013 feasibility generations on the 2013 DEV customers.

Uses the scoring function of C1 (scripts/c1_evaluate.py `score_tables`) unchanged. Detectors D1-D3 only: the held-out detectors D4 and D5
are not applied to synthetic tables before the sealed confirmation years have been opened. The ceiling and the adopted stack's values on
the same development customers are the stored ones of the C1 implementation check (reports/check2013/CHECK_EVALUATION.json).
The value reported here is NOT used to change any rule of the protocol. No sealed file is read.
    ./run python <abs>/study1_state_first/scripts/c2_evaluate.py pilot2013
(The confirmation-year evaluation is added at the C2 freeze; it reuses the stored C1 scores and resamples.)
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from argn_year import ROOT, Layout, write  # noqa: E402
import pandas as pd
from c1_evaluate import score_tables  # noqa: E402

OUT = ROOT / "artifacts/study1/c2_other_families"; REP = ROOT / "study1_state_first/c2_other_families/reports"; MODELS = {"ctgan": 1, "cpar": 2, "tad": 3}


def pilot2013(jobs, threads):
    L = Layout(2013); rows = []
    for m in MODELS:
        for p in sorted((OUT / "2013" / m).glob("fit_*/generated_validation_*.parquet")):
            rows.append(dict(kind="generation", arm=m, fit=int(p.parent.name.split("_")[1]), gen=int(p.stem.split("_")[-1]), path=str(p)))
    assert rows, "no feasibility generation found"; reg = pd.DataFrame(rows)
    m, info = score_tables(reg, L.prep / "validation.parquet", OUT / "2013/eval", ["D1", "D2", "D3"], {"D1", "D2", "D3"}, jobs, threads)
    ref = json.loads((ROOT / "study1_state_first/c1_confirmation_years/reports/check2013/CHECK_EVALUATION.json").read_text())
    gen = {}
    for p in reg.path:
        g = pd.read_parquet(p); lab = g.event_is_fraud.astype(str).eq("1"); n = g.groupby("entity_id").size()
        gen[Path(p).parent.parent.name + "|" + Path(p).stem] = dict(events=int(len(g)), customers=int(g.entity_id.nunique()), frauds=int(lab.sum()), fraud_customers=int(g[lab].entity_id.nunique()),
                                                                 rows_per_customer=[int(n.min()), float(n.median()), int(n.max())], distinct_merchants=int(g.receiver_or_mark.nunique()))
    res = dict(note="2013 development customers; feasibility only; not used to change any rule; D4 and D5 not applied to synthetic tables", info={k: v for k, v in info.items() if k != "feature_vocabulary"},
               auprc={d: {a: float(v) for a, v in m[m.detector.eq(d)].groupby("arm").auprc.mean().items()} for d in ("D1", "D2", "D3")},
               untrained_tables={a: int((~g.trained.astype(bool)).sum()) for a, g in m[m.detector.eq("D1")].groupby("arm")},
               reference_same_customers={d: ref[d]["mean_auprc"] for d in ("D1", "D2", "D3")}, generations=gen)
    write(REP / "PILOT_2013.json", res); m.to_csv(REP / "PILOT_2013_METRICS.csv", index=False); print(json.dumps({k: res[k] for k in ("auprc", "untrained_tables", "reference_same_customers")}, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["pilot2013"]); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
    pilot2013(a.jobs, a.threads)
