"""C1 (study1_state_first/c1_confirmation_years, FREEZE.md part 2b): the fidelity side of the registered evaluation of one year —
stage-1 metrics, fraud-structure metrics and merchant-attribute consistency (ibm_eval_frame_v2 §2), reported next to the utility.

The measures are the 2013 ones, called without copying them: scripts/run_rare_state_persistence.py and scripts/run_fraud_structure.py
are run with their dataset description replaced by this year's (real test, real train, the registered generations), and the consistency
measure of scripts/run_ibm_merchant_attr.py is called directly. Floors are train subsets of the test size (200 draws, the 2013 seeds).
THIS FILE READS THE SEALED TEST EVENTS of the year: --open-sealed, only after FREEZE.md part 2b is committed.
  ./run python <abs>/study1_state_first/scripts/c1_fidelity.py --year 2015 --open-sealed
  ./run python ... --year 2013 --check      (implementation check on 2013 DEV: the stored values of the 24 generations of the adopted stack)
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from argn_year import ROOT, YEARS, A13, REPORTS, Layout, write  # noqa: E402
import numpy as np
import pandas as pd

NUMERIC = ["cards_before", "events_per_year_before", "first_year"]


def stamps(prepared, roles, splits, year):
    """Absolute timestamps of the year's window (scripts/run_fraud_structure.py `ibm_timestamps`, with the year as a parameter)."""
    keep = roles[roles.split.isin(list(splits))]; raw = pd.read_parquet(A13 / "ibm_tabformer_v1/raw_events.parquet", columns=["user", "year", "timestamp"])
    raw = raw[raw.year.eq(year) & raw.user.isin(keep.user)].sort_values(["user", "timestamp"], kind="stable"); raw["event_index"] = raw.groupby("user", sort=False).cumcount()
    raw = raw.merge(keep[["user", "customer_id"]], on="user").rename(columns={"customer_id": "entity_id"})
    m = prepared.merge(raw[["entity_id", "event_index", "timestamp"]], on=["entity_id", "event_index"], how="left", validate="one_to_one"); assert m.timestamp.notna().all(), "timestamp join incomplete"
    chk = m.sort_values(["entity_id", "event_index"]); dt = chk.groupby("entity_id").timestamp.diff(); assert np.nanmax(np.abs(dt.to_numpy() - chk.gap.to_numpy())) < 1, "gap/timestamp mismatch"
    return m


def run(L, year, split, reg, out, stage1_args, structure_args):
    """reg: arm / fit / gen / path of the generations. Outputs under `out`/{stage1,structure}/ and `out`/CONSISTENCY.json."""
    import run_rare_state_persistence as RSP
    import run_fraud_structure as FS
    import run_ibm_merchant_attr as MA
    out = Path(out); real_path = L.prep / f"{split}.parquet"; train_path = L.prep / "train.parquet"
    n_test = int(pd.read_parquet(real_path, columns=["entity_id"]).entity_id.nunique()); n_train = int(pd.read_parquet(train_path, columns=["entity_id"]).entity_id.nunique())
    # 1. stage-1 metrics
    reg1 = pd.DataFrame(dict(family="c1", model=reg.arm, fit_seed=reg.fit, generation_seed=reg.gen, path=reg.path))
    RSP.dataset = lambda name: dict(real_dev=real_path, real_train=train_path, out=out / "stage1", registry=lambda: reg1, n_dev=n_test, n_train=n_train)
    sys.argv = ["run_rare_state_persistence.py", "--dataset", "ibm_test", *stage1_args]; RSP.main()
    # 2. fraud-structure metrics (needs calendar time: the year's raw timestamps of the train and evaluation customers)
    roles = pd.read_parquet(L.prep / "roles.parquet"); both = ("train", split)
    train = stamps(pd.read_parquet(train_path), roles, both, year); real = stamps(pd.read_parquet(real_path), roles, both, year)
    ctx = pd.concat([pd.read_parquet(L.prep / "train_context.parquet"), pd.read_parquet(L.prep / f"{split}_context.parquet")])
    gens = [dict(model=r.arm, role="c1", fit=int(r.fit), draw=int(r.gen), path=Path(r.path)) for r in reg.itertuples()]
    FS.dataset = lambda name: dict(train=train, dev=real, ctx=ctx, numeric=NUMERIC, gens=gens, n_dev=n_test, n_train=n_train, sources=dict(train=str(train_path), dev=str(real_path)))
    stage = out / "_stage"; FS.ROOT = stage; sys.argv = ["run_fraud_structure.py", "--dataset", "ibm_test", *structure_args]; FS.main()      # the 2013 script writes below ROOT; ROOT is a scratch folder here
    (out / "structure").mkdir(parents=True, exist_ok=True)
    for f in (stage / "docs/ibm_sealed_test_v1/structure").iterdir():
        shutil.move(str(f), str(out / "structure" / f.name))
    shutil.rmtree(stage)
    # 3. merchant-attribute consistency (modal category / channel of each merchant from the year's train)
    MA.NATIVE = L.prep.parent; att = MA.merchant_attributes(); rows = {f"real_{split}": MA.consistency(pd.read_parquet(real_path), att)}
    for arm, g in reg.groupby("arm", sort=False):
        per = [dict(MA.consistency(pd.read_parquet(r.path), att), fit=int(r.fit), seed=int(r.gen)) for r in g.itertuples()]
        rows[arm] = dict(mean={nm: {k: float(np.mean([p[nm][k] for p in per])) for k in per[0][nm]} for nm in ("normal", "fraud")}, generations=per)
    write(out / "CONSISTENCY.json", rows)


def check2013():
    L = Layout(2013); runs = A13 / "ibm_normal_impl_v1/runs"; out = L.out / "fidelity"; docs = ROOT / "docs/ibm_normal_impl_v1/a1"
    seeds = {20261108: [*range(20261100, 20261104), *range(20261200, 20261208)], 20261109: [*range(20261110, 20261114), *range(20261300, 20261308)]}
    reg = pd.DataFrame([dict(arm="RA", fit=fs, gen=gs, path=str(runs / f"RA_{fs}" / f"generated_validation_{gs}.parquet")) for fs in seeds for gs in seeds[fs]])
    run(L, 2013, "validation", reg, out, ["--skip-floor"], ["--floor-draws", "2"]); res = {}
    for name, new, old, keys in (("stage1", out / "stage1/ALL_GENERATIONS.csv", docs / "stage1/ALL_GENERATIONS.csv", ["fit_seed", "generation_seed"]),
                                 ("structure", out / "structure/GENERATIONS.csv", docs / "structure/GENERATIONS.csv", ["fit_seed", "generation_seed"])):
        a = pd.read_csv(new); b = pd.read_csv(old); a = a[a.model.eq("RA")].sort_values(keys).reset_index(drop=True); b = b[b.model.eq("RA")].sort_values(keys).reset_index(drop=True)
        cols = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c]) and c not in keys]; assert len(a) == len(b) == 24 and len(cols) > 5
        d = (a[cols].astype(float) - b[cols].astype(float)).abs(); both_nan = a[cols].isna() & b[cols].isna()
        res[name] = dict(generations=24, columns=len(cols), max_abs_diff=float(d.where(~both_nan, 0).max().max()), nan_pattern_equal=bool((a[cols].isna() == b[cols].isna()).all().all()))
    res["all_reproduced"] = bool(all(v["max_abs_diff"] < 1e-9 and v["nan_pattern_equal"] for v in res.values())); write(L.rep / "CHECK_FIDELITY.json", res); print("CHECK", json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--year", type=int, required=True); ap.add_argument("--open-sealed", action="store_true"); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    if a.year == 2013:
        assert a.check, "2013 is used for the implementation check only"; check2013()
    else:
        assert a.year in YEARS and a.open_sealed, "this reads the year's sealed test events: pass --open-sealed, only after FREEZE.md part 2b is committed"
        from c1_evaluate import registry
        L = Layout(a.year); reg = registry(L); reg = reg[reg.kind.eq("generation")][["arm", "fit", "gen", "path"]].reset_index(drop=True); assert all(Path(p).exists() for p in reg.path)
        out = REPORTS / "eval" / str(a.year) / "fidelity"; run(L, a.year, "test", reg, out, [], [])
        for junk in ("stage1/HAZARD_BY_AGE_BAND.csv",):      # per-generation hazard table: large; kept on the server only
            p = out / junk
            if p.exists():
                p.rename(L.out / "eval" / p.name)
