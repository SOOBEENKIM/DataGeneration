"""C1 (study1_state_first/c1_confirmation_years, FREEZE.md part 2b): generation of the TabularARGN arms of one fit.

Arms (PROTOCOL.md §2, all from the same native fit and the same generation seeds):
  argn_native   the native model
  argn_S        + the year's transition table (state first) + the fraud-only output heads `routed_subst`          (part S alone)
  v1            + merchant memory with the category / visiting-rate calibration + gap tables + merchant attributes  (2013: `argn_final`, arm B)
  v2            v1 + the gap-conditional stay inside the generator, then the amount decoding stage for normal rows  (2013: arm RA, adopted 2026-11-12)
Every module is the 2013 one (benchmarks/argn_*.py) entered in the 2013 order; every table is the year's train-estimated one written by
argn_year.py. The only non-train input is the CONTEXT file of the split (four static customer variables). Generation runs on the CPU, as
the adopted-stack generations of 2013 did. One process per fit: the engine writes into the fit's own workspace.
  CUDA_VISIBLE_DEVICES= ./run python <abs>/study1_state_first/scripts/argn_year_generate.py --year 2015 --seed 201511 --open-sealed
  CUDA_VISIBLE_DEVICES= ./run python ... --year 2013 --seed 20261108 --check      (implementation check: one 2013 DEV generation of the engine
                                                                                   arm of v2 and its decoding, compared with the stored files)
`--open-sealed` reads the year's test_context.parquet and is not to be used before FREEZE.md part 2b is committed.
"""
import argparse, json, logging, sys, time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from argn_year import ROOT, YEARS, A13, KAPPA, LAM, MERCHANT, Layout, write, digest  # noqa: E402
import numpy as np
import pandas as pd
import torch
import run_ibm_merchant_marginal_v2 as M2  # noqa: E402  (name_rare, type_rates; its NATIVE is redirected to the year below)
from run_ibm_merchant_attr import CORE, seed  # noqa: E402

ARMS = ("argn_native", "argn_S", "v1", "v2")
ENGINE = {"v2": "v2_engine"}                  # v2 is the decoded form of this engine output; the engine output is kept next to it


def gen_seeds(year, fs):
    """ibm_eval_frame_v2 amendment 1: seed = 20261100 + 10 * i + j, no two generations share a seed. FREEZE.md: i = 10 * (year index 1-4)
    + 4 + fit number for the TabularARGN fits (15-19, 25-29, ...; the REaLTabFormer fits use 11-14, 21-24, ...). Every arm of a fit uses
    the same two seeds, as in 2013 (same seed = same sequence lengths and labels in the arms that share the state process)."""
    i = 10 * (YEARS.index(year) + 1) + 4 + (fs - (year * 100 + 10)); assert fs in Layout(year).fits
    return [20261100 + 10 * i + j for j in (0, 1)]


def generate(L, fs, arms, split, seeds, out_dir, heads_file):
    from mostlyai.engine import generate as engine_generate
    from mostlyai.engine._workspace import Workspace
    from benchmarks.argn_generation_module import generation_module
    from benchmarks.argn_routed_heads import attach_routed_heads
    from benchmarks.argn_merchant_memory import merchant_module
    from benchmarks.argn_run_gap import gap_module
    from benchmarks.argn_merchant_attr import attr_module
    from benchmarks.argn_stay import stay_module
    from sim_normal_rows import base_frame, finish
    from sim_normal_rows_v2 import apply_amt3
    rd = lambda p: json.loads(Path(p).read_text())
    table = rd(L.table); mm = rd(L.parts / "merchant_memory.json"); gap_params = rd(L.parts / "gap_tables.json"); T = rd(L.parts / "tables_v2.json"); T["map"] = rd(L.parts / "tables_v3.json")
    cal = rd(L.parts / "calibration.json"); tables = dict(np.load(L.parts / "attr_tables.npz")); state_table = rd(L.parts / "channel_table.json")["table"]
    wsdir = L.wsdir(fs); ws = Workspace(wsdir); stats = ws.tgt_stats.read(); weights = digest(ws.model_tabular_weights_path)
    codes = stats["columns"][MERCHANT]["codes"]; assert mm["n_codes"] == cal["n_codes"] == len(codes), "merchant codes differ between the tables and the fit"
    M2.NATIVE = L.prep.parent; rho = M2.type_rates(cal["categories"], set(map(str, codes.keys())))
    calib = dict(cat_of_m=cal["cat_of_m"], p_cat_novel=cal["p_cat_novel_pos"], rare_no_repeat=True, prior=(KAPPA * rho[np.asarray(cal["cat_of_m"])]).tolist(), lam=LAM)
    ctx = pd.read_parquet(L.prep / f"{split}_context.parquet"); device = "cpu"; head_state = torch.load(heads_file, map_location="cpu")
    for arm in arms:
        name = ENGINE.get(arm, arm); folder = out_dir / f"{name}_{fs}"; folder.mkdir(parents=True, exist_ok=True)
        for gs in seeds:
            dest = folder / f"generated_{split}_{gs}.parquet"
            if not dest.exists():
                seed(gs); t0 = time.monotonic(); infos = {}
                with ExitStack() as st:
                    if arm != "argn_native":
                        infos["base"] = st.enter_context(generation_module(stats, table, label_first=True, head_state=head_state, attach=lambda m: attach_routed_heads(m, stats)))
                    if arm in ("v1", "v2"):
                        infos["merchant"] = st.enter_context(merchant_module(stats, mm, arm="full", calibration=calib))
                        if arm == "v2":
                            infos["stay"] = st.enter_context(stay_module(stats, T["stay"]))
                        infos["gap"] = st.enter_context(gap_module(stats, gap_params, "table_kind"))
                        infos["attr"] = st.enter_context(attr_module(stats, tables, state_table, "attr_all"))
                    engine_generate(ctx_data=ctx, device=device, workspace_dir=wsdir)
                raw = pd.read_parquet(wsdir / "SyntheticData"); d = raw.rename(columns={"customer_id": "entity_id"}).copy()
                d["event_index"] = d.groupby("entity_id", sort=False).cumcount(); d.loc[d.event_index.eq(0), "gap"] = np.nan; d = d[["entity_id", "event_index", *CORE]]; named = 0
                if arm in ("v1", "v2"):
                    d, named = M2.name_rare(d)
                d.to_parquet(dest, index=False); assert digest(ws.model_tabular_weights_path) == weights, "the backbone weights changed"
                lab = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int); prev = lab.groupby(d.entity_id, sort=False).shift()
                facts = dict(year=L.year, arm=name, fit_seed=fs, generation_seed=gs, split=split, device=device, seconds=round(time.monotonic() - t0, 1), events=int(len(d)), customers=int(d.entity_id.nunique()),
                             context_customers=int(len(ctx)), frauds=int(lab.sum()), fraud_customers=int(d[lab.eq(1)].entity_id.nunique()), continuation=float(lab[prev.eq(1)].mean()) if prev.eq(1).any() else None,
                             merchants_per_customer_median=float(d.groupby("entity_id").receiver_or_mark.nunique().median()), rare_rows_named=named, kernel=dict(kappa=KAPPA, lam=LAM) if arm in ("v1", "v2") else None,
                             base_weights_sha256=weights, heads_sha256=digest(heads_file) if arm != "argn_native" else None, modules=infos, sha256=digest(dest))
                write(folder / f"generation_{split}_{gs}.json", facts)
                print(f"GENERATED {name} {fs} {gs}: events={facts['events']} customers={facts['customers']} frauds={facts['frauds']} fraud_customers={facts['fraud_customers']} {facts['seconds']}s", flush=True)
            if arm == "v2":       # amount decoding stage of the adopted stack (scripts/run_ibm_normal_impl.py `decode`), unchanged
                out_p = out_dir / f"v2_{fs}" / f"generated_{split}_{gs}.parquet"
                if out_p.exists():
                    continue
                raw = pd.read_parquet(dest); ref = raw.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
                dd, used = apply_amt3(base_frame(raw), T, np.random.default_rng([20261115, fs, gs])); out = finish(dd, ref); fr = pd.to_numeric(ref.event_is_fraud, errors="coerce").eq(1).to_numpy()
                for col in ("receiver_or_mark", "category", "use_chip", "event_is_fraud"):
                    assert (out[col].astype(str).to_numpy() == ref[col].astype(str).to_numpy()).all(), f"{col} changed"
                assert np.allclose(pd.to_numeric(out.gap, errors="coerce").to_numpy(dtype=float), pd.to_numeric(ref.gap, errors="coerce").to_numpy(dtype=float), equal_nan=True), "gap changed"
                assert np.allclose(pd.to_numeric(out.loc[fr, "amount_or_numeric_value"]).to_numpy(dtype=float), pd.to_numeric(ref.loc[fr, "amount_or_numeric_value"]).to_numpy(dtype=float), equal_nan=True), "fraud amounts changed"
                out_p.parent.mkdir(parents=True, exist_ok=True); out.to_parquet(out_p, index=False)
                write(out_p.parent / f"generation_{split}_{gs}.json", dict(year=L.year, arm="v2", fit_seed=fs, generation_seed=gs, split=split, decoded_from=str(dest), source_sha256=digest(dest), decode=used,
                                                                         events=int(len(out)), frauds=int(fr.sum()), sha256=digest(out_p)))
                print("DECODED v2", fs, gs, used, flush=True)


def check2013(fs):
    """One 2013 DEV generation of the v2 engine arm and its decoding with this code path, compared with the stored arm R / RA files of
    ibm_normal_impl_v1 (same fit, same seed, CPU). Uses the tables re-estimated by `argn_year.py --year 2013 check` and the stored 2013 heads."""
    L = Layout(2013); gs = 20261100 + 10 * L.fits.index(fs); out = L.out / "gen"; stored = A13 / "ibm_normal_impl_v1/runs"
    generate(L, fs, ("v2",), "validation", [gs], out, A13 / "ibm_routed_heads_v1/heads" / f"routed_subst_{fs}" / "heads.pt"); res = dict(fit_seed=fs, generation_seed=gs)
    for mine, theirs in (("v2_engine", "R"), ("v2", "RA")):
        a = pd.read_parquet(out / f"{mine}_{fs}" / f"generated_validation_{gs}.parquet"); b = pd.read_parquet(stored / f"{theirs}_{fs}" / f"generated_validation_{gs}.parquet")
        same = bool(a.shape == b.shape and list(a.columns) == list(b.columns) and all(
            np.allclose(pd.to_numeric(a[c], errors="coerce").to_numpy(dtype=float), pd.to_numeric(b[c], errors="coerce").to_numpy(dtype=float), equal_nan=True) if c in ("gap", "amount_or_numeric_value", "entity_id", "event_index")
            else (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all() for c in a.columns))
        res[f"{mine}_equals_{theirs}"] = same; res[f"{mine}_rows"] = [int(len(a)), int(len(b))]
        res[f"{mine}_frauds"] = [int(pd.to_numeric(x.event_is_fraud, errors="coerce").eq(1).sum()) for x in (a, b)]
    res["all_equal"] = bool(res["v2_engine_equals_R"] and res["v2_equals_RA"]); write(L.rep / f"CHECK_GENERATION_{fs}.json", res); print("CHECK", json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--year", type=int, required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--open-sealed", action="store_true"); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.year == 2013:
        assert a.check, "2013 is used for the implementation check only"; check2013(a.seed)
    else:
        assert a.open_sealed, "generation for a confirmation year reads the sealed test context: pass --open-sealed, only after FREEZE.md part 2b is committed"
        L = Layout(a.year); generate(L, a.seed, a.arms, "test", gen_seeds(a.year, a.seed), L.out / "argn/gen", L.heads(a.seed) / "heads.pt")
