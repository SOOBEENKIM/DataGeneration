"""C1 (study1_state_first/c1_confirmation_years, FREEZE.md part 2a): the TabularARGN side of one confirmation year.

The same functions and settings as the 2013 development stages (benchmarks/argn_*.py, scripts/sim_normal_rows_v2.py); only the data
folder and the output folder change. Every command reads TRAIN customers only: the year's train.parquet and the engine workspace built
from it at preparation time (its internal train / validation split is a split of the train customers). No command in this file reads a
development or a test file, and nothing is generated here.
Run on the server from /home/ssd-990/soobeenkim/DataGeneration:
  ./run python <abs>/study1_state_first/scripts/argn_year.py --year 2015 tables                     (CPU: every train-estimated table of the year)
  CUDA_VISIBLE_DEVICES=g ./run python ... --year 2015 fit --seed 201511                              (native TabularARGN fit, as in 2013)
  CUDA_VISIBLE_DEVICES=g ./run python ... --year 2015 heads --seed 201511                            (fraud-only output heads `routed_subst` on that fit)
  ./run python ... --year 2013 check          (implementation check: the 2013 tables are re-estimated with this code path and compared
                                               with the stored 2013 artefacts; nothing is trained and no 2013 file is changed)
"""
import argparse, importlib.metadata, json, logging, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
for k, v in {"LOKY_MAX_CPU_COUNT": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(k, v)
import numpy as np
import pandas as pd
import torch
from run_ibm_tabformer_argn import CFG, digest, seed  # noqa: E402  (the 2013 configuration, hashing and seeding, unchanged)

YEARS = (2015, 2016, 2018, 2019)
OUT = ROOT / "artifacts/study1/c1_confirmation_years"
REPORTS = ROOT / "study1_state_first/c1_confirmation_years/reports"      # small JSON reports; copied into the repository
A13 = ROOT / "artifacts"                                                 # where the 2013 artefacts live (read-only here)
KAPPA, LAM = 8.0, 1.0                                                    # visiting-rate kernel frozen on 2013 dev (ibm_merchant_marginal_v2)
LABEL, MERCHANT, GAP, CATEGORY, CHANNEL, RARE, ONLINE = "event_is_fraud", "receiver_or_mark", "gap", "category", "use_chip", "_RARE_", "Online Transaction"


def fit_seeds(year):
    """Registered in FREEZE.md part 2a: five fits per year, seed = year * 100 + 10 + fit number (the REaLTabFormer fits use + fit number)."""
    return [year * 100 + 10 + f for f in (1, 2, 3, 4, 5)]


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")


class Layout:
    """Where one year's inputs and outputs are. Year 2013 exists only for the implementation check and for nothing else."""

    def __init__(self, year):
        self.year = year
        if year == 2013:
            self.prep = A13 / "ibm_tabformer_v1/prepared"; self.out = OUT / "check2013"; self.fits = [20261108, 20261109]
            self.runs = A13 / "ibm_tabformer_v1/runs"
        else:
            assert year in YEARS, year
            self.prep = ROOT / f"artifacts/ibm_years_v2/{year}/prepared"; self.out = OUT / str(year); self.fits = fit_seeds(year)
            self.runs = self.out / "argn/runs"
        self.table = self.out / "transition_table.json"          # the same file scripts/rtf_year.py points the REaLTabFormer runner at
        self.parts = self.out / "argn/parts"; self.rep = REPORTS / ("check2013" if year == 2013 else str(year))
        assert (self.prep / "train.parquet").exists() and (self.prep / "child").exists(), self.prep

    def wsdir(self, fs):
        return self.runs / f"native_{fs}" / "workspace"

    def heads(self, fs):
        return self.out / "argn/heads" / f"routed_subst_{fs}"

    def stats(self):
        from mostlyai.engine._workspace import Workspace
        return Workspace(self.prep / "child").tgt_stats.read()     # every fit of the year starts from a copy of this workspace


# ---------------------------------------------------------------- tables (CPU, train only)
def channel_table(train, sha):
    """P(online | fraud row, the row's merchant is new / repeated for the customer), Jeffreys .5 — the same computation as
    `cmd_fit_chan` of scripts/run_realtabformer_ibm.py (that module cannot be imported in this environment)."""
    d = train.sort_values(["entity_id", "event_index"], kind="stable")
    novel = ~d.duplicated(["entity_id", MERCHANT]); on = d[CHANNEL].astype(str).eq(ONLINE); f = pd.to_numeric(d[LABEL], errors="coerce").eq(1); cells = {}
    for name, sel in (("novel", f & novel), ("repeat", f & ~novel)):
        cells[name] = dict(rows=int(sel.sum()), online=int((sel & on).sum()), p_online=float(((sel & on).sum() + 0.5) / (sel.sum() + 1.0)))
    return dict(table=[cells["novel"]["p_online"], cells["repeat"]["p_online"]], order=["novel", "repeat"], cells=cells, smoothing=0.5, normal_rows_online=float(on[~f].mean()), train_sha256=sha)


def cmd_tables(L):
    from mostlyai.engine._workspace import Workspace
    from mostlyai.engine._common import get_cardinalities
    from benchmarks.argn_generation_module import fit_table
    from benchmarks.argn_merchant_memory import fit_merchant_memory
    from benchmarks.argn_merchant_marginal import fit_calibration
    from benchmarks.argn_output_heads import argn_column, _records
    from benchmarks.argn_run_gap import fit_gap_tables
    from benchmarks.argn_merchant_attr import fit_attr_tables
    import sim_normal_rows_v2 as V
    t0 = time.time(); L.parts.mkdir(parents=True, exist_ok=True); L.rep.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(L.prep / "train.parquet"); sha = digest(L.prep / "train.parquet"); stats = L.stats(); card = get_cardinalities(stats); rep = dict(year=L.year, train_sha256=sha)
    # 1. transition table of the fraud state (the state-first part)
    p = fit_table(train); write(L.table, p); t = np.asarray(p["table"])
    rep["transition_table"] = dict(first=p["first"], train_customers=p["train_customers"], train_events=p["train_events"], train_frauds=p["train_frauds"],
                                   p_fraud_after_normal_age1=[float(t[1, 1, 0]), float(t[1, 1, 1])], p_fraud_after_fraud_age1_to_5=t[2, 1:6, 1].round(4).tolist())
    # 2. merchant memory, channel table, category calibration (year level; merchant codes are the workspace's)
    mm = fit_merchant_memory(train, stats); mm.update(train_sha256=sha); write(L.parts / "merchant_memory.json", mm)
    rep["merchant_memory"] = {k: mm[k] for k in ("gate", "lam", "kernel_holdout_logloss", "pi", "pool_merchants", "train_novel_share") if k in mm}
    ch = channel_table(train, sha); write(L.parts / "channel_table.json", ch); rep["channel_table"] = ch["cells"]
    cal = fit_calibration(train, stats); cal.update(train_sha256=sha); cal["adopt_sticky"] = bool(cal["holdout_gain"] >= 0.05); write(L.parts / "calibration.json", cal)
    rep["calibration"] = {k: cal[k] for k in ("holdout_gain", "adopt_sticky", "rare_first_visit_share", "n_codes", "rare_code") if k in cal}
    # 3. gap tables by fraud-run position and merchant attribute tables, from the workspace's encoded train sequences
    ws = Workspace(L.prep / "child"); lk = argn_column(stats, LABEL) + "__cat"; gk = argn_column(stats, GAP) + "__bin"
    keys = dict(label=lk, merchant=argn_column(stats, MERCHANT) + "__cat", category=argn_column(stats, CATEGORY) + "__cat", channel=argn_column(stats, CHANNEL) + "__cat")
    fc = int(stats["columns"][LABEL]["codes"]["1"]); rare = int(stats["columns"][MERCHANT]["codes"][RARE])
    recs = _records(list(ws.encoded_data_trn.fetch_all())[0]) + _records(list(ws.encoded_data_val.fetch_all())[0])
    gap = fit_gap_tables(recs, lk, gk, fc, card[gk]); gap.update(gap_key=gk, bins=stats["columns"][GAP].get("bins"), codes=stats["columns"][GAP].get("codes")); write(L.parts / "gap_tables.json", gap)
    tables, summary = fit_attr_tables(recs, keys, fc, rare, card[keys["merchant"]], card[keys["category"]], card[keys["channel"]]); np.savez_compressed(L.parts / "attr_tables.npz", **tables)
    rep["gap_tables"] = dict(rows=gap["rows"], customers=gap["customers"], n_codes=gap["n_codes"]); rep["attr_tables"] = summary
    # 4. normal-row tables: stay probability by gap, amount pools and the per-category amount map (scripts/sim_normal_rows_v2.py, paths redirected)
    V.PREP, V.TABLES, V.TABLES3, V.DOCS = L.prep, L.parts / "tables_v2.json", L.parts / "tables_v3.json", L.rep
    V.cmd_fit(); V.cmd_fit3()
    rep.update(seconds=round(time.time() - t0, 1), development_or_test_read=False, kernel=dict(kappa=KAPPA, lam=LAM),
               files={f.name: digest(f) for f in sorted([L.table, *L.parts.glob("*.json"), *L.parts.glob("*.npz")])})
    write(L.rep / "TABLES.json", rep); print(json.dumps({k: v for k, v in rep.items() if k != "attr_tables"}, indent=1, default=str)[:4000])


# ---------------------------------------------------------------- fits (GPU, as in 2013)
def cmd_fit(L, fs):
    """Native TabularARGN fit: scripts/run_ibm_tabformer_argn.py `fit --arm native` with the workspace of this year (no dev sampling)."""
    from mostlyai.engine import train
    from mostlyai.engine._workspace import Workspace
    assert L.year != 2013 and fs in L.fits, (L.year, fs)
    assert importlib.metadata.version("mostlyai-engine") == CFG["engine_version"]
    folder = L.wsdir(fs).parent
    if (folder / "FIT.json").exists():
        print("exists; skipping", folder); return
    if folder.exists():          # an attempt that died for an execution reason: kept as it is, never reused
        k = 1
        while folder.with_name(f"{folder.name}.dead{k}").exists():
            k += 1
        folder.rename(folder.with_name(f"{folder.name}.dead{k}")); print("previous attempt kept as", f"{folder.name}.dead{k}", flush=True)
    assert torch.cuda.is_available(), "registered: the fits run on a GPU, as the 2013 fits did"
    folder.mkdir(parents=True, exist_ok=False); wsdir = folder / "workspace"; shutil.copytree(L.prep / "child", wsdir); device = CFG["device"]
    seed(fs); start = time.monotonic()
    write(folder / "START.json", dict(year=L.year, fit_seed=fs, engine=importlib.metadata.version("mostlyai-engine"), device=device, gpu=torch.cuda.get_device_name(0),
                                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), config_sha256=digest(ROOT / "configs/ibm_tabformer_v1.json"), script_sha256=digest(__file__),
                                      max_training_minutes=CFG["max_training_minutes"]))
    train(max_training_time=CFG["max_training_minutes"], device=device, workspace_dir=wsdir)
    out = dict(year=L.year, fit_seed=fs, seconds=time.monotonic() - start, weights_sha256=digest(Workspace(wsdir).model_tabular_weights_path), device=device)
    write(folder / "FIT.json", out); write(L.rep / f"FIT_{fs}.json", out); print("FIT", json.dumps(out), flush=True)


def cmd_heads(L, fs):
    """Fraud-only output heads `routed_subst` on the frozen fit: scripts/run_ibm_routed_heads.py `train --subst`, seed = fit seed."""
    from mostlyai.engine._workspace import Workspace
    from benchmarks.argn_routed_heads import train_routed_heads
    assert L.year != 2013 and fs in L.fits, (L.year, fs)
    folder = L.heads(fs)
    if (folder / "DONE.json").exists():
        print("exists; skipping", folder); return
    assert torch.cuda.is_available(), "registered: the heads are trained on a GPU, as in 2013"
    ws = Workspace(L.wsdir(fs)); before = digest(ws.model_tabular_weights_path)
    meta = train_routed_heads(ws, folder, True, fs, device="cuda", log=lambda s: print(s, flush=True))
    assert digest(ws.model_tabular_weights_path) == before, "the backbone weights changed"
    meta.update(base_weights_sha256=before, heads_sha256=digest(folder / "heads.pt"), base_weights_unchanged=True); write(folder / "TRAIN.json", meta)
    small = {k: v for k, v in meta.items() if k != "head_keys"}; write(L.rep / f"HEADS_{fs}.json", small); write(folder / "DONE.json", dict(heads_sha256=meta["heads_sha256"]))
    print("HEADS", json.dumps({k: meta[k] for k in ("mode", "seed", "epochs", "best_epoch_by_column", "best_val_by_column", "trn_fraud_events", "val_fraud_events", "seconds")}), flush=True)


# ---------------------------------------------------------------- implementation check on 2013 (CPU; compares, changes nothing of 2013)
def _same(a, b, drop=()):
    a = {k: v for k, v in a.items() if k not in drop}; b = {k: v for k, v in b.items() if k not in drop}
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def cmd_check(L):
    from mostlyai.engine._workspace import Workspace
    assert L.year == 2013
    cmd_tables(L); res = {}; rd = lambda p: json.loads(Path(p).read_text())
    res["transition_table"] = _same(rd(L.table), rd(A13 / "ibm_generation_module_v1/transition_table.json"))
    res["merchant_memory"] = _same(rd(L.parts / "merchant_memory.json"), rd(A13 / "ibm_merchant_memory_v1/merchant_memory.json"), drop=("seconds", "stats_fit"))
    res["channel_table"] = _same(rd(L.parts / "channel_table.json"), rd(A13 / "ibm_merchant_memory_v1/channel_table.json"))
    res["calibration"] = _same(rd(L.parts / "calibration.json"), rd(A13 / "ibm_merchant_marginal_v1/calibration.json"), drop=("seconds", "stats_fit"))
    for name in ("tables_v2.json", "tables_v3.json"):
        res[name] = (L.parts / name).read_text() == (A13 / "ibm_normal_rows_v1" / name).read_text()
    new_attr = dict(np.load(L.parts / "attr_tables.npz")); stats = json.dumps(L.stats(), sort_keys=True, default=str)
    for fs in L.fits:
        res[f"gap_tables_{fs}"] = _same(rd(L.parts / "gap_tables.json"), rd(A13 / f"ibm_run_gap_v1/gap_tables_{fs}.json"), drop=("seconds", "fit"))
        old = dict(np.load(A13 / f"ibm_merchant_attr_v1/attr_tables_{fs}.npz"))
        res[f"attr_tables_{fs}"] = bool(set(old) == set(new_attr) and all(np.array_equal(old[k], new_attr[k]) for k in old))
        res[f"workspace_stats_{fs}"] = json.dumps(Workspace(L.wsdir(fs)).tgt_stats.read(), sort_keys=True, default=str) == stats
    res["all_equal"] = bool(all(res.values())); res["note"] = "2013 tables re-estimated with the year code path and compared with the stored 2013 artefacts; train customers only; nothing trained"
    write(L.rep / "CHECK.json", res); print("CHECK", json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--year", type=int, required=True); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables"); sub.add_parser("check")
    for name in ("fit", "heads"):
        sub.add_parser(name).add_argument("--seed", type=int, required=True)
    a = ap.parse_args(); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); L = Layout(a.year)
    {"tables": lambda: cmd_tables(L), "check": lambda: cmd_check(L), "fit": lambda: cmd_fit(L, a.seed), "heads": lambda: cmd_heads(L, a.seed)}[a.cmd]()
