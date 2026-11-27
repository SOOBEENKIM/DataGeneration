"""C1 (study1_state_first/c1_confirmation_years): REaLTabFormer on one confirmation year.

A thin wrapper over scripts/run_realtabformer_ibm.py: the same code and hyper-parameters as the 2013 fits, with the data
source and the output folder pointed at one confirmation year. Only that year's TRAIN and VALIDATION customers are read
here; nothing in this file touches a test file.
Run on the server with the realtabformer venv python (NOT ./run), from /home/ssd-990/soobeenkim/DataGeneration:
  environments/realtabformer/bin/python <abs>/study1_state_first/scripts/rtf_year.py --year 2015 prepare
  CUDA_VISIBLE_DEVICES=1 ... --year 2015 fit --seed 201501
  ... --year 2015 cleanup --seed 201501      (after the fit: check the saved model, then delete that fit's training checkpoints)
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

WS = Path("/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first")
sys.path.insert(0, str(WS / "scripts"))
YEARS = (2015, 2016, 2018, 2019)
ROOT_OUT = WS / "artifacts/study1/c1_confirmation_years"
MIN_MODEL_BYTES = 100 * 2 ** 20      # the 2013 saved models are about 465 MB


def fit_seeds(year):
    """Registered in FREEZE.md: four fits per year, seed = year * 100 + fit number."""
    return [year * 100 + f for f in (1, 2, 3, 4)]


def bind(year):
    """Point the 2013 runner's module-level paths at one confirmation year."""
    assert year in YEARS, year
    import run_realtabformer_ibm as R
    R.SRC = WS / f"artifacts/ibm_years_v2/{year}/prepared"
    R.OUT = ROOT_OUT / str(year) / "rtf"
    R.PREP, R.FIT, R.HEADS, R.RUNS, R.LOGS, R.REP = (R.OUT / d for d in ("prepared", "fit", "heads", "runs", "logs", "report"))
    R.TABLE = ROOT_OUT / str(year) / "transition_table.json"
    assert R.SRC.exists() and (R.SRC / "train.parquet").exists(), R.SRC
    return R


def size(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) if Path(p).exists() else 0


def cleanup(R, year, seed):
    """User decision 2026-11-27: once a fit has finished and its final model is saved, delete that fit's training
    checkpoints (ckpt_timing, ckpt_main). Nothing outside this fit's own folder is touched."""
    rep = R.REP / f"FIT_{seed}.json"; done = R.REP / f"CLEANUP_{seed}.json"
    if done.exists():
        print("cleanup already recorded", seed); return
    assert rep.exists(), f"fit {seed} has no FIT report; nothing is deleted"
    d = json.loads(rep.read_text()); model = Path(d["model_dir"]); base = R.FIT / f"fit_{seed}"
    assert str(base).startswith(str(ROOT_OUT)) and base.name == f"fit_{seed}" and str(model).startswith(str(base / "model")), (base, model)
    files = {f.name: f.stat().st_size for f in model.iterdir() if f.is_file()} if model.exists() else {}
    assert files and max(files.values()) >= MIN_MODEL_BYTES, f"saved model missing or too small: {files}; nothing is deleted"
    removed = {}
    for name in ("ckpt_timing", "ckpt_main"):
        p = base / name
        if p.exists():
            removed[name] = size(p); shutil.rmtree(p)
    R.jdump(dict(year=year, seed=seed, model_dir=str(model), model_files=files, removed_bytes=removed, kept=[x.name for x in base.iterdir()],
                 rule="user decision 2026-11-27: delete only this fit's training checkpoints after the final model is saved",
                 time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), done)
    print("cleaned", seed, {k: round(v / 2 ** 30, 2) for k, v in removed.items()}, "GB; model", {k: round(v / 2 ** 20) for k, v in files.items()}, "MB", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--year", type=int, required=True); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for name in ("fit", "cleanup"):
        s = sub.add_parser(name); s.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(); R = bind(a.year)
    if a.cmd == "prepare":
        R.cmd_prepare(argparse.Namespace())
        assert not (R.PREP / "test_parent.parquet").exists()
    else:
        assert a.seed in fit_seeds(a.year), f"seed {a.seed} is not a registered fit seed of {a.year}: {fit_seeds(a.year)}"
        if a.cmd == "fit":
            R.cmd_fit(argparse.Namespace(seed=a.seed, recover=False))
        else:
            cleanup(R, a.year, a.seed)


if __name__ == "__main__":
    main()
