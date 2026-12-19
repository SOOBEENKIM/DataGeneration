"""C1 (study1_state_first/c1_confirmation_years, FREEZE.md part 2b): REaLTabFormer generation for the TEST customers of one year.

A thin wrapper over scripts/run_realtabformer_ibm.py `prepare_test` and `generate --split test`, exactly as the 2013 sealed test used
them: arms rtf_native (the package's own sampling) and rtf_table (the same fit with the year's transition table deciding the fraud
state first). As in 2013, both arms are given the real window lengths of the test customers.
THIS FILE READS SEALED TEST FILES. It refuses to run without --open-sealed, which is not to be passed before FREEZE.md part 2b is committed.
Run on the server with the realtabformer venv python (NOT ./run), from /home/ssd-990/soobeenkim/DataGeneration:
  environments/realtabformer/bin/python <abs>/study1_state_first/scripts/rtf_year_generate.py --year 2015 --open-sealed prepare_test     (CPU)
  CUDA_VISIBLE_DEVICES=g ... --year 2015 --seed 201501 --open-sealed generate
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rtf_year import YEARS, bind, fit_seeds  # noqa: E402

ARMS = ("rtf_native", "rtf_table")


def gen_seeds(year, seed):
    """ibm_eval_frame_v2 amendment 1 and FREEZE.md part 1: seed = 20261100 + 10 * i + j with i = 10 * (year index 1-4) + fit number."""
    assert seed in fit_seeds(year), seed
    i = 10 * (YEARS.index(year) + 1) + (seed - year * 100)
    return [20261100 + 10 * i + j for j in (0, 1)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--year", type=int, required=True); ap.add_argument("--seed", type=int); ap.add_argument("--open-sealed", action="store_true")
    ap.add_argument("--arms", nargs="*", default=list(ARMS)); ap.add_argument("cmd", choices=["prepare_test", "generate"]); a = ap.parse_args()
    assert a.open_sealed, "this command reads sealed test files: pass --open-sealed, only after FREEZE.md part 2b is committed"
    R = bind(a.year)
    if a.cmd == "prepare_test":
        R.cmd_prepare_test(argparse.Namespace())          # window size fixed at prepare time (from train); builds the test windows once
        R.jdump(dict(year=a.year, opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), experiment="study1_state_first/c1_confirmation_years",
                     note="the `opened` field of PREPARE_TEST.json is a fixed label inside the 2013 code; this file records the real opening"), R.REP / "OPEN_TEST.json")
        return
    assert a.seed is not None and R.TABLE.exists() and (R.PREP / "test_parent.parquet").exists(), "the year's transition table and test windows must exist"
    for arm in a.arms:
        assert arm in ARMS, arm
        R.cmd_generate(argparse.Namespace(arm=arm, fit=a.seed, seeds=gen_seeds(a.year, a.seed), gen_batch=128, split="test"))
    print("RTF_GENERATED", a.year, a.seed, a.arms, json.dumps(gen_seeds(a.year, a.seed)), flush=True)


if __name__ == "__main__":
    main()
