"""card_place_v1, step 2a (PROTOCOL.md, section added 2026-12-02): the adopted stack rebuilt on the fits with the card and place columns.

The same functions as the confirmation-year pipeline (argn_year.py: train-estimated tables, fraud-only output heads on the frozen fit);
only the data folder and the output folder change. Reads TRAIN customers only. Nothing is generated here.
    python -I study1_state_first/scripts/card_place_stack.py setup        # copies the prepared folder into the layout the pipeline expects
    python -I ... tables                                                  # CPU: every train-estimated table of the adopted stack
    python -I ... heads --seed 20261108                                   # GPU: fraud-only output heads `routed_subst` on that fit
"""
import argparse, logging, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import win_engine_shim  # noqa: E402
win_engine_shim.apply()
import argn_year as ay  # noqa: E402
from argn_year import ROOT  # noqa: E402

OUT = ROOT / "artifacts/study1/card_place_v1"; OUT13 = ROOT / "artifacts/ibm_tabformer_v1"; FITS = [20261108, 20261109]


class Layout(ay.Layout):
    def __init__(self):
        self.year = "2013_card_place"; self.prep = OUT / "task/prepared"; self.out = OUT / "stack"; self.fits = list(FITS); self.runs = OUT / "runs"
        self.table = self.out / "transition_table.json"; self.parts = self.out / "argn/parts"; self.rep = ROOT / "study1_state_first/card_place_v1/reports/stack"


def cmd_setup():
    dest = OUT / "task/prepared"; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copytree(OUT / "prep", dest)
    for name in ("train_context.parquet", "validation_context.parquet"):      # static customer variables only; no development event row
        shutil.copy2(OUT13 / "prepared" / name, dest / name)
    print("prepared layout at", dest, sorted(p.name for p in dest.iterdir()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["setup", "tables", "heads"]); ap.add_argument("--seed", type=int, default=FITS[0]); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.command == "setup":
        cmd_setup()
    elif a.command == "tables":
        ay.cmd_tables(Layout())
    else:
        ay.cmd_heads(Layout(), a.seed)
