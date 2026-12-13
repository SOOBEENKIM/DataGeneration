"""card_place_v1 section 14: REaLTabFormer (the package's own model and sampling, `rtf_native`) on the task table with the columns card and place.

A thin wrapper over scripts/run_realtabformer_ibm.py: the same code and hyper-parameters as the 2013 fits on the old columns
(relational model, label first in the row, numeric_nparts 2, train_size .9, early stopping patience 5, one timing epoch, then the epoch
cap from the budget), with two more child columns. Runs on this PC with the comparison environment:
  artifacts/envs/cmp_models/Scripts/python.exe -I study1_state_first/scripts/card_place_rtf.py prepare
  ... fit --seed 20261108            (memory trial, timing epoch, then the fit; batch 8 -> 4 -> 2 by the memory trial, effective batch 32 kept)
  ... generate --seed 20261108       (the first two registered generation seeds of that fit)
Only TRAIN customers are used for fitting. Of the development table only the columns entity_id and event_index are read, to give the
model the window lengths of the development customers (as every REaLTabFormer arm of this repository was given); no test file is touched.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "artifacts/study1/card_place_v1"; SRC = OUT / "task/prepared"; RTF = OUT / "rtf"
REPORTS = ROOT / "study1_state_first/card_place_v1/reports/rtf"
FITS = (20261108, 20261109, 20261110, 20261111, 20261112)       # the third fit: PROTOCOL section 15 (2026-12-06); runs 4 and 5: section 20 (2026-12-13)
GENS = {fs: [20261100 + 10 * i + j for j in range(2)] for i, fs in enumerate(FITS)}        # the first two registered seeds of each fit
EXTRA = ["card", "place"]
BATCHES = (8, 4, 2); EFFECTIVE = 32          # batch x gradient accumulation (the package default 8 x 4), kept at 32 whatever batch fits
TRIAL_STEPS = 20; MEMORY_SHARE = .95; BUDGET_S = 12 * 3600      # PROTOCOL section 14: memory trial and the time budget of a fit on this PC


def bind():
    import run_realtabformer_ibm as R
    R.SRC = SRC; R.OUT = RTF
    R.PREP, R.FIT, R.HEADS, R.RUNS, R.LOGS, R.REP = (RTF / d for d in ("prepared", "fit", "heads", "runs", "logs", "report"))
    R.CHILD_COLS = list(R.CHILD_COLS) + EXTRA; R.WINDOW_CANDIDATES = [60, 50, 40, 30]
    return R


def windows(R, split, window, lengths_only=False):
    """As R.build_windows, with the columns card and place. lengths_only: read entity_id and event_index only (development)."""
    ev = pd.read_parquet(SRC / f"{split}.parquet", columns=["entity_id", "event_index"] if lengths_only else None)
    ev = ev.sort_values(["entity_id", "event_index"]).reset_index(drop=True); ctx = pd.read_parquet(SRC / f"{split}_context.parquet").set_index("customer_id")
    ev["pos"] = ev.groupby("entity_id").cumcount(); ev["window_index"] = ev["pos"] // window
    keys = ev[["entity_id", "window_index"]].drop_duplicates().reset_index(drop=True); keys["window_id"] = np.arange(len(keys))
    ev = ev.merge(keys, on=["entity_id", "window_index"], how="left"); child = None
    if not lengths_only:
        child = pd.DataFrame({"window_id": ev["window_id"].astype("int64"), R.LABEL: ev[R.LABEL].astype(int), "gap": ev["gap"].fillna(0).round().astype("int64"),
                              "receiver_or_mark": ev["receiver_or_mark"].astype(str), "amount_or_numeric_value": ev["amount_or_numeric_value"].astype(float).round(2),
                              "category": ev["category"].astype(str), "use_chip": ev["use_chip"].astype(str), "card": "c" + ev["card"].astype(str), "place": ev["place"].astype(str)})[R.CHILD_COLS]
    n = ev.groupby("window_id").size().rename("window_rows"); parent = keys.merge(n, left_on="window_id", right_index=True)
    parent = pd.concat([parent.reset_index(drop=True), ctx.loc[parent["entity_id"], R.PARENT_STATIC].reset_index(drop=True)], axis=1)
    wmap = parent[["window_id", "entity_id", "window_index", "window_rows"]].copy()
    return child, parent[["window_id"] + R.PARENT_STATIC + ["window_index", "window_rows"]], wmap


def cmd_prepare(a):
    R = bind(); R.mkdirs(); REPORTS.mkdir(parents=True, exist_ok=True)
    if (R.REP / "PREPARE.json").exists():
        print("PREPARE.json exists; skipping"); return
    info = dict(candidates=R.WINDOW_CANDIDATES, decoder_limit=R.DECODER_LIMIT, child_columns=R.CHILD_COLS, measurements={}); chosen = None
    for window in R.WINDOW_CANDIDATES:      # the mechanical rule of the 2013 runner: the largest window whose longest training sequence fits the decoder
        child, parent, _ = windows(R, "train", window); ds = R.relational_dataset(child, parent, None)
        lens = np.array(ds.map(lambda e: dict(L=len(e["labels"])))["L"]); omax = int(lens.max()) + 16
        info["measurements"][str(window)] = dict(windows=int(len(parent)), max_label_tokens=int(lens.max()), output_max_length=omax, fits_limit=bool(omax <= R.DECODER_LIMIT)); print(window, info["measurements"][str(window)], flush=True)
        if omax <= R.DECODER_LIMIT:
            chosen = window; break
    assert chosen is not None, "no window candidate fits the decoder limit"
    info["window"] = chosen; info["output_max_length"] = info["measurements"][str(chosen)]["output_max_length"]
    child, parent, wmap = windows(R, "train", chosen)
    child.to_parquet(R.PREP / "train_child.parquet", index=False); parent.to_parquet(R.PREP / "train_parent.parquet", index=False); wmap.to_parquet(R.PREP / "train_window_map.parquet", index=False)
    info["train"] = dict(customers=int(wmap.entity_id.nunique()), windows=int(len(parent)), rows=int(len(child)))
    _, parent, wmap = windows(R, "validation", chosen, lengths_only=True)        # lengths only: no development event value is read
    parent.to_parquet(R.PREP / "development_parent.parquet", index=False); wmap.to_parquet(R.PREP / "development_window_map.parquet", index=False)
    info["development"] = dict(customers=int(wmap.entity_id.nunique()), windows=int(len(parent)), rows=int(wmap.window_rows.sum()), read="entity_id and event_index only")
    R.jdump(info, R.REP / "PREPARE.json"); R.jdump(info, REPORTS / "PREPARE.json"); print(json.dumps({k: v for k, v in info.items() if k != "measurements"}, indent=1))


def cmd_fit(a):
    import gc
    import torch
    R = bind(); R.mkdirs(); REPORTS.mkdir(parents=True, exist_ok=True); seed = a.seed; assert seed in FITS; base = R.fit_dirs(seed); base.mkdir(parents=True, exist_ok=True)
    rep = R.REP / f"FIT_{seed}.json"
    if rep.exists():
        print("FIT exists; skipping", seed); return
    omax = json.loads((R.REP / "PREPARE.json").read_text())["output_max_length"]; state = dict(batch=None, extra={}); total = torch.cuda.get_device_properties(0).total_memory

    def make_model(epochs, ckpt, omax_, seed_, base_):        # the model of the 2013 runner; the effective batch stays 32 (batch x gradient accumulation)
        from realtabformer import REaLTabFormer
        return REaLTabFormer(model_type="relational", numeric_nparts=2, output_max_length=omax_, epochs=epochs, batch_size=state["batch"], train_size=0.9, early_stopping_patience=5, random_state=seed_,
                             checkpoints_dir=str(ckpt), samples_save_dir=str(base_ / "samples"), full_save_dir=str(base_ / "full"), gradient_accumulation_steps=EFFECTIVE // state["batch"], **state["extra"])
    R.make_model = make_model; timing_p = R.REP / f"TIMING_{seed}.json"
    if not timing_p.exists():
        trial = []
        for b in BATCHES:       # memory trial of TRIAL_STEPS optimizer steps: the largest batch that stays inside the card's own memory
            state["batch"] = b; state["extra"] = dict(max_steps=TRIAL_STEPS); torch.cuda.reset_peak_memory_stats(); ok = True; t0 = time.time()
            try:
                m, tr, secs, dropped, npar = R.run_fit(1, base / "ckpt_trial", omax, seed, base); del m, tr
            except torch.OutOfMemoryError:
                ok = False
            peak = int(torch.cuda.max_memory_reserved()); gc.collect(); torch.cuda.empty_cache(); fits = bool(ok and peak <= MEMORY_SHARE * total)
            trial.append(dict(batch=b, out_of_memory=not ok, peak_reserved_bytes=peak, device_bytes=int(total), fits=fits, seconds=round(time.time() - t0, 1))); print("== memory trial", trial[-1], flush=True)
            if fits:
                break
        else:
            R.jdump(dict(trial=trial, result="no registered batch size fits this GPU"), REPORTS / f"TRIAL_FAILED_{seed}.json"); raise SystemExit("no registered batch size fits this GPU")
        state["extra"] = {}; print(f"== timing run: epochs=1 batch={state['batch']}", flush=True); m, tr, secs, dropped, npar = R.run_fit(1, base / "ckpt_timing", omax, seed, base); steps = tr.state.global_step; del m, tr; gc.collect(); torch.cuda.empty_cache()
        cap = int(max(1, min(R.MAX_EPOCHS, math.floor(BUDGET_S / secs))))
        R.jdump(dict(epoch_seconds=secs, global_steps_one_epoch=steps, budget_seconds=BUDGET_S, max_epochs=R.MAX_EPOCHS, epoch_cap=cap, batch_size=state["batch"], gradient_accumulation_steps=EFFECTIVE // state["batch"], memory_trial=trial,
                     output_max_length=omax, parents_dropped=dropped, parents_total=npar, gpu=torch.cuda.get_device_name(0), note="epoch_seconds includes model build / tokenization overhead and periodic eval / checkpoints"), timing_p)
    t = json.loads(timing_p.read_text()); cap = t["epoch_cap"]; state["batch"] = t["batch_size"]; state["extra"] = {}; print(f"== real fit: seed={seed} epochs cap={cap} batch={state['batch']}", flush=True)
    m, tr, secs, dropped, npar = R.run_fit(cap, base / "ckpt_main", omax, seed, base); sig = R.eval_split_signature(tr.eval_dataset) if tr.eval_dataset is not None else None
    R.save_model(m, base / "model"); d = R.fit_summary(tr.state, m, secs, dropped, npar, cap, omax, dict(eval_split=sig, batch_size=state["batch"], gradient_accumulation_steps=EFFECTIVE // state["batch"])); d["model_dir"] = str(base / "model" / m.experiment_id)
    R.jdump(d, rep); R.jdump({k: v for k, v in d.items() if k != "log_history"} | dict(timing=t), REPORTS / f"FIT_{seed}.json"); print("saved", d["model_dir"], flush=True)


def cmd_generate(a):
    R = bind(); R.mkdirs(); seed = a.seed; assert seed in FITS; m, rep = R.load_fit(seed, "cuda")
    parent = pd.read_parquet(R.PREP / "development_parent.parquet"); wmap = pd.read_parquet(R.PREP / "development_window_map.parquet"); want = wmap.set_index("window_id")["window_rows"]
    ref = pd.read_parquet(SRC / "train.parquet").head(5); cols = ["entity_id", "event_index", "gap", "receiver_or_mark", "amount_or_numeric_value", "category", "use_chip", R.LABEL, "card", "place"]; res_log = []       # column order of the other arms' tables
    for gs in (a.gens or GENS[seed]):
        dest = OUT / "stack/gen" / f"R_{seed}" / f"generated_validation_{gs}.parquet"       # where the evaluation looks for arm R
        if dest.exists():
            print("exists; skipping", dest); continue
        R.seed_all(gs); t0 = time.time()
        syn = m.sample(input_unique_ids=parent["window_id"].copy(), input_df=parent.drop(columns="window_id").copy(), related_num="window_rows", gen_batch=a.gen_batch, device="cuda")
        secs = time.time() - t0; syn = syn.copy(); syn["window_id"] = syn.index.astype("int64"); got = syn.groupby("window_id").size().reindex(want.index).fillna(0).astype(int); mism = int((got != want).sum())
        syn = syn.merge(wmap[["window_id", "entity_id", "window_index"]], on="window_id"); syn["_ord"] = syn.groupby("window_id").cumcount(); syn = syn[syn["_ord"] < syn["window_id"].map(want)]
        syn = syn.sort_values(["entity_id", "window_index", "_ord"], kind="stable").reset_index(drop=True); syn["event_index"] = syn.groupby("entity_id").cumcount().astype("int64")
        g = pd.to_numeric(syn["gap"], errors="coerce").fillna(0).clip(lower=0).round().astype(float); syn["gap"] = g.where(syn["event_index"] > 0, np.nan)
        syn[R.LABEL] = pd.to_numeric(syn[R.LABEL], errors="coerce").fillna(0).clip(0, 1).astype(int).astype(str).astype(object)
        for c in ("receiver_or_mark", "category", "use_chip", "place"):
            syn[c] = syn[c].astype(str).astype(object)
        syn["card"] = syn["card"].astype(str).str.replace("^c", "", regex=True).astype(object); syn["amount_or_numeric_value"] = pd.to_numeric(syn["amount_or_numeric_value"], errors="coerce").astype(float); syn["entity_id"] = syn["entity_id"].astype("int64")
        res = syn[cols]; assert list(res.columns) == [c for c in cols] and set(ref.columns) == set(cols); dest.parent.mkdir(parents=True, exist_ok=True); res.to_parquet(dest, index=False)
        y = res[R.LABEL].eq("1"); info = dict(arm="R", fit_seed=seed, generation_seed=gs, events=int(len(res)), customers=int(res.entity_id.nunique()), frauds=int(y.sum()), fraud_customers=int(res.entity_id[y].nunique()),
                                             windows=int(len(wmap)), windows_row_count_mismatch=mism, conditioned_on_real_window_lengths=True, mode="package_sample_window_independent", seconds=round(secs, 1))
        res_log.append(info); print("GENERATED R", seed, gs, json.dumps(info), flush=True)
        REPORTS.mkdir(parents=True, exist_ok=True); p = REPORTS / f"GENERATE_{seed}.json"; old = json.loads(p.read_text()) if p.exists() else []; p.write_text(json.dumps(old + [info], indent=1))       # written per table (2026-12-06: the list was never created and the run stopped after the first table of each fit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "fit", "generate"]); ap.add_argument("--seed", type=int, default=FITS[0]); ap.add_argument("--gens", nargs="*", type=int)
    ap.add_argument("--gen-batch", type=int, default=128); a = ap.parse_args(); {"prepare": cmd_prepare, "fit": cmd_fit, "generate": cmd_generate}[a.command](a)
