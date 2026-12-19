"""card_place_v1 section 16: REaLTabFormer + the fraud-card part (arm RLf). The fits are those of card_place_rtf.py (not retrained).

  python -I study1_state_first/scripts/card_place_rtf_part.py export                                   # the fitted values of the part, re-indexed by value (no refit; any python)
  artifacts/envs/cmp_models/Scripts/python.exe -I ... generate --seed 20261108                         # the fit's two registered seeds -> stack/gen/RLf_{fit}/
  ... generate --seed 20261108 --gens 20261012 --customers 16 --smoke                                  # implementation check on a few customers (not scored)
Windows are generated in rounds over the window index so that the part's per-customer memory carries over (as the transition state in
scripts/run_realtabformer_ibm.py). Of the development table only the window lengths are used (prepared by card_place_rtf.py prepare).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "artifacts/study1/card_place_v1"; REPORTS = ROOT / "study1_state_first/card_place_v1/reports/rtf"
PARAMS = OUT / "stack/place_state.json"; BY_VALUE = OUT / "stack/place_state_by_value.json"; STATS = OUT / "runs/native_20261108/workspace/ModelStore/tgt-stats/stats.json"
ARM = "RLf"; PARTS = ("fraud", "card"); FRAUD_CARD = OUT / "stack/fraud_card.json"      # section 18: arm RLg = RLf with the first fraud card drawn by usage ** alpha_F


def cmd_export(a):
    p = json.loads(PARAMS.read_text()); codes = json.loads(STATS.read_text())["columns"]["place"]["codes"]; assert len(codes) == p["n_places"] == len(p["fraud_place"])
    fp = {v: float(p["fraud_place"][i]) for v, i in codes.items() if p["fraud_place"][i] > 0}
    d = dict(nu=p["nu"], pos_edges=p["pos_edges"], card_alpha=p["card_alpha"], r_same=p["r_same"], fraud_place_by_value=fp, source=str(PARAMS.relative_to(ROOT)), source_sha256=hashlib.sha256(PARAMS.read_bytes()).hexdigest(),
             note="the values fitted on train customers for the TabularARGN side, re-indexed by value; nothing is refitted")
    BY_VALUE.write_text(json.dumps(d, indent=1)); print("written", BY_VALUE, "fraud places", len(fp), "sum", round(sum(fp.values()), 6), "alpha", d["card_alpha"], "r", round(d["r_same"], 4))


def cmd_generate(a):
    import torch
    from transformers import LogitsProcessorList
    from realtabformer.rtf_sampler import RelationalSampler
    import card_place_rtf as CR
    from benchmarks.rtf_ibm_module import Geometry
    from benchmarks.rtf_card_state import CardGeometry, FraudCardProcessor, empty_state, update_state
    global ARM
    ARM = a.arm; R = CR.bind(); R.mkdirs(); seed = a.seed; assert seed in CR.FITS; device = "cuda"; m, rep = R.load_fit(seed, device); geom = Geometry(m); cg = CardGeometry(geom)
    params = json.loads(BY_VALUE.read_text())
    if ARM == "RLg":
        params["fraud_card_alpha"] = float(json.loads(FRAUD_CARD.read_text())["fraud_card_alpha"])
    print("arm", ARM, "card_alpha", params["card_alpha"], "fraud_card_alpha", params.get("fraud_card_alpha", "as card_alpha"), flush=True); fplaces, lost = cg.fraud_places(params["fraud_place_by_value"]); print("geometry", dict(S=geom.S, cards=cg.card_values, places=cg.P, fraud_place_mass_without_token=lost), flush=True)
    parent = pd.read_parquet(R.PREP / "development_parent.parquet"); wmap = pd.read_parquet(R.PREP / "development_window_map.parquet")
    if a.customers:
        keep = sorted(wmap.entity_id.unique())[:a.customers]; wmap = wmap[wmap.entity_id.isin(keep)]; parent = parent[parent.window_id.isin(wmap.window_id)]
    assert bool(a.smoke) == bool(a.customers or (a.gens and any(g not in CR.GENS[seed] for g in a.gens))), "anything but the registered tables must go to the smoke folder"
    wm = wmap.set_index("window_id"); want = wm["window_rows"]; cols = ["entity_id", "event_index", "gap", "receiver_or_mark", "amount_or_numeric_value", "category", "use_chip", R.LABEL, "card", "place"]
    sampler = RelationalSampler.sampler_from_model(m, device=device); custs = {int(e): i for i, e in enumerate(wm.entity_id.unique())}
    for gs in (a.gens or CR.GENS[seed]):
        dest = (OUT / "rtf/smoke_part" if a.smoke else OUT / "stack/gen") / f"{ARM}_{seed}" / f"generated_validation_{gs}.parquet"
        if dest.exists():
            print("exists; skipping", dest); continue
        R.seed_all(gs); t0 = time.time(); counts, fcard, fplace, nrows = empty_state(len(custs), cg.C); pieces = []; counter = {}; calls = 0
        for w in sorted(wm.window_index.unique()):
            ids = wm.index[wm.window_index.eq(w)]; P = parent[parent.window_id.isin(ids)].sort_values("window_rows", ascending=False)
            for s in range(0, len(P), a.gen_batch):
                Pb = P.iloc[s:s + a.gen_batch]; kw = sampler._get_min_max_length(int(Pb.window_rows.max())); enc = R.encoder_inputs(m, Pb, device)
                ci = [custs[int(wm.loc[i, "entity_id"])] for i in Pb.window_id]
                proc = FraudCardProcessor(geom, cg, params, fplaces, counts[ci].to(device), fcard[ci].to(device), fplace[ci].to(device), nrows[ci].to(device), parts=PARTS)
                kw["top_k"] = 0        # the native top-k is applied inside the processor (it would otherwise truncate the part's distributions)
                samples = sampler._generate(device=torch.device(device), as_numpy=True, constrain_tokens_gen=True, inputs=enc, do_sample=True, suppress_tokens=None, forced_decoder_ids=None,
                                            logits_processor=LogitsProcessorList([proc]), **kw)
                kept = np.asarray([int(wm.loc[i, "window_rows"]) for i in Pb.window_id]); cb = [counts[ci].clone(), fcard[ci].clone(), fplace[ci].clone(), nrows[ci].clone()]
                update_state(samples, kept, geom, cg, *cb); counts[ci], fcard[ci], fplace[ci], nrows[ci] = cb; calls += 1
                for k_, v in proc.counter.items():
                    counter[k_] = counter.get(k_, 0) + v
                df = sampler._processes_sample(samples, m.vocab["decoder"], relate_ids=list(Pb.window_id)); df["_ord"] = df.groupby(level=0).cumcount()
                pieces.append(df[df["_ord"].to_numpy() < np.asarray(df.index.map(want))].drop(columns="_ord"))
            print("window_index", int(w), "windows", len(ids), "rows so far", sum(len(p) for p in pieces), f"{time.time() - t0:.0f}s", flush=True)
        secs = time.time() - t0; syn = pd.concat(pieces).copy(); syn["window_id"] = syn.index.astype("int64"); got = syn.groupby("window_id").size().reindex(want.index).fillna(0).astype(int); mism = int((got != want).sum())
        syn = syn.merge(wmap[["window_id", "entity_id", "window_index"]], on="window_id"); syn["_ord"] = syn.groupby("window_id").cumcount()
        syn = syn.sort_values(["entity_id", "window_index", "_ord"], kind="stable").reset_index(drop=True); syn["event_index"] = syn.groupby("entity_id").cumcount().astype("int64")
        g = pd.to_numeric(syn["gap"], errors="coerce").fillna(0).clip(lower=0).round().astype(float); syn["gap"] = g.where(syn["event_index"] > 0, np.nan)
        syn[R.LABEL] = pd.to_numeric(syn[R.LABEL], errors="coerce").fillna(0).clip(0, 1).astype(int).astype(str).astype(object)
        for c in ("receiver_or_mark", "category", "use_chip", "place"):
            syn[c] = syn[c].astype(str).astype(object)
        syn["card"] = syn["card"].astype(str).str.replace("^c", "", regex=True).astype(object); syn["amount_or_numeric_value"] = pd.to_numeric(syn["amount_or_numeric_value"], errors="coerce").astype(float); syn["entity_id"] = syn["entity_id"].astype("int64")
        res = syn[cols]; dest.parent.mkdir(parents=True, exist_ok=True); res.to_parquet(dest, index=False); y = res[R.LABEL].eq("1"); fr = res[y]
        one = fr.groupby("entity_id").card.nunique().eq(1).mean() if len(fr) else None
        info = dict(arm=ARM, fit_seed=seed, generation_seed=gs, events=int(len(res)), customers=int(res.entity_id.nunique()), frauds=int(y.sum()), fraud_customers=int(fr.entity_id.nunique()), windows=int(len(wmap)), windows_row_count_mismatch=mism,
                    conditioned_on_real_window_lengths=True, mode="rounds_over_window_index_with_memory_carry_over", parts=list(PARTS), top_k_in_processor=True, generate_calls=calls, gen_batch=a.gen_batch, interventions=counter,
                    fraud_customers_on_one_card=None if one is None else float(one), cards_per_customer=float(res.groupby("entity_id").card.nunique().mean()), fraud_place_mass_without_token=lost,
                    params_sha256=hashlib.sha256(BY_VALUE.read_bytes()).hexdigest(), fraud_card_alpha=params.get("fraud_card_alpha"), seconds=round(secs, 1), smoke=bool(a.smoke))
        print("GENERATED", ARM, seed, gs, json.dumps(info), flush=True)
        if not a.smoke:
            REPORTS.mkdir(parents=True, exist_ok=True); p = REPORTS / f"GENERATE_{ARM}_{seed}.json"; old = json.loads(p.read_text()) if p.exists() else []; p.write_text(json.dumps(old + [info], indent=1))
        else:
            (dest.parent / f"generation_{gs}.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["export", "generate"]); ap.add_argument("--seed", type=int, default=20261108); ap.add_argument("--gens", nargs="*", type=int)
    ap.add_argument("--gen-batch", type=int, default=128); ap.add_argument("--customers", type=int, default=0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arm", choices=["RLf", "RLg"], default="RLf"); a = ap.parse_args()
    {"export": cmd_export, "generate": cmd_generate}[a.command](a)
