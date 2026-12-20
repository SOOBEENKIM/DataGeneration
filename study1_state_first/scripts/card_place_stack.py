"""card_place_v1, step 2a (PROTOCOL.md, section added 2026-12-02): the adopted stack rebuilt on the fits with the card and place columns.

The same functions as the confirmation-year pipeline (argn_year.py: train-estimated tables, fraud-only output heads on the frozen fit);
only the data folder and the output folder change. Reads TRAIN customers only (generation uses the development customers' static context, as always).
Step 2b: `generate --seed 20261108` and `check` - arm B (adopted stack; card and place from the backbone) and its structure statistics.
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

OUT = ROOT / "artifacts/study1/card_place_v1"; OUT13 = ROOT / "artifacts/ibm_tabformer_v1"; FITS = [20261108, 20261109, 20261110, 20261111, 20261112]; GENS = (20261011, 20261012, 20261013)
FRAUD_TABLES = ROOT / "artifacts/study1/fraud_branch_v1/tables.json"   # the adopted fraud-row tables (same train rows; merchant, category and channel codes of the new fits are identical)


class Layout(ay.Layout):
    def __init__(self):
        self.year = "2013_card_place"; self.prep = OUT / "task/prepared"; self.out = OUT / "stack"; self.fits = list(FITS); self.runs = OUT / "runs"
        self.table = self.out / "transition_table.json"; self.parts = self.out / "argn/parts"; self.rep = ROOT / "study1_state_first/card_place_v1/reports/stack"


def cmd_setup():
    dest = OUT / "task/prepared"; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copytree(OUT / "prep", dest)
    for name in ("train_context.parquet", "validation_context.parquet"):      # static customer variables only; no development event row
        shutil.copy2(OUT13 / "prepared" / name, dest / name)
    print("prepared layout at", dest, sorted(p.name for p in dest.iterdir()))


def generate_one(L, arm, fs, gs, dest, extra=None):
    """One generation of the adopted stack (arm T of fraud_branch_v1, assembled as in fraud_branch_run.generate_one) on a fit with the card and place columns.
    Arm B: nothing touches `card` and `place` (the backbone's own heads produce them). `extra(stack, stats)` may enter further modules (later arms)."""
    import json, time
    from contextlib import ExitStack
    import numpy as np, pandas as pd, torch
    from mostlyai.engine import generate as engine_generate
    from mostlyai.engine._workspace import Workspace
    from benchmarks.argn_generation_module import generation_module
    from benchmarks.argn_routed_heads import attach_routed_heads
    from benchmarks.argn_merchant_memory import merchant_module
    from benchmarks.argn_run_gap import gap_module
    from benchmarks.argn_merchant_attr import attr_module
    from benchmarks.argn_stay import stay_module
    import run_ibm_merchant_marginal_v2 as M2
    from run_ibm_merchant_attr import seed
    from card_place_run import CORE2
    rd = lambda q: json.loads(Path(q).read_text())
    table = rd(L.table); mm = rd(L.parts / "merchant_memory.json"); gap_params = rd(L.parts / "gap_tables.json"); stay = rd(L.parts / "tables_v2.json")["stay"]; cal = rd(L.parts / "calibration.json")
    tables = dict(np.load(L.parts / "attr_tables.npz")); state_table = rd(L.parts / "channel_table.json")["table"]; T = rd(FRAUD_TABLES); assert T["categories"] == cal["categories"], "category order differs from the adopted fraud tables"
    wsdir = L.wsdir(fs); ws = Workspace(wsdir); stats = ws.tgt_stats.read(); weights = ay.digest(ws.model_tabular_weights_path); codes = stats["columns"][ay.MERCHANT]["codes"]
    assert mm["n_codes"] == cal["n_codes"] == len(codes) == len(T["fraud_repeat_weight"]), "merchant codes differ between the tables and the fit"
    M2.NATIVE = L.prep.parent; rho = M2.type_rates(cal["categories"], set(map(str, codes.keys())))
    calib = dict(cat_of_m=cal["cat_of_m"], p_cat_novel=cal["p_cat_novel_pos"], rare_no_repeat=True, prior=(ay.KAPPA * rho[np.asarray(cal["cat_of_m"])]).tolist(), lam=ay.LAM, fraud_repeat_weight=T["fraud_repeat_weight"])
    ctx = pd.read_parquet(L.prep / "validation_context.parquet"); heads_file = L.heads(fs) / "heads.pt"; head_state = torch.load(heads_file, map_location="cpu", weights_only=True)
    seed(gs); t0 = time.monotonic(); infos = {}
    with ExitStack() as st:
        infos["base"] = st.enter_context(generation_module(stats, table, label_first=True, head_state=head_state, attach=lambda m: attach_routed_heads(m, stats)))
        infos["merchant"] = st.enter_context(merchant_module(stats, mm, arm="full", calibration=calib))
        infos["stay"] = st.enter_context(stay_module(stats, stay))
        infos["gap"] = st.enter_context(gap_module(stats, gap_params, "table_kind"))
        infos["attr"] = st.enter_context(attr_module(stats, tables, state_table, "attr_all", fraud_channel_by_category=T["fraud_channel_by_category"]))
        if extra is not None:
            infos["extra"] = extra(st, stats)
        engine_generate(ctx_data=ctx, device="cuda", workspace_dir=wsdir)
    raw = pd.read_parquet(wsdir / "SyntheticData"); d = raw.rename(columns={"customer_id": "entity_id"}).copy(); d["event_index"] = d.groupby("entity_id", sort=False).cumcount(); d.loc[d.event_index.eq(0), "gap"] = np.nan
    d = d[["entity_id", "event_index", *CORE2]]; d, named = M2.name_rare(d); dest.parent.mkdir(parents=True, exist_ok=True); d.to_parquet(dest, index=False); assert ay.digest(ws.model_tabular_weights_path) == weights
    lab = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int); new = ~d.duplicated(["entity_id", "receiver_or_mark"])
    facts = dict(arm=arm, fit_seed=fs, generation_seed=gs, device="cuda", seconds=round(time.monotonic() - t0, 1), events=int(len(d)), customers=int(d.entity_id.nunique()), frauds=int(lab.sum()), fraud_customers=int(d[lab.eq(1)].entity_id.nunique()),
                 merchants_per_customer_median=float(d.groupby("entity_id").receiver_or_mark.nunique().median()), first_visit_rate_normal=float(new[lab.eq(0)].mean()), first_visit_rate_fraud=float(new[lab.eq(1)].mean()) if lab.any() else None,
                 fraud_online=float(d[lab.eq(1)].use_chip.astype(str).eq(ay.ONLINE).mean()) if lab.any() else None, rare_rows_named=named, base_weights_sha256=weights, heads_sha256=ay.digest(heads_file), fraud_tables_sha256=ay.digest(FRAUD_TABLES), modules=infos, sha256=ay.digest(dest))
    ay.write(dest.parent / f"generation_validation_{gs}.json", facts)
    return facts


REGISTERED = {fs: [20261100 + 10 * i + j for j in range(4)] + [20261200 + 100 * i + j for j in range(8)] for i, fs in enumerate(FITS)}   # the 12 seeds per fit of the registered development evaluation
PLACE_PARAMS = OUT / "stack/place_state.json"
ARM_PARTS = {"L": ("place", "merchant", "fraud", "card"), "Lp": ("place", "merchant"), "Lf": ("fraud", "card"), "Lg": ("fraud", "card"),
             "Lnc": ("fraud",), "Lnf": ("card", "fraud_place"), "Lnp": ("card", "fraud_card")}      # section 23 (ablation of Lf): without the card memory of normal rows / without the fraud-card rule / without the place side
LAYER = OUT / "stack/layer"      # section 24: arm Lt = the same memory read by a layer trained by backpropagation (benchmarks/argn_card_layer.py), one layer per fit
FRAUD_CARD = OUT / "stack/fraud_card.json"      # section 18: arm Lg = Lf with the first fraud card drawn by usage ** alpha_F (fitted on train, card_place_fraud_card.py)   # B = none


def cmd_fit_place(a):
    """Train customers only: every fitted piece of the place module, with its held-out likelihoods (fit on even customers, scored on odd)."""
    import json, time
    import numpy as np, pandas as pd
    from benchmarks.argn_place_state import fit_place_state
    import run_ibm_merchant_marginal_v2 as M2
    L = Layout(); t0 = time.time(); rd = lambda q: json.loads(Path(q).read_text()); mm = rd(L.parts / "merchant_memory.json"); cal = rd(L.parts / "calibration.json"); stats = L.stats()
    codes = stats["columns"][ay.MERCHANT]["codes"]; M2.NATIVE = L.prep.parent; rho = M2.type_rates(cal["categories"], set(map(str, codes.keys()))); prior = ay.KAPPA * rho[np.asarray(cal["cat_of_m"])]
    train = pd.read_parquet(L.prep / "train.parquet"); pc = stats["columns"]["place"]["codes"]; ctx = pd.read_parquet(L.prep / "train_context.parquet")
    home = {int(c): int(pc.get(h, -1)) for c, h in zip(ctx.customer_id, ctx.home_state.astype(str))}; params, rep = fit_place_state(train, stats, mm["gate"][0], mm["position_edges"], prior, home)
    rep["customers_with_a_known_home"] = int(sum(v >= 0 for v in home.values()))
    ay.write(PLACE_PARAMS, params); rep.update(seconds=round(time.time() - t0, 1), development_or_test_rows_read=0, params_sha256=ay.digest(PLACE_PARAMS))
    ay.write(ROOT / "study1_state_first/card_place_v1/reports/FIT_PLACE.json", rep); print(json.dumps(rep, indent=1))


def place_extra(arm):
    import json
    from benchmarks.argn_place_state import place_module
    import pandas as pd
    params = json.loads(PLACE_PARAMS.read_text())
    if arm == "Lg":
        params["fraud_card_alpha"] = float(json.loads(FRAUD_CARD.read_text())["fraud_card_alpha"])
    ctx = pd.read_parquet(Layout().prep / "validation_context.parquet")       # static customer variables (the home state), as every generation uses them

    def enter(st, stats):
        pc = stats["columns"]["place"]["codes"]; home = [int(pc.get(h, -1)) for h in ctx.home_state.astype(str)]
        return st.enter_context(place_module(stats, params, parts=ARM_PARTS[arm], home_codes=home))
    return enter


def cmd_layer(a):
    """Section 24, train customers only: the frozen fit's card / place outputs for its own train rows, the layer trained on them by backpropagation,
    and the cross-entropy of the backbone, of the adopted fitted rule and of the layer on the fit's internal-validation customers."""
    import json
    import torch
    from mostlyai.engine._workspace import Workspace
    from benchmarks.argn_card_layer import cache_fit, train_layer, rule_val_ce
    L = Layout(); fs = a.seed; ws = Workspace(L.wsdir(fs)); weights = ay.digest(ws.model_tabular_weights_path); cache = cache_fit(ws); layer, rep = train_layer(cache, fs)
    LAYER.mkdir(parents=True, exist_ok=True); dest = LAYER / f"layer_{fs}.pt"; torch.save(dict(state=layer.state_dict(), meta=cache["meta"]), dest); assert ay.digest(ws.model_tabular_weights_path) == weights
    hist = rep.pop("history"); rep.update(fit_seed=fs, base_weights_sha256=weights, layer_sha256=ay.digest(dest), alignment={p: cache[p]["totals"] for p in ("trn", "val")}, fitted_rule_val_ce=rule_val_ce(cache, json.loads(PLACE_PARAMS.read_text())), fraud_rows_after_the_first=fraud_card_shares(cache),
               epochs_card_normal=sum(h["part"] == "card_normal" for h in hist), development_or_test_rows_read=0)
    ay.write(ROOT / "study1_state_first/card_place_v1/reports" / f"LAYER_{fs}.json", rep); ay.write(LAYER / f"history_{fs}.json", hist); print(json.dumps(rep, indent=1))


def fraud_card_shares(cache):
    out = {}
    for part in ("trn", "val"):
        d = cache[part]; r = d["y"].bool() & d["fcard"].ge(0); out[part] = dict(rows=int(r.sum()), on_the_first_fraud_card=float((d["card"][r] == d["fcard"][r]).float().mean()), on_the_card_of_the_previous_fraud_row=float((d["card"][r] == d["lcard"][r]).float().mean()))
    return out


def layer_extra(fs):
    import torch
    from benchmarks.argn_card_layer import layer_module
    saved = torch.load(LAYER / f"layer_{fs}.pt", map_location="cpu", weights_only=True)
    return lambda st, stats: st.enter_context(layer_module(stats, saved["state"], saved["meta"]))


def table_path(arm, fs, gs):
    return OUT / "stack/gen" / f"{arm}_{fs}" / f"generated_validation_{gs}.parquet"


def cmd_generate(a):
    L = Layout()
    for arm in (a.arms or ["B"]):
        for gs in (a.gens or (REGISTERED[a.seed] if a.registered else GENS)):
            dest = table_path(arm, a.seed, gs)
            if dest.exists():
                continue
            f = generate_one(L, arm, a.seed, gs, dest, extra=None if arm == "B" else layer_extra(a.seed) if arm == "Lt" else place_extra(arm))
            print(f"GENERATED {arm} {a.seed} {gs}: events={f['events']} frauds={f['frauds']} fraud customers={f['fraud_customers']} first visit normal={f['first_visit_rate_normal']:.3f} {f['seconds']}s", flush=True)


def cmd_check(a):
    """The registered structure statistics (card_place_run.structure, PROTOCOL.md section 4) on the tables of the rebuilt adopted stack."""
    import json
    import numpy as np, pandas as pd
    import card_place_run as cp
    rng = np.random.default_rng(20261202); train = pd.read_parquet(cp.PREP / "train.parquet"); real = cp.structure(train); ids = train.entity_id.unique()
    sub = pd.DataFrame([cp.structure(train[train.entity_id.isin(rng.choice(ids, 240, replace=False))]) for _ in range(20)]); res = dict(reading={}, arms={})
    for arm in (a.arms or ["B"]):
        files = [table_path(arm, fs, gs) for fs in FITS for gs in (a.gens or REGISTERED[fs])] if (a.gens or a.registered) else [q for fs in FITS for q in sorted((OUT / "stack/gen" / f"{arm}_{fs}").glob("generated_validation_*.parquet"))]
        g = pd.DataFrame([cp.structure(pd.read_parquet(q)) for q in files if q.exists()])
        res["arms"][arm] = dict(tables=int(len(g)), mean=g.mean().to_dict(), min=g.min().to_dict(), max=g.max().to_dict()); res["reading"][arm] = {}
        for k in cp.KEYS + ("fraud_place_break", "fraud_on_one_card_only", "rows_in_the_fraud_span_on_other_cards"):
            lo, hi = real[k] - 3 * sub[k].std(ddof=1), real[k] + 3 * sub[k].std(ddof=1); v = float(g[k].mean()); res["reading"][arm][k] = dict(real=real[k], band=[float(lo), float(hi)], generated=v, inside=bool(lo <= v <= hi))
        res["arms"][arm]["card_present_fraud_rows_in_total"] = int(g.card_present_fraud_rows.sum())
    res["real_train"] = real; ay.write(ROOT / "study1_state_first/card_place_v1/reports" / ((f"CHECK_REGISTERED_{a.tag}.json" if a.tag else "CHECK_REGISTERED.json") if a.registered else "CHECK_STACK.json"), res); pd.set_option("display.width", 250)
    print(pd.DataFrame({"real_train": pd.Series(real), **{arm: pd.Series(v["mean"]) for arm, v in res["arms"].items()}}).round(3).to_string()); print(json.dumps(res["reading"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["setup", "tables", "heads", "fit_place", "layer", "generate", "check"]); ap.add_argument("--seed", type=int, default=FITS[0]); ap.add_argument("--gens", nargs="*", type=int); ap.add_argument("--arms", nargs="*"); ap.add_argument("--registered", action="store_true"); ap.add_argument("--tag", default=""); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.command == "setup":
        cmd_setup()
    elif a.command == "tables":
        ay.cmd_tables(Layout())
    elif a.command == "heads":
        ay.cmd_heads(Layout(), a.seed)
    elif a.command == "fit_place":
        cmd_fit_place(a)
    elif a.command == "layer":
        cmd_layer(a)
    elif a.command == "generate":
        cmd_generate(a)
    else:
        cmd_check(a)
