"""card_place_v1 runner (study1_state_first/card_place_v1/PROTOCOL.md). Runs on this PC (GPU environment artifacts/envs/argn_gpu).

The task table of the 2013 window with two more columns: `card` (which of the customer's cards) and `place` (state of the merchant for
card-present rows, "ONLINE" for online rows). Same train customers, same rows, same order as artifacts/ibm_tabformer_v1/prepared/train.parquet.

    python -I study1_state_first/scripts/card_place_run.py prepare                     # CPU: train table with the two columns + engine workspace
    python -I ... fit --seed 20261108                                                 # GPU: native TabularARGN (same settings as ibm_tabformer_v1)
    python -I ... generate --seed 20261108 [--gens 20261011 20261012 20261013]        # GPU: native generation for the development CONTEXT rows (no development events)
    python -I ... check                                                               # CPU: structure statistics, generated tables against the train table (no detector)
Reads train customers only (card_place_extract.py discards other customers and years while reading the raw file). The development EVENT table and
every test file are not opened; `generate` uses the development customers' static context as every earlier generation did.
"""
import argparse, importlib.metadata, json, logging, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_ibm_tabformer_argn import CFG, STATIC, MERCHANT, AMOUNT, LABEL, OUT as OUT13, digest, write, seed  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "artifacts/study1/card_place_v1"; REPORTS = ROOT / "study1_state_first/card_place_v1/reports"; SRC = ROOT / "artifacts/study1/card_streams_v1/train_2013_with_card.parquet"
CORE2 = ["gap", MERCHANT, AMOUNT, "category", "use_chip", "card", "place", LABEL]; CATEGORICAL2 = {MERCHANT, "category", "use_chip", "card", "place", LABEL}
PREP = OUT / "prep"   # (`prepared` is the half-made folder of the first attempt, which stopped in the engine's encode step; not used)
ONLINE = "Online Transaction"; FITS = (20261108, 20261109); GENS = (20261011, 20261012, 20261013)


def cmd_prepare(a):
    from mostlyai.engine import split, analyze, encode
    from mostlyai.engine._workspace import Workspace
    base = PREP; base.mkdir(parents=True, exist_ok=False); d = pd.read_parquet(SRC); old = pd.read_parquet(OUT13 / "prepared/train.parquet")
    assert len(d) == len(old) and (d[["entity_id", "event_index"]].to_numpy() == old[["entity_id", "event_index"]].to_numpy()).all()
    online = d.use_chip.astype(str).eq(ONLINE); assert d.state[~online].notna().all() and d.state[online].isna().all()
    d["place"] = d.state.where(~online, "ONLINE").astype(str); d["card"] = d.card.astype(int).astype(str); t = d[["entity_id", "event_index", *CORE2]]; t.to_parquet(base / "train.parquet", index=False)
    parent = pd.read_parquet(OUT13 / "prepared/train_context.parquet"); target = t.rename(columns={"entity_id": "customer_id"})[["customer_id", *CORE2]].copy(); target.gap = target.gap.fillna(0)
    types = {c: "TABULAR_CATEGORICAL" if c in CATEGORICAL2 else "TABULAR_NUMERIC_AUTO" for c in CORE2}; ctypes = {c: "TABULAR_CATEGORICAL" if c == "home_state" else "TABULAR_NUMERIC_AUTO" for c in STATIC}
    seed(CFG["preparation_seed"]); wsdir = base / "child"
    # Windows only (numpy 1.x: `int` is int32 here, so the engine's dtype assertion rejects int64 lengths): cast before the engine's own function.
    # The installed engine is not modified and the encoded values are the same.
    import mostlyai.engine._tabular.encoding as enc
    original = enc.encode_slen_sidx_sdec; enc.encode_slen_sidx_sdec = lambda vals, **kw: original(vals.astype(int), **kw)
    split(tgt_data=target, ctx_data=parent, tgt_context_key="customer_id", ctx_primary_key="customer_id", tgt_encoding_types=types, ctx_encoding_types=ctypes, workspace_dir=wsdir); analyze(workspace_dir=wsdir); encode(workspace_dir=wsdir)
    stats = Workspace(wsdir).tgt_stats.read()
    rep = dict(train_customers=int(t.entity_id.nunique()), train_events=int(len(t)), same_rows_and_order_as_the_registered_train_table=True,
               target_columns={c: dict(encoding=stats["columns"][c]["encoding_type"], cardinality=len(stats["columns"][c].get("codes", []))) for c in CORE2},
               windows_dtype_cast_in_encode=True, train_sha256=digest(base / "train.parquet"), registered_train_sha256=digest(OUT13 / "prepared/train.parquet"), development_event_rows_read=0, test_rows_read=0)
    write(REPORTS / "PREPARE.json", rep); print(json.dumps(rep, indent=1))


def cmd_fit(a):
    from mostlyai.engine import train
    from mostlyai.engine._workspace import Workspace
    folder = OUT / "runs" / f"native_{a.seed}"; folder.mkdir(parents=True, exist_ok=False); wsdir = folder / "workspace"; shutil.copytree(PREP / "child", wsdir)
    device = "cuda" if torch.cuda.is_available() else "cpu"; assert device == "cuda"; seed(a.seed); t0 = time.monotonic()
    train(max_training_time=CFG["max_training_minutes"], device=device, workspace_dir=wsdir); ws = Workspace(wsdir)
    f = dict(fit_seed=a.seed, seconds=time.monotonic() - t0, weights_sha256=digest(ws.model_tabular_weights_path), device=device, gpu=torch.cuda.get_device_name(0), engine=importlib.metadata.version("mostlyai-engine"))
    write(folder / "FIT.json", f); print("FIT", json.dumps(f), flush=True)


def cmd_generate(a):
    from mostlyai.engine import generate
    from mostlyai.engine._workspace import Workspace
    folder = OUT / "runs" / f"native_{a.seed}"; wsdir = folder / "workspace"; ws = Workspace(wsdir); weights = digest(ws.model_tabular_weights_path); ctx = pd.read_parquet(OUT13 / "prepared/validation_context.parquet")
    for gs in (a.gens or GENS):
        dest = folder / f"generated_validation_{gs}.parquet"
        if dest.exists():
            continue
        seed(gs); t0 = time.monotonic(); generate(ctx_data=ctx, device="cuda", workspace_dir=wsdir); raw = pd.read_parquet(wsdir / "SyntheticData")
        d = raw.rename(columns={"customer_id": "entity_id"}).copy(); d["event_index"] = d.groupby("entity_id", sort=False).cumcount(); d.loc[d.event_index.eq(0), "gap"] = np.nan; d = d[["entity_id", "event_index", *CORE2]]
        d.to_parquet(dest, index=False); assert digest(ws.model_tabular_weights_path) == weights
        print(f"GENERATED native {a.seed} {gs}: events={len(d)} customers={d.entity_id.nunique()} frauds={int(pd.to_numeric(d[LABEL], errors='coerce').eq(1).sum())} {time.monotonic() - t0:.1f}s", flush=True)


def structure(d, rng=None):
    """Structure statistics of one table (train or generated). `home` = the customer's most frequent place among the card-present rows of the table itself."""
    d = d.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); e = d.entity_id.to_numpy(); y = pd.to_numeric(d[LABEL], errors="coerce").fillna(0).astype(int).to_numpy().astype(bool)
    pres = ~d.use_chip.astype(str).eq(ONLINE).to_numpy(); place = d.place.astype(str).to_numpy(); card = d.card.astype(str).to_numpy(); new = ~d.duplicated(["entity_id", MERCHANT]).to_numpy()
    out = dict(events=int(len(d)), customers=int(d.entity_id.nunique()), fraud_rows=int(y.sum()), card_present_fraud_rows=int((y & pres).sum()),
               online_rows_with_a_state=float((place[~pres] != "ONLINE").mean()), card_present_rows_marked_online=float((place[pres] == "ONLINE").mean()))
    p = d[pres & (place != "ONLINE")]; home = p.groupby("entity_id").place.agg(lambda x: x.astype(str).value_counts().index[0]); h = d.entity_id.map(home).to_numpy(); away = pres & (place != h)
    # normal card-present rows: persistence of being away, first visits by away / home
    m = pres & ~y; a = away[m]; em = e[m]; nx = np.r_[a[1:], False]; ok = np.r_[em[1:] == em[:-1], False]
    out["normal_away_share"] = float(a.mean()); out["next_away_given_away"] = float(nx[a & ok].mean()) if (a & ok).any() else np.nan; out["next_away_given_home"] = float(nx[~a & ok].mean())
    out["persistence"] = out["next_away_given_away"] - out["next_away_given_home"]
    out["first_visit_rate_away"] = float(new[m][a].mean()) if a.any() else np.nan; out["first_visit_rate_home"] = float(new[m][~a].mean()); out["first_visit_concentration"] = out["first_visit_rate_away"] - out["first_visit_rate_home"]
    # same place as the previous card-present row
    pp = pd.Series(np.where(pres, place, None)).groupby(e).ffill().groupby(e).shift().to_numpy(); same = pres & (place == pp)
    out["same_place_as_previous_normal_first_visit"] = float(same[m & new].mean()); out["same_place_as_previous_normal_repeat"] = float(same[m & ~new].mean())
    fp = y & pres
    out["same_place_as_previous_fraud"] = float(same[fp].mean()) if fp.any() else np.nan; out["fraud_away_share"] = float(away[fp].mean()) if fp.any() else np.nan
    out["fraud_place_break"] = out["same_place_as_previous_normal_first_visit"] - out["same_place_as_previous_fraud"] if fp.any() else np.nan
    # cards
    nc = d.groupby("entity_id").card.nunique(); out["cards_per_customer_mean"] = float(nc.mean()); out["top_card_share_mean"] = float((d.groupby(["entity_id", "card"]).size().groupby("entity_id").max() / d.groupby("entity_id").size()).mean())
    multi = d.entity_id.map(nc).gt(1).to_numpy(); okc = np.r_[False, e[1:] == e[:-1]] & multi; out["next_row_same_card"] = float((card[1:] == card[:-1])[okc[1:]].mean()) if okc.any() else np.nan
    if y.any():
        f = d[y]; ncf = f.groupby("entity_id").card.nunique(); out["fraud_customers"] = int(len(ncf)); out["fraud_on_one_card_only"] = float((ncf == 1).mean())
        out["share_of_fraud_rows_on_the_main_fraud_card"] = float(f.groupby("entity_id").card.agg(lambda x: x.astype(str).value_counts(normalize=True).iloc[0]).mean()); span = 0; off = 0
        for _, x in d[d.entity_id.isin(ncf.index)].groupby("entity_id"):
            yy = pd.to_numeric(x[LABEL], errors="coerce").fillna(0).astype(int).to_numpy().astype(bool); ix = np.flatnonzero(yy); cs = x.card.astype(str).to_numpy(); s = slice(ix[0], ix[-1] + 1); span += ix[-1] + 1 - ix[0]; off += int((~np.isin(cs[s], cs[yy])).sum())
        out["rows_in_the_fraud_span_on_other_cards"] = float(off / max(1, span))
    return out


KEYS = ("persistence", "first_visit_concentration")


def cmd_check(a):
    rng = np.random.default_rng(20261202); train = pd.read_parquet(PREP / "train.parquet"); real = structure(train); ids = train.entity_id.unique()
    sub = pd.DataFrame([structure(train[train.entity_id.isin(rng.choice(ids, 240, replace=False))]) for _ in range(20)]); rows = []
    for fs in FITS:
        for p in sorted((OUT / "runs" / f"native_{fs}").glob("generated_validation_*.parquet")):
            rows.append(dict(fit_seed=fs, generation_seed=int(p.stem.split("_")[-1]), **structure(pd.read_parquet(p))))
    g = pd.DataFrame(rows); num = [c for c in g.columns if c not in ("fit_seed", "generation_seed")]
    t = pd.DataFrame({"real_train": pd.Series(real), "train_240_mean": sub.mean(), "train_240_sd": sub.std(ddof=1), "generated_mean": g[num].mean(), "generated_min": g[num].min(), "generated_max": g[num].max()})
    res = dict(table=t.to_dict(), generations=len(g), reading={})
    for k in KEYS + ("fraud_place_break", "fraud_on_one_card_only", "rows_in_the_fraud_span_on_other_cards"):
        lo, hi = real[k] - 3 * sub[k].std(ddof=1), real[k] + 3 * sub[k].std(ddof=1); v = float(g[k].mean()); res["reading"][k] = dict(real=real[k], band=[float(lo), float(hi)], generated=v, inside=bool(lo <= v <= hi))
    res["card_present_fraud_rows_generated_in_total"] = int(g.card_present_fraud_rows.sum())
    res["normal_side"] = "the plain model reproduces it" if all(res["reading"][k]["inside"] for k in KEYS) else "the plain model does not reproduce it"
    res["fraud_side_readable"] = bool(res["card_present_fraud_rows_generated_in_total"] >= 100)
    write(REPORTS / "CHECK.json", res); pd.set_option("display.width", 250); print(t.round(3).to_string()); print(json.dumps({k: res[k] for k in ("reading", "normal_side", "fraud_side_readable", "card_present_fraud_rows_generated_in_total")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "fit", "generate", "check"]); ap.add_argument("--seed", type=int, default=FITS[0]); ap.add_argument("--gens", nargs="*", type=int); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); assert importlib.metadata.version("mostlyai-engine") == CFG["engine_version"]
    {"prepare": cmd_prepare, "fit": cmd_fit, "generate": cmd_generate, "check": cmd_check}[a.command](a)
