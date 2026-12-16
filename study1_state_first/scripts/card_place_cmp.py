"""card_place_v1 section 21 (the concrete settings of section 14.2): CTGAN and CPAR on the task table with the columns card and place.

  ctgan  SDV CTGANSynthesizer, package defaults (row-level; the low baseline)                                       -> arm CTG
  cpar   SDV PARSynthesizer with the applicable preprocessing of "Improve Fidelity and Utility of Synthetic Credit
         Card Transaction Time Series from Data-centric Perspective" (categorical strings; amount standardised,
         then cubic root)                                                                                           -> arm PAR
The rules that carry the two models to this task are those of study1_state_first/c2_other_families/PROTOCOL.md, written for the server and
moved to this PC (RTX 3060 Ti 8 GB, 64 GB of main memory) by PROTOCOL.md section 21 BEFORE any fit. Nothing is chosen from a detection result.
Adapted from study1_state_first/scripts/c2_models.py (same wrappers, two more columns, the memory rules of this PC).
Run with the comparison environment, one job at a time:
  artifacts/envs/cmp_models/Scripts/python.exe -I study1_state_first/scripts/card_place_cmp.py smoke --model ctgan     (CPU, tiny, numbers not kept)
  ... settings --model ctgan            (train: memory estimate, timing inside one run, vocabulary ladder, epoch rule -> reports/cmp/SETTINGS_ctgan.json)
  ... fit --model ctgan --seed 20261108
  ... generate --model ctgan --seed 20261108       (the first two registered generation seeds of that fit, as arm R)
Training reads the TRAIN customers only. Generation reads the development customers' static context (cpar) or only their ids (ctgan);
no development event and no test file is read.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/study1/card_place_v1"; SRC = OUT / "task/prepared"; CMP = OUT / "cmp"; REPORTS = ROOT / "study1_state_first/card_place_v1/reports/cmp"
FITS = (20261108, 20261109, 20261110, 20261111, 20261112); GENS = {fs: [20261100 + 10 * i + j for j in range(2)] for i, fs in enumerate(FITS)}     # as arm R: 5 fits, 2 tables each
ARM = {"ctgan": "CTG", "cpar": "PAR"}
G, M, A, C, U, Y, CARD, PLACE = "gap", "receiver_or_mark", "amount_or_numeric_value", "category", "use_chip", "event_is_fraud", "card", "place"
CORE = [G, M, A, C, U, CARD, PLACE, Y]; COLS = ["entity_id", "event_index", G, M, A, C, U, Y, CARD, PLACE]        # COLS: column order of the other arms' tables
STATIC = ["first_year", "cards_before", "events_per_year_before", "home_state"]; RARE = "_RARE_"
LADDER = (None, 2000, 500, 100); DEFAULT_EPOCHS = {"ctgan": 300, "cpar": 128}; BUDGET_S = int(7.2 * 3600)       # 3 h on the server x 2.4 (the ratio of section 14.1: 5 h -> 12 h)
SEG = 60                                                                                                         # CPAR segment length when whole customers do not fit (= the window of arm R)
CTGAN_CAP_GB = 10; CPAR_CAP_GB = {"cuda": 7, "cpu": 32}; CPAR_COPIES = 7; RSS_CAP_GB = 40                           # memory rules of this PC (section 21)
CPAR_FORMS = (("whole", "cuda"), ("whole", "cpu"), ("segment", "cuda"), ("segment", "cpu"))                       # tried in this order, each with the ladder from the largest K


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(v, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seed_all(s):
    import random, torch
    random.seed(s); np.random.seed(s % 2 ** 32); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def peak_rss_gb():
    import psutil
    m = psutil.Process().memory_info(); return round(getattr(m, "peak_wset", m.rss) / 2 ** 30, 2)


# ---------------------------------------------------------------- epoch clock (as c2_models.py, amendment 3: the epoch length is read inside one run)
EPOCH_T = []


class _Clock:
    """Stands in for the progress bar of the library's training loop (disabled in our runs) and records when each epoch starts.
    It yields the same integers and touches no random number, so the fit is unchanged."""
    def __init__(self, it, **kw):
        self.it = it

    def __iter__(self):
        for x in self.it:
            EPOCH_T.append(time.time())
            if len(EPOCH_T) <= 7 or (len(EPOCH_T) - 1) % 10 == 0:
                print("EPOCH", len(EPOCH_T) - 1, "at", round(EPOCH_T[-1] - EPOCH_T[0]), "s", flush=True)
            yield x
        EPOCH_T.append(time.time())

    def set_description(self, *a, **k):
        pass


def clock(module_name):
    import importlib
    EPOCH_T.clear(); importlib.import_module(module_name).tqdm = _Clock


def clock_info(t_start):
    es = np.diff(EPOCH_T); assert len(es) >= 1, "the training loop was not timed"
    return dict(epoch_seconds=[round(float(x), 2) for x in es], train_seconds=round(float(es.sum()), 1), before_training_seconds=round(EPOCH_T[0] - t_start, 1))


# ---------------------------------------------------------------- data
def load_train(limit=None):
    d = pd.read_parquet(SRC / "train.parquet").sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); ctx = pd.read_parquet(SRC / "train_context.parquet")
    if limit:
        keep = np.sort(d.entity_id.unique())[:limit]; d = d[d.entity_id.isin(keep)].reset_index(drop=True); ctx = ctx[ctx.customer_id.isin(keep)].reset_index(drop=True)
    d[G] = pd.to_numeric(d[G], errors="coerce").fillna(0.0).astype(float); d[A] = pd.to_numeric(d[A], errors="coerce").astype(float)      # first gap of a customer = 0, as in the TabularARGN preparation
    d[CARD] = "c" + d[CARD].astype(str)                                                                                                    # a category, as for arm R; the letter is removed after generation
    for c in (M, C, U, Y, PLACE, CARD):
        d[c] = d[c].astype(str).astype(object)
    return d, ctx


def bucket(d, K):
    """Registered vocabulary ladder: keep the K most frequent train merchants, the rest become one `_RARE_` value."""
    if K is None:
        return d, int(d[M].nunique())
    top = set(d[M].value_counts().index[:K]); d = d.copy(); d[M] = d[M].where(d[M].isin(top), RARE); return d, int(d[M].nunique())


def finish(rows, ids):
    """rows: generated rows in order with a column `seq` (0..n-1) -> the format of the other generated tables."""
    d = rows.copy(); d["entity_id"] = np.asarray(ids)[d.seq.to_numpy()].astype("int64"); d["event_index"] = d.groupby("seq", sort=False).cumcount().astype("int64")
    d[G] = pd.to_numeric(d[G], errors="coerce").fillna(0).clip(lower=0).round().astype(float); d.loc[d.event_index.eq(0), G] = np.nan; d[A] = pd.to_numeric(d[A], errors="coerce").astype(float).round(2)
    lab = d[Y].astype(str).str.strip().str.lower().isin(["1", "true", "1.0"]); d[Y] = np.where(lab, "1", "0")
    d[CARD] = d[CARD].astype(str).str.replace("^c", "", regex=True)
    for c in (M, C, U, Y, CARD, PLACE):
        d[c] = d[c].astype(str).astype(object)
    return d[COLS].reset_index(drop=True)


def draw_lengths(d, n, rng):
    """Registered: lengths are drawn from the train customers' length distribution, never from the target customers."""
    return rng.choice(d.groupby("entity_id", sort=False).size().to_numpy(), size=n, replace=True)


def widths(d, K):
    """One-hot width of the eight row columns for a ladder step (merchant bucketed to K)."""
    return bucket(d, K)[1] + sum(int(d[c].nunique()) for c in (C, U, Y, CARD, PLACE))


def oom(e):
    return isinstance(e, MemoryError) or "out of memory" in str(e).lower() or "unable to allocate" in str(e).lower() or "not enough memory" in str(e).lower()


# ---------------------------------------------------------------- CTGAN
def meta(df, key=None):
    from sdv.metadata import SingleTableMetadata
    md = SingleTableMetadata(); md.detect_from_dataframe(df); num = (G, A, "first_year", "cards_before", "events_per_year_before")
    for c in df.columns:
        md.update_column(c, sdtype="id" if c == key else "numerical" if c in num else "categorical")
    if key:
        md.set_sequence_key(key)
    return md


def ctgan_fit(d, K, epochs, seed, cuda):
    from sdv.single_table import CTGANSynthesizer
    b, n_m = bucket(d, K); df = b[CORE].copy(); seed_all(seed); syn = CTGANSynthesizer(meta(df), epochs=epochs, cuda=cuda, verbose=False)
    clock("ctgan.synthesizers.ctgan"); t0 = time.time(); syn.fit(df)
    return syn, dict(merchant_values=n_m, rows=int(len(df)), **clock_info(t0))


def ctgan_generate(syn, d, ids, seed):
    seed_all(seed); rng = np.random.default_rng(seed); L = draw_lengths(d, len(ids), rng); rows = syn.sample(num_rows=int(L.sum())).reset_index(drop=True)
    rows["seq"] = np.repeat(np.arange(len(ids)), L); return finish(rows, ids), dict(lengths="drawn from the train customers' length distribution")


# ---------------------------------------------------------------- CPAR
def cpar_frame(d, ctx, K, stats=None):
    b, n_m = bucket(d, K); df = b[["entity_id", *CORE]].merge(ctx.rename(columns={"customer_id": "entity_id"})[["entity_id", *STATIC]], on="entity_id", how="left", validate="many_to_one")
    stats = stats or dict(mean=float(df[A].mean()), sd=float(df[A].std()))
    df[A] = np.cbrt((df[A] - stats["mean"]) / stats["sd"])           # schema 5 of the CPAR paper: standardise, then cubic root
    df["home_state"] = df.home_state.astype(str); return df, stats, n_m


def par_batched_loss(self, X, Y, seq_len):
    """deepecho 0.8.1 `PARModel._compute_loss` without its Python loop over sequences (PROTOCOL section 21.1). Same formula, same sum.
    The library's loop slices one sequence at a time and the backward pass of every slice fills a zero tensor of the whole batch, so an
    epoch grows with the square of the number of sequences (18,249 segments here). Only for sequences of one common length."""
    import torch
    B = X.shape[1]; n = torch.as_tensor(seq_len); assert bool((n == n[0]).all()) and int(n[0]) >= X.shape[0], "batched loss: every sequence must fill the batch"
    ll = 0.0
    for p in self._data_map.values():
        if p["type"] in ("continuous", "timestamp"):
            a, b, c = p["indices"]; dist = torch.distributions.normal.Normal(Y[:, :, a], torch.nn.functional.softplus(Y[:, :, b])); q = torch.nn.LogSigmoid()(Y[:, :, c]); t = X[:, :, c]
            ll = ll + dist.log_prob(X[:, :, a]).sum() + (t * q).sum() + ((1.0 - t) * torch.log(1.0 - torch.exp(q))).sum()
        elif p["type"] in ("categorical", "ordinal"):
            idx = list(p["indices"].values()); ll = ll + torch.nn.functional.log_softmax(Y[:, :, idx], dim=2).gather(2, X[:, :, idx].argmax(dim=2, keepdim=True)).sum()
        else:
            raise ValueError(p["type"])
    return -ll / (B * len(self._data_map) * B)


def cpar_fit(d, ctx, K, epochs, seed, form, device, batched=True):
    from sdv.sequential import PARSynthesizer
    import deepecho.models.par as par
    if not hasattr(par.PARModel, "_library_loss"):
        par.PARModel._library_loss = par.PARModel._compute_loss
    use = batched and form == "segment"; par.PARModel._compute_loss = par_batched_loss if use else par.PARModel._library_loss      # whole customers differ in length -> the library's own loop
    df, stats, n_m = cpar_frame(d, ctx, K); seed_all(seed)
    syn = PARSynthesizer(meta(df, "entity_id"), context_columns=STATIC, epochs=epochs, segment_size=SEG if form == "segment" else None, cuda=(device == "cuda"), verbose=False)
    clock("deepecho.models.par"); t0 = time.time(); syn.fit(df)
    syn._c2_home_states = ctx.home_state.astype(str).value_counts().index.tolist()          # train values, most frequent first (kept with the saved model)
    return syn, dict(merchant_values=n_m, rows=int(len(df)), amount_stats=stats, form=form, device=device, loss_code="batched" if use else "library", **clock_info(t0))


def cpar_generate(syn, info, d, tctx, seed):
    seed_all(seed); c = tctx.rename(columns={"customer_id": "entity_id"})[["entity_id", *STATIC]].copy().reset_index(drop=True); c["home_state"] = c.home_state.astype(str)
    seen = set(syn._c2_home_states); mode = syn._c2_home_states[0]; c["home_state"] = c.home_state.where(c.home_state.isin(seen), mode)       # a home state absent from train -> the most frequent train value
    ids = c.entity_id.to_numpy(); stats = info["amount_stats"]; note = dict(lengths="decided by the model")
    if info["form"] == "segment":       # fixed segments of SEG rows: a customer of n rows (n drawn from the train length distribution) = ceil(n / SEG) segments joined and cut to n rows
        rng = np.random.default_rng(seed); L = draw_lengths(d, len(ids), rng); nseg = np.ceil(L / SEG).astype(int); seq_of = np.repeat(np.arange(len(ids)), nseg)
        c = c.iloc[seq_of].reset_index(drop=True); c["entity_id"] = np.arange(len(c)); note = dict(lengths="drawn from the train customers' length distribution", segments=int(len(c)), segment_rows=SEG, segments_are_independent=True)
    # SDV 1.38.0 `sample_sequential_columns` fails when EVERY context column is given (its conditional sampler is left with zero free
    # dimensions). These two calls are the remainder of that same function: transform the given context, then sample the sequences.
    key = c.entity_id.to_numpy(); out = syn._sample(syn._process_context_columns(c.copy())).reset_index(drop=True)
    out["_k"] = pd.Categorical(out.entity_id, categories=key).codes; assert (out._k >= 0).all(); out = out.sort_values("_k", kind="stable").reset_index(drop=True)
    out[A] = (pd.to_numeric(out[A], errors="coerce").astype(float) ** 3) * stats["sd"] + stats["mean"]      # inverse of the amount transform
    if info["form"] == "segment":
        out["seq"] = seq_of[out._k.to_numpy()]; out["_pos"] = out.groupby("seq", sort=False).cumcount(); note["rows_generated"] = int(len(out)); out = out[out._pos < L[out.seq.to_numpy()]]
    else:
        out["seq"] = out._k
    return finish(out, ids), note


def cpar_elements(d, form):
    """Time steps the library holds as one padded tensor: (longest sequence + 2) x number of sequences."""
    L = d.groupby("entity_id", sort=False).size().to_numpy()
    return int((SEG + 2) * (L // SEG).sum()) if form == "segment" else int((L.max() + 2) * len(L))


# ---------------------------------------------------------------- commands
def run_fit(model, d, ctx, s, epochs, seed):
    if model == "ctgan":
        return ctgan_fit(d, s["K"], epochs, seed, s.get("cuda", True))
    return cpar_fit(d, ctx, s["K"], epochs, seed, s["form"], s["device"])


def run_generate(model, syn, info, d, tctx, seed):
    return ctgan_generate(syn, d, tctx.customer_id.to_numpy(), seed) if model == "ctgan" else cpar_generate(syn, info, d, tctx, seed)


def cmd_smoke(a):
    """Code check only: 40 train customers, 2 epochs, CPU, 12 synthetic customers. Numbers are not kept."""
    d, ctx = load_train(limit=40); t0 = time.time(); s = dict(K=100, cuda=False, form=a.form, device="cpu"); syn, info = run_fit(a.model, d, ctx, s, 2, 1)
    tctx = pd.read_parquet(SRC / "validation_context.parquet").head(12); g, note = run_generate(a.model, syn, info, d, tctx, 2)
    ref = pd.read_parquet(SRC / "train.parquet").head(5); assert list(g.columns) == COLS and set(ref.columns) == set(COLS) and g.entity_id.nunique() == 12 and g[Y].isin(["0", "1"]).all() and g[A].notna().all() and g.loc[g.event_index.gt(0), G].notna().all()
    assert g[CARD].str.fullmatch(r"\d+").all() and all(g[c].map(type).eq(str).all() for c in (M, C, U, Y, CARD, PLACE))
    sys.path.insert(0, str(ROOT)); import benchmarks.fraud_utility as fu
    fu.configure(pd.read_parquet(SRC / "train.parquet").head(20000)); f = fu.features(g); assert len(f) == len(g) and np.isfinite(f[list(fu.ROW) + fu.HISTORY].to_numpy(dtype=float)).all()
    print("SMOKE ok", a.model, dict(rows=len(g), customers=int(g.entity_id.nunique()), rows_per_customer=[int(g.groupby("entity_id").size().min()), int(g.groupby("entity_id").size().max())], seconds=round(time.time() - t0, 1),
                                    info={k: v for k, v in info.items() if k != "amount_stats"}, note=note))
    print(g.head(4).to_string())


def cmd_losscheck(a):
    """Section 21.1 code check: the same 3-epoch fits on 12 train customers with the library's loss and with the batched one. No detection number."""
    import torch
    d, ctx = load_train(limit=12); out = {}
    for b in (False, True):
        syn, info = cpar_fit(d, ctx, 100, 3, 1, "segment", "cpu", batched=b); m = syn._model; out[b] = (m.loss_values.Loss.to_numpy(dtype=float), torch.cat([p.detach().flatten() for p in m._model.parameters()]), info["train_seconds"], sorted({p["type"] for p in m._data_map.values()}))
    l, w = out[False], out[True]; print("LOSSCHECK", json.dumps(dict(column_types=l[3], loss_library=l[0].tolist(), loss_batched=w[0].tolist(), max_weight_difference=float((l[1] - w[1]).abs().max()), max_weight=float(l[1].abs().max()), seconds=[l[2], w[2]])))
    assert np.allclose(l[0], w[0], rtol=1e-4) and float((l[1] - w[1]).abs().max()) < 1e-4


def cmd_settings(a):
    """Section 21 on train: memory estimate, time one epoch inside a 6-epoch run, walk the vocabulary ladder, apply the epoch rule."""
    import gc, torch
    assert torch.cuda.is_available(); model = a.model; p = REPORTS / f"SETTINGS_{model}.json"
    if p.exists():
        print("SETTINGS exists; skipping", model); return
    d, ctx = load_train(); res = dict(model=model, budget_seconds=BUDGET_S, default_epochs=DEFAULT_EPOCHS[model], rows=int(len(d)), trials=[]); n = 6; pick = None
    steps = [(dict(K=K, cuda=True), None) for K in LADDER] if model == "ctgan" else [(dict(K=K, form=f, device=dev), None) for f, dev in CPAR_FORMS for K in LADDER]
    for s, _ in steps:
        tr = dict(s); w = widths(d, s["K"])
        if model == "ctgan":       # the transformed training table is held whole in main memory: rows x (one-hot width + 22 for the two numeric columns) x 8 bytes
            est = len(d) * (w + 22) * 8 / 2 ** 30; cap = CTGAN_CAP_GB
        else:                      # padded tensors of (longest sequence + 2) x sequences x width, float32, about CPAR_COPIES of them alive in one training step
            el = cpar_elements(d, s["form"]); est = el * (w + 6 + 6 + 3) * 4 * CPAR_COPIES / 2 ** 30; cap = CPAR_CAP_GB[s["device"]]; tr.update(padded_time_steps=el)
        tr.update(one_hot_width=int(w), estimated_gb=round(est, 1), cap_gb=cap)
        if est > cap:
            tr.update(out_of_memory=True, error="estimated memory above the cap; not attempted"); res["trials"].append(tr); print("TRIAL", json.dumps(tr), flush=True); continue
        try:
            torch.cuda.reset_peak_memory_stats(); t0 = time.time(); syn, info = run_fit(model, d, ctx, s, n, 0); total = time.time() - t0; del syn
            per = max(float(np.mean(info["epoch_seconds"][1:])), 1e-9); rss = peak_rss_gb()
            tr.update(timed_epochs=n, seconds_total=round(total, 1), train_seconds=info["train_seconds"], before_training_seconds=info["before_training_seconds"], epoch_seconds=info["epoch_seconds"], seconds_per_epoch=per,
                      epochs=int(min(DEFAULT_EPOCHS[model], BUDGET_S // per)), gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), peak_rss_gb=rss)
            if rss > RSS_CAP_GB:
                tr.update(out_of_memory=True, error="peak main memory above the cap")
        except Exception as e:
            if not oom(e):
                raise
            tr.update(out_of_memory=True, error=str(e)[:200])
        gc.collect(); torch.cuda.empty_cache(); res["trials"].append(tr); print("TRIAL", json.dumps(tr), flush=True)
        if not tr.get("out_of_memory") and tr["epochs"] >= DEFAULT_EPOCHS[model] / 4:
            pick = tr; break
    ok = [t for t in res["trials"] if not t.get("out_of_memory")]; assert ok, "no ladder step fits in memory"
    pick = pick or ok[-1]; res.update({k: pick[k] for k in ("K", "cuda", "form", "device") if k in pick}); res.update(epochs=max(1, pick["epochs"]), rule="first step, in the registered order, whose timing run fits in memory and whose epoch rule gives at least a quarter of the default; else the last step that fits")
    write(p, res); print("SETTINGS", json.dumps({k: res[k] for k in ("model", "K", "epochs", "form", "device") if k in res}))


def model_dir(model, seed):
    return CMP / model / f"fit_{seed}"


def cmd_fit(a):
    import torch
    model, seed = a.model, a.seed; assert torch.cuda.is_available() and seed in FITS; s = json.loads((REPORTS / f"SETTINGS_{model}.json").read_text()); folder = model_dir(model, seed)
    if (folder / "FIT.json").exists():
        print("exists; skipping", folder); return
    folder.mkdir(parents=True, exist_ok=True); d, ctx = load_train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats(); syn, info = run_fit(model, d, ctx, s, s["epochs"], seed); syn.save(str(folder / "model.pkl"))
    out = dict(model=model, arm=ARM[model], fit_seed=seed, K=s["K"], epochs=s["epochs"], seconds=round(time.time() - t0, 1), script_sha256=digest(__file__), train_sha256=digest(SRC / "train.parquet"), **info)
    out.update(budget_seconds=BUDGET_S, over_budget=bool(info["train_seconds"] > 1.1 * BUDGET_S), gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), peak_rss_gb=peak_rss_gb())
    if model == "cpar":
        out["loss_first_last"] = [float(syn._model.loss_values.Loss.iloc[0]), float(syn._model.loss_values.Loss.iloc[-1])]
    write(folder / "FIT.json", out); write(REPORTS / f"FIT_{model}_{seed}.json", out); print("FIT", json.dumps({k: v for k, v in out.items() if k not in ("amount_stats", "epoch_seconds")}), flush=True)


def cmd_generate(a):
    from sdv.sequential import PARSynthesizer
    from sdv.single_table import CTGANSynthesizer
    model, seed = a.model, a.seed; assert seed in FITS; folder = model_dir(model, seed); info = json.loads((folder / "FIT.json").read_text()); arm = ARM[model]
    tctx = pd.read_parquet(SRC / "validation_context.parquet"); d, _ = load_train(); syn = (PARSynthesizer if model == "cpar" else CTGANSynthesizer).load(str(folder / "model.pkl"))
    for gs in (a.gens or GENS[seed]):
        dest = OUT / "stack/gen" / f"{arm}_{seed}" / f"generated_validation_{gs}.parquet"       # where the evaluation looks for an arm
        if dest.exists():
            print("exists; skipping", dest); continue
        t0 = time.time(); g, note = run_generate(model, syn, info, d, tctx, gs); assert list(g.columns) == COLS; dest.parent.mkdir(parents=True, exist_ok=True); g.to_parquet(dest, index=False); lab = g[Y].eq("1"); n = g.groupby("entity_id").size()
        rec = dict(arm=arm, model=model, fit_seed=seed, generation_seed=gs, events=int(len(g)), customers=int(g.entity_id.nunique()), frauds=int(lab.sum()), fraud_customers=int(g[lab].entity_id.nunique()),
                   rows_per_customer=dict(min=int(n.min()), median=float(n.median()), max=int(n.max())), rare_merchant_share=float(g[M].eq(RARE).mean()), cards_per_customer=float(g.groupby("entity_id")[CARD].nunique().mean()),
                   seconds=round(time.time() - t0, 1), sha256=digest(dest), **note)
        p = REPORTS / f"GENERATE_{model}_{seed}.json"; old = json.loads(p.read_text()) if p.exists() else []; write(p, old + [rec]); print("GENERATED", json.dumps(rec), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["smoke", "losscheck", "settings", "fit", "generate"]); ap.add_argument("--model", choices=list(ARM), required=True)
    ap.add_argument("--seed", type=int, default=FITS[0]); ap.add_argument("--gens", nargs="*", type=int); ap.add_argument("--form", choices=["whole", "segment"], default="segment"); a = ap.parse_args()
    {"smoke": cmd_smoke, "losscheck": cmd_losscheck, "settings": cmd_settings, "fit": cmd_fit, "generate": cmd_generate}[a.command](a)
