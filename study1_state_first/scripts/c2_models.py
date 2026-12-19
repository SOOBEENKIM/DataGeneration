"""C2 (study1_state_first/c2_other_families/PROTOCOL.md): the three other-family comparators on one year.

  ctgan  SDV CTGANSynthesizer, defaults (row-level; the low baseline)
  cpar   SDV PARSynthesizer with the applicable preprocessing of "Improve Fidelity and Utility of Synthetic Credit Card Transaction
         Time Series from Data-centric Perspective" (categorical strings; amount standardised then cubic root)
  tad    TimeAutoDiff, the released code at commit 1017c9e called unchanged, the values of its notebook Run_Uncongen.ipynb, windows of 200
Every rule that carries a model to this task is the registered one (PROTOCOL.md §2-§3); nothing is chosen from a result.
Training reads the TRAIN customers of the year only. Generation needs the number of target customers; only `cpar` reads the target
customers' static context, and for a confirmation year that file is sealed until C1 has been opened (--open-sealed is then required and
is refused unless the C1 gate file exists).
Run on the server with the existing environment, unchanged (NOT ./run), from /home/ssd-990/soobeenkim/DataGeneration:
  environments/cofseq/bin/python <abs>/study1_state_first/scripts/c2_models.py smoke --model ctgan        (CPU, tiny, numbers not kept)
  CUDA_VISIBLE_DEVICES=g ... settings --model ctgan            (2013 train: timing, vocabulary ladder, epoch rule -> SETTINGS_ctgan.json)
  CUDA_VISIBLE_DEVICES=g ... fit --model ctgan --year 2013 --seed 201321
  ... generate --model ctgan --year 2013 --seed 201321
"""
import argparse, hashlib, json, os, sys, time, types
from pathlib import Path

WS = Path("/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first")
OUT = WS / "artifacts/study1/c2_other_families"; EXT = OUT / "external/TimeAutoDiff"; REP = WS / "study1_state_first/c2_other_families/reports"
GATE = WS / "artifacts/study1/c1_confirmation_years/OPEN_SEALED"; RAW = WS / "artifacts/ibm_tabformer_v1/raw_events.parquet"
YEARS = (2015, 2016, 2018, 2019); MODELS = {"ctgan": 1, "cpar": 2, "tad": 3}
CORE = ["gap", "receiver_or_mark", "amount_or_numeric_value", "category", "use_chip", "event_is_fraud"]; STATIC = ["first_year", "cards_before", "events_per_year_before", "home_state"]
G, M, A, C, U, Y = CORE; RARE = "_RARE_"
LADDER = (None, 2000, 500, 100); BUDGET_S = 3 * 3600; DEFAULT_EPOCHS = {"ctgan": 300, "cpar": 128, "tad": 25000}; TAD_T = 200
TAD = dict(channels=64, hidden_size=512, num_layers=2, lr=2e-4, weight_decay=1e-6, batch_size=100, threshold=1, min_beta=1e-5, max_beta=0.1, emb_dim=128, time_dim=8, lat_dim=6,
           diff_hidden=200, diff_layers=2, diffusion_steps=100)       # Run_Uncongen.ipynb at commit 1017c9e
import numpy as np
import pandas as pd


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(v, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prep(year):
    return WS / ("artifacts/ibm_tabformer_v1/prepared" if year == 2013 else f"artifacts/ibm_years_v2/{year}/prepared")


def fit_seeds(year, model):
    return [year * 100 + 20 * MODELS[model] + f for f in (1, 2)]


def gen_seeds(year, model, seed):
    yi = 0 if year == 2013 else YEARS.index(year) + 1; f = seed - (year * 100 + 20 * MODELS[model]); assert f in (1, 2)
    return [20262000 + 1000 * MODELS[model] + 10 * (10 * yi + f) + j for j in (0, 1)]


def seed_all(s):
    import random, torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- epoch clock (amendment 3)
EPOCH_T = []      # wall-clock time at the start of every epoch of the current CTGAN / CPAR fit, and at the end of the last one


class _Clock:
    """Stands in for the progress bar of the library's training loop (`tqdm(range(epochs), disable=True)` in our runs) and records when each
    epoch starts. It yields the same integers and touches no random number, so the fit is unchanged."""
    def __init__(self, it, **kw):
        self.it = it

    def __iter__(self):
        for x in self.it:
            EPOCH_T.append(time.time())
            if (len(EPOCH_T) - 1) % 10 == 0:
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


def load_train(year, limit=None):
    d = pd.read_parquet(prep(year) / "train.parquet").sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); ctx = pd.read_parquet(prep(year) / "train_context.parquet")
    if limit:
        keep = np.sort(d.entity_id.unique())[:limit]; d = d[d.entity_id.isin(keep)].reset_index(drop=True); ctx = ctx[ctx.customer_id.isin(keep)].reset_index(drop=True)
    d[G] = pd.to_numeric(d[G], errors="coerce").fillna(0.0).astype(float); d[A] = pd.to_numeric(d[A], errors="coerce").astype(float)      # first gap of a customer = 0, as in the TabularARGN preparation
    for c in (M, C, U, Y):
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
    d[G] = pd.to_numeric(d[G], errors="coerce").clip(lower=0).round().astype(float); d.loc[d.event_index.eq(0), G] = np.nan; d[A] = pd.to_numeric(d[A], errors="coerce").astype(float).round(2)
    lab = d[Y].astype(str).str.strip().str.lower().isin(["1", "true", "1.0"]); d[Y] = np.where(lab, "1", "0")
    for c in (M, C, U):
        d[c] = d[c].astype(str)
    return d[["entity_id", "event_index", *CORE]].reset_index(drop=True)


def target(year, split, need_context, open_sealed):
    """Synthetic customers = as many as the target split has. Only the number of customers (and, for cpar, the static context) is used."""
    p = prep(year) / f"{split}_context.parquet"
    if year != 2013:
        assert split == "test" and open_sealed and GATE.exists(), "a confirmation-year context file is sealed until C1 has been opened (gate file) and --open-sealed is passed"
    else:
        assert split == "validation", "2013: development customers only (the 2013 test was opened once and is not read again)"
    return pd.read_parquet(p)


def draw_lengths(d, n, rng):
    """Registered: lengths are drawn from the train customers' length distribution, never from the target customers."""
    return rng.choice(d.groupby("entity_id", sort=False).size().to_numpy(), size=n, replace=True)


def oom(e):
    return isinstance(e, MemoryError) or "out of memory" in str(e).lower() or "unable to allocate" in str(e).lower()


# ---------------------------------------------------------------- CTGAN
def ctgan_meta(df):
    from sdv.metadata import SingleTableMetadata
    md = SingleTableMetadata(); md.detect_from_dataframe(df)
    for c in df.columns:
        md.update_column(c, sdtype="numerical" if c in (G, A) else "categorical")
    return md


def ctgan_fit(d, K, epochs, seed, cuda):
    from sdv.single_table import CTGANSynthesizer
    b, n_m = bucket(d, K); df = b[CORE].copy(); seed_all(seed); syn = CTGANSynthesizer(ctgan_meta(df), epochs=epochs, cuda=cuda, verbose=False)
    clock("ctgan.synthesizers.ctgan"); t0 = time.time(); syn.fit(df)
    return syn, dict(merchant_values=n_m, rows=int(len(df)), **clock_info(t0))


def ctgan_generate(syn, d, n_customers, ids, seed):
    seed_all(seed); rng = np.random.default_rng(seed); L = draw_lengths(d, n_customers, rng); rows = syn.sample(num_rows=int(L.sum())).reset_index(drop=True)
    rows["seq"] = np.repeat(np.arange(n_customers), L); return finish(rows, ids)


# ---------------------------------------------------------------- CPAR
def cpar_frame(d, ctx, K, stats=None):
    b, n_m = bucket(d, K); df = b[["entity_id", *CORE]].merge(ctx.rename(columns={"customer_id": "entity_id"})[["entity_id", *STATIC]], on="entity_id", how="left", validate="many_to_one")
    stats = stats or dict(mean=float(df[A].mean()), sd=float(df[A].std()))
    df[A] = np.cbrt((df[A] - stats["mean"]) / stats["sd"])           # schema 5 of the CPAR paper: standardise, then cubic root
    df["home_state"] = df.home_state.astype(str); return df, stats, n_m


def cpar_meta(df):
    from sdv.metadata import SingleTableMetadata
    md = SingleTableMetadata(); md.detect_from_dataframe(df)
    for c in df.columns:
        md.update_column(c, sdtype="id" if c == "entity_id" else "numerical" if c in (G, A, "first_year", "cards_before", "events_per_year_before") else "categorical")
    md.set_sequence_key("entity_id"); return md


def cpar_fit(d, ctx, K, epochs, seed, cuda):
    from sdv.sequential import PARSynthesizer
    df, stats, n_m = cpar_frame(d, ctx, K); seed_all(seed); syn = PARSynthesizer(cpar_meta(df), context_columns=STATIC, epochs=epochs, cuda=cuda, verbose=False)
    clock("deepecho.models.par"); t0 = time.time(); syn.fit(df)
    syn._c2_home_states = ctx.home_state.astype(str).value_counts().index.tolist()          # train values, most frequent first (kept with the saved model)
    return syn, dict(merchant_values=n_m, rows=int(len(df)), amount_stats=stats, **clock_info(t0))


def cpar_generate(syn, stats, tctx, seed):
    seed_all(seed); c = tctx.rename(columns={"customer_id": "entity_id"})[["entity_id", *STATIC]].copy(); c["home_state"] = c.home_state.astype(str)
    seen = set(syn._c2_home_states); mode = syn._c2_home_states[0]; c["home_state"] = c.home_state.where(c.home_state.isin(seen), mode)       # amendment 1: a home state absent from train -> the most frequent train value
    # SDV 1.38.0 `sample_sequential_columns` fails when EVERY context column is given (its conditional sampler is left with zero free
    # dimensions). These two calls are the remainder of that same function: transform the given context, then sample the sequences.
    out = syn._sample(syn._process_context_columns(c.copy())).reset_index(drop=True); ids = c.entity_id.to_numpy()
    out["seq"] = pd.Categorical(out.entity_id, categories=ids).codes; assert (out.seq >= 0).all(); out = out.sort_values("seq", kind="stable")
    out[A] = (pd.to_numeric(out[A], errors="coerce").astype(float) ** 3) * stats["sd"] + stats["mean"]      # inverse of the amount transform
    return finish(out, ids)


# ---------------------------------------------------------------- TimeAutoDiff (released code, unchanged; two absent cosmetic / unused imports are stood in for)
def tad_import(device):
    for name, attrs in (("rich", {}), ("rich.progress", {}), ("pygrinder", {"mcar": None, "seq_missing": None, "block_missing": None})):
        if name not in sys.modules:
            try:
                __import__(name)
            except Exception:
                m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
    rp = sys.modules["rich.progress"]
    if not hasattr(rp, "Progress"):
        class Progress:            # stand-in for the progress bar only; no effect on any computation
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def add_task(self, *a, **k): return 0
            def update(self, *a, **k): pass
            def advance(self, *a, **k): pass
        rp.Progress = Progress; sys.modules["rich"].progress = rp
    if str(EXT) not in sys.path:
        sys.path.insert(0, str(EXT))
    import process_edited as pce, VAE as vae, DIFF as diff
    pce.device = device          # the released file hard-codes 'cuda' here; needed only so that the CPU code check can run
    return pce, vae, diff


def tad_stamps(d, year):
    """Calendar time of the train rows (raw event table, train customers of the year), joined on (customer, event index)."""
    roles = pd.read_parquet(prep(year) / "roles.parquet"); keep = roles[roles.split.eq("train") & roles.customer_id.isin(d.entity_id.unique())]
    raw = pd.read_parquet(RAW, columns=["user", "year", "timestamp"]); raw = raw[raw.year.eq(year) & raw.user.isin(keep.user)].sort_values(["user", "timestamp"], kind="stable")
    raw["event_index"] = raw.groupby("user", sort=False).cumcount(); raw = raw.merge(keep[["user", "customer_id"]], on="user").rename(columns={"customer_id": "entity_id"})
    m = d[["entity_id", "event_index"]].merge(raw[["entity_id", "event_index", "timestamp"]], on=["entity_id", "event_index"], how="left", validate="one_to_one"); assert m.timestamp.notna().all()
    return pd.to_datetime(m.timestamp, unit="s") if np.issubdtype(m.timestamp.dtype, np.number) else pd.to_datetime(m.timestamp)


def tad_encode_time(dates):
    """dataprovider_pypots.cyclical_encode of the released code (periods 3 / 12 / 365 / 24), written out because that module imports packages that are not installed."""
    t = pd.DatetimeIndex(dates); f = lambda v, p: (np.sin(v / p * 2 * np.pi), np.cos(v / p * 2 * np.pi)); cols = []
    for v, p in ((t.year.values, 3), (t.month.values, 12), (t.day_of_year.values, 365), (t.hour.values, 24)):
        cols += list(f(v.astype(float), p))
    return np.stack(cols, axis=1).astype("float32")


def tad_data(d, year, seed, device):
    import torch
    pce, vae, diff = tad_import(device)
    feat = pd.DataFrame({Y: d[Y].astype(int).to_numpy()}); chan, chan_values = pd.factorize(d[U]); feat[U] = chan.astype(int)       # 3 levels -> the code's categorical branch
    feat[G] = d[G].to_numpy(float); mer, mer_values = pd.factorize(d[M]); feat[M] = mer.astype(int); feat[A] = d[A].to_numpy(float); cat, cat_values = pd.factorize(d[C]); feat[C] = cat.astype(int)
    parser = pce.DataFrameParser().fit(feat, TAD["threshold"]); X = parser.transform().astype("float32"); order = parser.column_name(); info = parser.datatype_info()
    assert order[:2] == [Y, U] and set(order[2:]) == {G, M, A, C} and info["n_bins"] + info["n_cats"] == 2, (info, order)      # merchant and category are numerical in the released code (more than 25 values)
    if U in parser.categorical_columns:
        assert all(int(k) == int(v) for k, v in parser.encoders[U].mapping.items()), "channel codes are not kept by the code's label encoder"
    tinfo = tad_encode_time(tad_stamps(d, year)); starts = []
    for e, g in d.groupby("entity_id", sort=False).indices.items():
        starts += [g[0] + k * TAD_T for k in range(len(g) // TAD_T)]             # complete non-overlapping windows of 200 rows per train customer
    starts = np.asarray(starts); idx = starts[:, None] + np.arange(TAD_T)[None, :]; W = torch.tensor(X[idx]); TI = torch.tensor(tinfo[idx])
    perm = np.random.default_rng(seed).permutation(len(W)); n_tr = int(0.8 * len(W)); n_va = int(0.1 * len(W)); tr, va = perm[:n_tr], perm[n_tr:n_tr + n_va]
    dd = dict(parser=parser, n_steps=TAD_T, n_features=W.shape[-1])
    for name, sel in (("train", tr), ("val", va)):
        dd[f"response_{name}"] = W[sel]; dd[f"target_mask_{name}"] = torch.ones_like(W[sel]); dd[f"cond_{name}"] = torch.zeros_like(W[sel]); dd[f"time_info_{name}"] = TI[sel]
    scale = {c: (float(feat[c].min()), float(feat[c].max())) for c in (G, M, A, C)}
    return dd, feat, dict(order=order, scale=scale, chan_values=list(map(str, chan_values)), mer_values=list(map(str, mer_values)), cat_values=list(map(str, cat_values)), windows=int(len(W)), train_windows=int(len(tr)))


def tad_fit(d, year, iters, seed, device):
    pce, vae, diff = tad_import(device); seed_all(seed); dd, feat, meta = tad_data(d, year, seed, device); h = TAD
    t0 = time.time(); ds = vae.train_autoencoder(feat, h["channels"], h["hidden_size"], h["num_layers"], h["lr"], h["weight_decay"], iters, h["batch_size"], h["threshold"], h["min_beta"], h["max_beta"], h["emb_dim"], h["time_dim"], h["lat_dim"], device, dd)
    t1 = time.time(); model = diff.train_diffusion(ds[1], feat, dd, h["diff_hidden"], h["diff_layers"], h["diffusion_steps"], iters, len(ds[1])); t2 = time.time()
    return dict(ae=ds[0], diff=model, dd=dd, meta=meta), dict(windows=meta["windows"], train_windows=meta["train_windows"], iterations_each=iters,
                                                               stage_seconds=[round(t1 - t0, 1), round(t2 - t1, 1)], train_seconds=round(t2 - t0, 1))   # amendment 3: the two training calls only


def tad_generate(fit, d, n_customers, ids, seed, device, chunk=256):
    import torch
    pce, vae, diff = tad_import(device); seed_all(seed); rng = np.random.default_rng(seed); L = draw_lengths(d, n_customers, rng); nw = np.ceil(L / TAD_T).astype(int); B = int(nw.sum())
    dd, meta, ae = fit["dd"], fit["meta"], fit["ae"]; pick = rng.integers(0, len(dd["time_info_train"]), size=B); out = []          # time condition: a train window drawn at random (as the released notebook does)
    for a in range(0, B, chunk):
        ti = dd["time_info_train"][pick[a:a + chunk]].to(device); b = len(ti); mask = torch.ones(b, TAD_T, dd["n_features"], device=device); cond = torch.zeros_like(mask)
        t_grid = torch.linspace(0, 1, TAD_T).view(1, -1, 1).to(device)
        with torch.no_grad():
            z = diff.sample(t_grid.repeat(b, 1, 1), b, TAD_T, TAD["lat_dim"], TAD["diffusion_steps"], fit["diff"], ti, cond, mask); g = ae.decoder(z.to(device), mask, cond)
        out.append(pce.convert_to_tensor(dd["parser"], g, TAD["threshold"], b, TAD_T).detach().cpu().numpy())
    S = np.concatenate(out).reshape(B * TAD_T, -1); col = {c: S[:, i] for i, c in enumerate(meta["order"])}; rows = pd.DataFrame({Y: col[Y].round().astype(int).astype(str)})
    rows[U] = np.asarray(meta["chan_values"], dtype=object)[np.clip(col[U].round().astype(int), 0, len(meta["chan_values"]) - 1)]
    inv = lambda c: col[c] * (meta["scale"][c][1] - meta["scale"][c][0] + 1e-7) + meta["scale"][c][0]                                   # inverse of the code's min-max scaling
    rows[G] = inv(G); rows[A] = inv(A)
    for c, vals in ((M, meta["mer_values"]), (C, meta["cat_values"])):               # numeric codes back to the nearest value, as the released post-processing implies
        rows[c] = np.asarray(vals, dtype=object)[np.clip(np.rint(inv(c)).astype(int), 0, len(vals) - 1)]
    win = np.repeat(np.arange(B), TAD_T); seq_of_win = np.repeat(np.arange(n_customers), nw); rows["seq"] = seq_of_win[win]; rows["pos"] = rows.groupby("seq", sort=False).cumcount()
    rows = rows[rows.pos < L[rows.seq.to_numpy()]].drop(columns="pos"); return finish(rows, ids)


# ---------------------------------------------------------------- commands
def run_fit(model, d, ctx, year, K, epochs, seed, cuda):
    if model == "ctgan":
        return ctgan_fit(d, K, epochs, seed, cuda)
    if model == "cpar":
        return cpar_fit(d, ctx, K, epochs, seed, cuda)
    return tad_fit(d, year, epochs, seed, "cuda" if cuda else "cpu")


def run_generate(model, fit, info, d, tctx, seed, cuda):
    ids = tctx.customer_id.to_numpy()
    if model == "ctgan":
        return ctgan_generate(fit, d, len(ids), ids, seed)
    if model == "cpar":
        return cpar_generate(fit, info["amount_stats"], tctx, seed)
    return tad_generate(fit, d, len(ids), ids, seed, "cuda" if cuda else "cpu")


def cmd_smoke(model):
    """Code check only: 2013 train, 40 customers, 2 epochs (tad: 30 iterations), CPU, 12 synthetic customers. Numbers are not kept."""
    d, ctx = load_train(2013, limit=40); t0 = time.time(); fit, info = run_fit(model, d, ctx, 2013, 100, 30 if model == "tad" else 2, 1, False)
    tctx = pd.read_parquet(prep(2013) / "validation_context.parquet").head(12); g = run_generate(model, fit, info, d, tctx, 2, False)
    assert list(g.columns) == ["entity_id", "event_index", *CORE] and g.entity_id.nunique() == 12 and g[Y].isin(["0", "1"]).all() and g[A].notna().all() and g.loc[g.event_index.gt(0), G].notna().all()
    sys.path.insert(0, str(WS)); import benchmarks.fraud_utility as fu
    fu.configure(d); f = fu.features(g); assert len(f) == len(g) and np.isfinite(f[list(fu.ROW) + fu.HISTORY].to_numpy(dtype=float)).all()
    print("SMOKE ok", model, dict(rows=len(g), customers=int(g.entity_id.nunique()), rows_per_customer=[int(g.groupby("entity_id").size().min()), int(g.groupby("entity_id").size().max())], seconds=round(time.time() - t0, 1), info={k: v for k, v in info.items() if k != "amount_stats"}))
    print(g.head(4).to_string())


def cmd_settings(model):
    """PROTOCOL.md §2 on 2013 train, on the GPU: time one epoch (or 100 iterations), walk the vocabulary ladder, apply the epoch rule."""
    import torch
    assert torch.cuda.is_available(); d, ctx = load_train(2013); res = dict(model=model, year=2013, budget_seconds=BUDGET_S, default_epochs=DEFAULT_EPOCHS[model], trials=[]); n = 300 if model == "tad" else 6
    for K in ((None,) if model == "tad" else LADDER):
        tr = dict(K=K)
        if model != "tad":       # amendment 1: a ladder step whose estimated memory exceeds the cap is not attempted on the shared server
            width = bucket(d, K)[1] + d[C].nunique() + d[U].nunique() + 2 + 20; est = len(d) * width * (8 if model == "ctgan" else 12) / 2 ** 30; cap = 40 if model == "ctgan" else 20
            tr.update(one_hot_width=int(width), estimated_gb=round(est, 1), cap_gb=cap)
            if est > cap:
                tr.update(out_of_memory=True, error="estimated memory above the cap; not attempted"); res["trials"].append(tr); print("TRIAL", json.dumps(tr), flush=True); continue
        try:
            # Amendment 3: the epoch length is read INSIDE one run, from the clock of the training loop itself. (Before, it was the difference
            # of two whole runs of 1 and 3 epochs, each dominated by about 17 minutes of preprocessing: that gave 33.7 s for CTGAN and was wrong.)
            # ctgan / cpar: 6 epochs, mean of epochs 2-6. tad: 300 iterations of each stage; one "epoch" = one iteration of both stages.
            t0 = time.time(); fit, info = run_fit(model, d, ctx, 2013, K, n, 0, True); total = time.time() - t0; del fit
            per = max(info["train_seconds"] / n if model == "tad" else float(np.mean(info["epoch_seconds"][1:])), 1e-9)
            tr.update(timed_epochs=n, seconds_total=round(total, 1), train_seconds=info["train_seconds"], epoch_seconds=info.get("epoch_seconds", info.get("stage_seconds")), seconds_per_epoch=per,
                      epochs=int(min(DEFAULT_EPOCHS[model], BUDGET_S // per)), gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        except Exception as e:
            if not oom(e):
                raise
            tr.update(out_of_memory=True, error=str(e)[:200])
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); res["trials"].append(tr); print("TRIAL", json.dumps(tr), flush=True)
        if not tr.get("out_of_memory") and tr["epochs"] >= DEFAULT_EPOCHS[model] / 4:
            break
    ok = [t for t in res["trials"] if not t.get("out_of_memory")]; assert ok, "no ladder step fits in memory"
    pick = next((t for t in ok if t["epochs"] >= DEFAULT_EPOCHS[model] / 4), ok[-1]); res.update(K=pick["K"], epochs=max(1, pick["epochs"]), rule="largest K whose timing run fits in memory and whose epoch rule gives at least a quarter of the default; else the last step that fits")
    write(REP / f"SETTINGS_{model}.json", res); print("SETTINGS", json.dumps({k: res[k] for k in ("model", "K", "epochs")}))


def model_dir(year, model, seed):
    return OUT / str(year) / model / f"fit_{seed}"


def cmd_fit(model, year, seed):
    import pickle, torch
    assert torch.cuda.is_available() and seed in fit_seeds(year, model), (year, seed); s = json.loads((REP / f"SETTINGS_{model}.json").read_text()); folder = model_dir(year, model, seed)
    if (folder / "FIT.json").exists():
        print("exists; skipping", folder); return
    folder.mkdir(parents=True, exist_ok=True); d, ctx = load_train(year); t0 = time.time(); fit, info = run_fit(model, d, ctx, year, s["K"], s["epochs"], seed, True)
    if model == "tad":
        torch.save(dict(ae=fit["ae"], diff=fit["diff"], dd=fit["dd"], meta=fit["meta"]), folder / "model.pt")
    else:
        fit.save(str(folder / "model.pkl"))
    out = dict(model=model, year=year, fit_seed=seed, K=s["K"], epochs=s["epochs"], seconds=round(time.time() - t0, 1), script_sha256=digest(__file__), train_sha256=digest(prep(year) / "train.parquet"), **info)
    out.update(budget_seconds=BUDGET_S, over_budget=bool(info["train_seconds"] > 1.1 * BUDGET_S))        # amendment 3: the training time of every fit is recorded against the registered budget
    write(folder / "FIT.json", out); write(REP / str(year) / f"FIT_{model}_{seed}.json", out); print("FIT", json.dumps({k: v for k, v in out.items() if k not in ("amount_stats", "epoch_seconds")}), flush=True)


def cmd_generate(model, year, seed, open_sealed):
    import torch
    folder = model_dir(year, model, seed); info = json.loads((folder / "FIT.json").read_text()); split = "validation" if year == 2013 else "test"; cuda = torch.cuda.is_available()
    tctx = target(year, split, model == "cpar", open_sealed); d, _ = load_train(year)
    if model == "tad":
        tad_import("cuda" if cuda else "cpu"); fit = torch.load(folder / "model.pt", map_location="cuda" if cuda else "cpu")
    else:
        from sdv.sequential import PARSynthesizer
        from sdv.single_table import CTGANSynthesizer
        fit = (PARSynthesizer if model == "cpar" else CTGANSynthesizer).load(str(folder / "model.pkl"))
    for gs in gen_seeds(year, model, seed):
        dest = folder / f"generated_{split}_{gs}.parquet"
        if dest.exists():
            continue
        t0 = time.time(); g = run_generate(model, fit, info, d, tctx, gs, cuda); g.to_parquet(dest, index=False); lab = g[Y].eq("1")
        write(folder / f"generation_{split}_{gs}.json", dict(model=model, year=year, fit_seed=seed, generation_seed=gs, split=split, events=int(len(g)), customers=int(g.entity_id.nunique()), frauds=int(lab.sum()),
                                                            fraud_customers=int(g[lab].entity_id.nunique()), seconds=round(time.time() - t0, 1), sha256=digest(dest)))
        print("GENERATED", model, year, seed, gs, len(g), int(lab.sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["smoke", "settings", "fit", "generate"]); ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--year", type=int); ap.add_argument("--seed", type=int); ap.add_argument("--open-sealed", action="store_true"); a = ap.parse_args()
    import torch
    if a.command != "smoke" and torch.cuda.is_available():
        torch.zeros(1, device="cuda")   # amendment 2: open the CUDA context at once so that the job is visible to every GPU dispatcher before its CPU preprocessing; uses no random number
    {"smoke": lambda: cmd_smoke(a.model), "settings": lambda: cmd_settings(a.model), "fit": lambda: cmd_fit(a.model, a.year, a.seed), "generate": lambda: cmd_generate(a.model, a.year, a.seed, a.open_sealed)}[a.command]()
