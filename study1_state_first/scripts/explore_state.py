"""explore_state_v1: a persisting exploration state inside the generator (study1_state_first/explore_state_v1/PROTOCOL.md).

Data property (new_merchant_share_v1): in real card transactions a customer's first-visit merchants come in bursts, and the detector
uses that arrangement. The adopted stack decides "first visit?" row by row. Here every normal row gets a state decided FIRST, before
gap, merchant and category:
    s = 1 (exploring) when at least THRESH first-visit rows lie within HALF rows on either side (train labels; position >= MIN_POS)
Trained parts, on the frozen native backbone (same pattern as the fraud-routed heads):
    state head     : P(s = 1 | the backbone's input to the row's first output column, previous state, age of its run, position)
    explore heads  : copies of the regressor + predictor of gap, merchant and category, trained on exploring rows only; rows with
                     s = 1 are routed to them (rows with s = 0 keep the native heads, fraud rows keep the fraud heads)
At generation the state is sampled by the state head and carried from row to row; the merchant module takes the first-visit
probability of the row's state, and for exploring rows the first-visit merchant comes from the explore head.
Train customers only; never reads a development or test row.
"""
import copy
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mostlyai.engine._common import get_cardinalities
from mostlyai.engine._tabular.training import BatchCollator
from benchmarks.argn_merchant_memory import MERCHANT, RARE, SMOOTH, pos_bin
from benchmarks.argn_output_heads import LABEL, argn_column, build_model, label_first_order
from benchmarks.argn_routed_heads import _valid_mask

GAP, CATEGORY = "gap", "category"
ROUTED_EX = (GAP, MERCHANT, CATEGORY)
HALF, THRESH, MIN_POS, MAX_AGE = 3, 2, 20, 21
EDGES = [1, 5, 20, 50, 100, 200, 400, 800, 1600]          # position bins of the state head; bin >= FIRST_BIN means position >= MIN_POS
FIRST_BIN = EDGES.index(MIN_POS) + 1
K_S, K_PREV, K_AGE, K_POS = "tgt:ex/s__x", "tgt:ex/prev__x", "tgt:ex/age__x", "tgt:ex/pos__x"   # "tgt:" so that the engine's collator slices and pads them with the row
PARTS = ("explore_regressors.", "explore_predictors.", "state_head.", "state_embed.")


def state_labels(new, fraud):
    """s per row of one customer. new: first-visit flags of all rows; fraud: 0/1."""
    n = len(new); i = np.arange(n); c = np.concatenate([[0], np.cumsum(new)])
    dense = (c[np.minimum(i + HALF + 1, n)] - c[np.maximum(i - HALF, 0)]) >= THRESH
    return (dense & (np.asarray(fraud) == 0) & (i >= MIN_POS)).astype(np.int64)


def carried(s):
    """What the generator carries into a row: the previous row's state and the length of the run that ends there (0 at the first row)."""
    n = len(s); prev = np.zeros(n, dtype=np.int64); age = np.zeros(n, dtype=np.int64); run = 0
    for i in range(n):
        if i > 0:
            prev[i] = s[i - 1]; age[i] = min(run, MAX_AGE)
        run = run + 1 if (i > 0 and s[i] == s[i - 1]) else 1
    return prev, age


def first_visits(merchant):
    return (~pd.Series(np.asarray(merchant).astype(str)).duplicated()).to_numpy().astype(np.int64)


def side_records(ws, stats, part):
    """The fit's encoded sequences of one partition ('trn' / 'val') with the state columns added. The raw rows come from the
    workspace's own tgt-data (same customers, same order); the merchant codes are compared to make sure the rows line up."""
    enc_path = [p for p in (ws.encoded_data_trn if part == "trn" else ws.encoded_data_val).fetch_all()][0]
    enc = pd.read_parquet(enc_path); raw = pd.read_parquet(Path(enc_path).parents[1] / "tgt-data" / Path(enc_path).name)
    mkey = argn_column(stats, MERCHANT) + "__cat"; lkey = argn_column(stats, LABEL) + "__cat"
    codes = {str(k): int(v) for k, v in stats["columns"][MERCHANT]["codes"].items()}; rare = codes[RARE]; fraud_code = int(stats["columns"][LABEL]["codes"]["1"])
    raws = []; index = {}
    for cid, g in raw.groupby("customer_id", sort=False):       # the encoded partition holds the same customers in another order; long sequences are cut
        m = g[MERCHANT].astype(str).to_numpy(); code = np.array([codes.get(x, rare) for x in m]); y = pd.to_numeric(g[LABEL], errors="coerce").fillna(0).astype(int).eq(1).astype(int).to_numpy()
        s = state_labels(first_visits(m), y); prev, age = carried(s); raws.append((code, y, s, prev, age)); index.setdefault(tuple(code[:20]), []).append(len(raws) - 1)
    assert len(raws) == len(enc), (len(raws), len(enc))
    records = enc.to_dict("records"); totals = dict(rows=0, normal_scored=0, explore=0, cut_sequences=0, shifted_sequences=0); used = set()
    for r in records:
        e = np.asarray(r[mkey]).reshape(-1); n = len(e); found = None
        for k in index.get(tuple(e[:20]), []) + [k for k in range(len(raws)) if len(raws[k][0]) > n]:   # same start first; otherwise a window of a longer sequence
            code = raws[k][0]
            if k in used or len(code) < n:
                continue
            if np.array_equal(code[:n], e):
                found = (k, 0); break
            starts = np.flatnonzero(code[: len(code) - n + 1] == e[0])
            hit = [o for o in starts if np.array_equal(code[o:o + n], e)]
            if hit:
                found = (k, int(hit[0])); break
        assert found is not None, "an encoded sequence has no raw counterpart"
        k, o = found; used.add(k); code, y, s, prev, age = raws[k]
        assert np.array_equal(y[o:o + n], (np.asarray(r[lkey]).reshape(-1) == fraud_code).astype(int)), "labels of encoded rows and raw rows differ"
        pos = np.searchsorted(EDGES, np.arange(o, o + n), side="right"); r[K_S], r[K_PREV], r[K_AGE], r[K_POS] = s[o:o + n], prev[o:o + n], age[o:o + n], pos
        scored = (y[o:o + n] == 0) & (np.arange(o, o + n) >= MIN_POS); totals["rows"] += n; totals["normal_scored"] += int(scored.sum()); totals["explore"] += int(s[o:o + n].sum())
        totals["cut_sequences"] += int(n < len(code)); totals["shifted_sequences"] += int(o > 0)
    return records, totals


def fit_explore_gate(train):
    """P(first visit | normal row, state, the merchant module's position bin) on the train table, plus what the labels look like."""
    d = train.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
    y = pd.to_numeric(d[LABEL], errors="coerce").fillna(0).astype(int).eq(1).astype(int).to_numpy()
    new = (~d.duplicated(["entity_id", MERCHANT])).to_numpy().astype(np.int64); pos = d.groupby("entity_id", sort=False).cumcount().to_numpy()
    s = np.zeros(len(d), dtype=np.int64); start = np.flatnonzero(pos == 0); end = np.r_[start[1:], len(d)]; runs = []
    for a, b in zip(start, end):
        s[a:b] = state_labels(new[a:b], y[a:b]); x = s[a:b]; cut = np.flatnonzero(np.diff(x)) + 1; seg = np.split(x, cut)
        runs += [len(q) for q in seg if q[0] == 1]
    bins = pos_bin(pos); nb = int(bins.max()) + 1; normal = (y == 0) & (pos > 0); gate = np.zeros((2, nb)); counts = []
    for k in (0, 1):
        for b in range(nb):
            sel = normal & (s == k) & (bins == b); gate[k, b] = (new[sel].sum() + SMOOTH) / (sel.sum() + 2 * SMOOTH) if sel.any() else np.nan
            counts.append(dict(state=k, bin=b, rows=int(sel.sum()), first_visits=int(new[sel].sum())))
    gate[0] = np.where(np.isnan(gate[0]), 1.0, gate[0])       # the first row of a table is always a first visit (the merchant module forces it anyway)
    gate[1] = np.where(np.isnan(gate[1]), gate[0], gate[1]); assert not np.isnan(gate).any()
    scored = (y == 0) & (pos >= MIN_POS)
    return dict(explore_gate=gate.tolist(), counts=counts, rule=dict(half=HALF, threshold=THRESH, min_position=MIN_POS),
                explore_share=float(s[scored].mean()), first_visit_rate=dict(explore=float(new[scored & (s == 1)].mean()), other=float(new[scored & (s == 0)].mean())),
                first_visits_inside=float(new[scored & (s == 1)].sum() / max(new[scored].sum(), 1)), run_length=dict(mean=float(np.mean(runs)), median=float(np.median(runs))),
                train_rows=int(len(d)), train_customers=int(d.entity_id.nunique()))


def attach_explore(model, stats, hooks, columns=ROUTED_EX, hidden=128):
    """Add the explore heads (initialised from the native heads) and the state head. hooks=True installs the training-time routing
    (teacher-forced state in model.ex_route); at generation explore_module installs its own hooks. Call after the native weights are loaded."""
    sub = [k for k in model.tgt_cardinalities if k.startswith(tuple(argn_column(stats, c) + "__" for c in columns))]
    gap_key = [k for k in model.tgt_cardinalities if k.startswith(argn_column(stats, GAP) + "__")][0]
    model.explore_regressors = nn.ModuleDict({k: copy.deepcopy(model.regressors.get(k)) for k in sub})
    model.explore_predictors = nn.ModuleDict({k: copy.deepcopy(model.predictors.predictors[k]) for k in sub})
    model.state_embed = nn.ModuleDict(dict(prev=nn.Embedding(2, 4), age=nn.Embedding(MAX_AGE + 1, 8), pos=nn.Embedding(len(EDGES) + 1, 8)))
    model.state_head = nn.Sequential(nn.Linear(model.regressors.get(gap_key)[0].in_features + 20, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    model.state_embed.to(model.device); model.state_head.to(model.device)
    model.ex_route = None; model.ex_capture = None; model.ex_gap_key = gap_key; model.ex_sub_columns = sub
    if hooks:
        def regress(module, args, output):
            regressor_in, sub_col = args
            if sub_col == gap_key:
                model.ex_capture = torch.cat(regressor_in, dim=-1)
            if model.ex_route is None or sub_col not in model.explore_regressors:
                return output
            return torch.where(model.ex_route, explore_regress(model, module, regressor_in, sub_col), output)

        def predict(module, args, output):
            x, sub_col = args
            if model.ex_route is None or sub_col not in model.explore_predictors:
                return output
            return torch.where(model.ex_route, model.explore_predictors[sub_col](x), output)

        model.regressors.register_forward_hook(regress); model.predictors.register_forward_hook(predict)
    return sub


def explore_regress(model, module, regressor_in, sub_col):
    x = torch.cat(regressor_in, dim=-1)
    for layer in model.explore_regressors[sub_col]:        # as mostlyai.engine Regressors.forward
        x = module.dropout(x); x = layer(x)
    return nn.ReLU()(x)


def state_logit(model, h, prev, age, pos):
    f = torch.cat([h, model.state_embed["prev"](prev), model.state_embed["age"](age.clamp(max=MAX_AGE)), model.state_embed["pos"](pos)], dim=-1)
    return model.state_head(f).squeeze(-1)


def part_names(model):
    return [n for n, _ in model.named_parameters() if n.startswith(PARTS)]


def train_explore(ws, out_dir, seed, device="cuda", max_epochs=100, patience=5, batch_size=8, window=100, lr=1e-3, log=print):
    """State head: BCE on normal rows at position >= MIN_POS. Explore heads: unweighted CE on exploring rows only. The backbone is frozen.
    Early stopping separately for the state head and for each explore column on the internal-validation customers (full sequences)."""
    torch.manual_seed(seed); np.random.seed(seed)
    ts = ws.tgt_stats.read(); card = get_cardinalities(ts); order = label_first_order(ts, card)
    model, ts, card = build_model(ws, device, order); attach_explore(model, ts, hooks=True)
    lkey = argn_column(ts, LABEL) + "__cat"; fraud_code = int(ts["columns"][LABEL]["codes"]["1"])
    col_keys = {c: [k for k in card if k.startswith(argn_column(ts, c) + "__")] for c in ROUTED_EX}
    names = set(part_names(model))
    for n, prm in model.named_parameters():
        prm.requires_grad_(n in names)
    params = [prm for n, prm in model.named_parameters() if n in names]
    groups = {c: [n for n in names if n.startswith(("explore_regressors.", "explore_predictors.")) and any(k in n for k in col_keys[c])] for c in ROUTED_EX}
    groups["state"] = [n for n in names if n.startswith(("state_head.", "state_embed."))]
    assert all(groups.values()) and sum(len(v) for v in groups.values()) == len(names)
    trn, trn_tot = side_records(ws, ts, "trn"); val, val_tot = side_records(ws, ts, "val")
    trn_loader = DataLoader(trn, shuffle=True, batch_size=batch_size, collate_fn=BatchCollator(True, window, torch.device(device)))
    val_loader = DataLoader(val, shuffle=False, batch_size=batch_size // 2, collate_fn=BatchCollator(True, None, torch.device(device)))
    opt = torch.optim.Adam(params, lr=lr); ce_fn = nn.CrossEntropyLoss(reduction="none"); bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    def losses(batch, routed=True):
        s = batch[K_S].squeeze(-1); valid = _valid_mask(batch); normal = ~batch[lkey].squeeze(-1).eq(fraud_code)
        model.ex_route = s.eq(1).unsqueeze(-1) if routed else None
        output, _ = model(batch, mode="trn"); model.ex_route = None
        ex = valid & s.eq(1); scored = valid & normal & batch[K_POS].squeeze(-1).ge(FIRST_BIN)
        ce = {c: sum(ce_fn(output[k].transpose(1, 2), batch[k].squeeze(2)) for k in col_keys[c]) for c in ROUTED_EX}
        logit = state_logit(model, model.ex_capture.detach(), batch[K_PREV].squeeze(-1), batch[K_AGE].squeeze(-1), batch[K_POS].squeeze(-1))
        return ce, ex, bce_fn(logit, s.float()), scored, logit, s

    def validate(routed=True):
        sums = {c: 0.0 for c in ROUTED_EX}; n_ex = 0; b_sum = 0.0; n_sc = 0; ps, ys = [], []
        for batch in val_loader:
            ce, ex, bce, scored, logit, s = losses(batch, routed)
            for c in ROUTED_EX:
                sums[c] += float(ce[c][ex].sum())
            n_ex += int(ex.sum()); b_sum += float(bce[scored].sum()); n_sc += int(scored.sum()); ps.append(torch.sigmoid(logit[scored]).cpu().numpy()); ys.append(s[scored].cpu().numpy())
        out = {c: sums[c] / max(n_ex, 1) for c in ROUTED_EX}; out["state"] = b_sum / max(n_sc, 1)
        return out, n_ex, n_sc, np.concatenate(ps), np.concatenate(ys)

    model.eval()
    with torch.no_grad():
        native, n_ex, n_sc, _, _ = validate(routed=False)      # exploring rows scored by the native heads (the state head is untrained here)
        copy_check, _, _, _, _ = validate(routed=True)         # the copies before training must give the same loss as the native heads
    assert all(abs(native[c] - copy_check[c]) < 1e-4 for c in ROUTED_EX), (native, copy_check)
    best = {k: float("inf") for k in groups}; best_state = {}; best_epoch = {}; bad = {k: 0 for k in groups}; history = []
    out_dir.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train(); tl = []
        for batch in trn_loader:
            ce, ex, bce, scored, _, _ = losses(batch)
            if not scored.any():
                continue
            loss = bce[scored].mean() + (sum(ce[c][ex].mean() for c in ROUTED_EX) if ex.any() else 0.0)
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(float(loss))
        model.eval()
        with torch.no_grad():
            v, _, _, p, y = validate()
        row = dict(epoch=epoch, trn_loss=float(np.mean(tl)), seconds=round(time.time() - t0, 1), **{f"val_{k}": v[k] for k in groups}); history.append(row)
        log(f"explore seed={seed} epoch={epoch} trn={row['trn_loss']:.4f} " + " ".join(f"{k.split('_')[0]}={v[k]:.4f}" for k in groups))
        sd = model.state_dict()
        for k in groups:
            if v[k] < best[k] - 1e-5:
                best[k], bad[k], best_epoch[k] = v[k], 0, epoch
                for n in groups[k]:
                    best_state[n] = sd[n].detach().cpu().clone()
                if k == "state":
                    best_p, best_y = p, y
            else:
                bad[k] += 1
        if all(bad[k] >= patience for k in groups):
            break
    from sklearn.metrics import roc_auc_score
    rate = float(best_y.mean()); base_bce = float(-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate)))
    torch.save(best_state, out_dir / "explore.pt"); pd.DataFrame(history).to_csv(out_dir / "learning.csv", index=False)
    meta = dict(seed=seed, epochs=len(history), best_epoch=best_epoch, best_val=best, native_heads_val_on_explore_rows=native, val_explore_rows=n_ex, val_scored_rows=n_sc,
                state_head=dict(val_bce=best["state"], val_bce_of_constant_rate=base_bce, val_auc=float(roc_auc_score(best_y, best_p)), val_mean_probability=float(best_p.mean()), val_rate=rate),
                labels=dict(trn=trn_tot, val=val_tot), rule=dict(half=HALF, threshold=THRESH, min_position=MIN_POS), routed_columns=list(ROUTED_EX), routed_sub_columns=model.ex_sub_columns,
                trainable_parameters=int(sum(prm.numel() for prm in params)), total_parameters=int(sum(prm.numel() for prm in model.parameters())), column_order=order,
                window=window, batch_size=batch_size, lr=lr, patience=patience, max_epochs=max_epochs, seconds=round(time.time() - t0, 1))
    (out_dir / "TRAIN.json").write_text(json.dumps(meta, indent=1))
    return meta


@contextmanager
def explore_module(stats, heads, seed, bias=0.0, label=LABEL):
    """Generation: enter AFTER generation_module and BEFORE merchant_module (its predictor hook must run before the merchant module's).
    The model needs attach_explore(model, stats, hooks=False) and the trained weights (through generation_module's attach / head_state).
    heads=False: the state only sets the merchant module's first-visit probability (arm G); heads=True: exploring rows are also routed
    to the explore heads (arm E). The state is sampled with its own random generator so that the engine's random stream is not shifted."""
    import mostlyai.engine._tabular.generation as generation
    lkey = argn_column(stats, label) + "__cat"; c1 = int(stats["columns"][label]["codes"]["1"])
    parent = generation.SequentialModel; counter = dict(rows=0, scored_rows=0, explore_rows=0, probability_sum=0.0)

    class ExploreModel(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ex_s = None; self.ex_route = None; self.ex_label = None; self.ex_active = False; self.ex_heads = bool(heads)
            self.ex_edges = torch.tensor(EDGES, dtype=torch.long, device=self.device)
            self.ex_rng = torch.Generator(device=self.device); self.ex_rng.manual_seed(int(seed))
            self.embedders.get(lkey).register_forward_pre_hook(self._ex_label)
            self.regressors.register_forward_hook(self._ex_regress); self.predictors.register_forward_hook(self._ex_predict)

        def _ex_label(self, module, args):
            if args[0].dim() == 2:                 # generation: sampled codes (B,1)
                self.ex_label = args[0].reshape(-1).eq(c1)

        def _ex_regress(self, module, args, output):
            if not self.ex_active:
                return output
            regressor_in, sub_col = args
            if sub_col == self.ex_gap_key:         # the row's first output column: decide the state here
                n, prev, age = self.ex_mem[:, 0], self.ex_mem[:, 1], self.ex_mem[:, 2]
                h = torch.cat(regressor_in, dim=-1)[:, -1, :]
                p = torch.sigmoid(state_logit(self, h, prev, age, torch.bucketize(n, self.ex_edges, right=True)) + bias)
                allowed = ~self.ex_label & n.ge(MIN_POS)
                s = (torch.rand(p.shape, generator=self.ex_rng, device=p.device) < p) & allowed
                self.ex_s = s.long(); self.ex_route = s.view(-1, 1, 1)
                counter["rows"] += len(s); counter["scored_rows"] += int(allowed.sum()); counter["explore_rows"] += int(s.sum()); counter["probability_sum"] += float(p[allowed].sum())
            if not self.ex_heads or self.ex_route is None or sub_col not in self.explore_regressors:
                return output
            return torch.where(self.ex_route, explore_regress(self, module, regressor_in, sub_col), output)

        def _ex_predict(self, module, args, output):
            x, sub_col = args
            if not self.ex_active or not self.ex_heads or self.ex_route is None or sub_col not in self.explore_predictors:
                return output
            return torch.where(self.ex_route, self.explore_predictors[sub_col](x), output)

        def forward(self, x, mode, **kwargs):
            if mode != "gen":
                return super().forward(x, mode, **kwargs)
            state = kwargs.get("history_state")
            if state is None:
                mem = torch.zeros((kwargs["batch_size"], 3), dtype=torch.long, device=self.device)   # rows so far, previous state, length of its run
            else:
                mem = state[-1][0]; kwargs["history_state"] = tuple(state[:-1])
            self.ex_mem = mem; self.ex_s = None; self.ex_route = None; self.ex_label = None; self.ex_active = True
            outputs, history, recurrent = super().forward(x, mode, **kwargs)
            self.ex_active = False; s = self.ex_s; n, prev, run = mem[:, 0], mem[:, 1], mem[:, 2]
            new = torch.stack([n + 1, s, torch.where(prev.eq(s) & n.gt(0), run + 1, torch.ones_like(run))], dim=-1)
            return outputs, history, (*recurrent, new.unsqueeze(0))

    generation.SequentialModel = ExploreModel
    try:
        yield dict(heads=bool(heads), bias=bias, counter=counter, rule=dict(half=HALF, threshold=THRESH, min_position=MIN_POS))
    finally:
        generation.SequentialModel = parent
