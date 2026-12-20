"""card_place_v1, PROTOCOL section 24 (2026-12-20): the adopted card / fraud-place memory as a TRAINED output layer.

The adopted model (arm Lf, benchmarks/argn_place_state.py) reads a per-customer memory at the card and place output of the frozen
TabularARGN backbone and REPLACES the output there by a rule with four values fitted on train. Here the same memory is read by a
layer whose weights are trained by backpropagation on the model's own loss (cross-entropy of the card / place column), backbone frozen:

    card   score(c) = backbone logit(c) + f_k( logit(c), log1p(n_c), used_c, is_first_fraud_card_c, is_last_fraud_card_c, has_fraud_card, cards used, position, W_k x )
           n_c = earlier normal rows of the customer on card c, x = the input of the backbone's card predictor (32 values),
           k = normal row / fraud row (two copies of the scorer, as the fraud-only output heads); f is a small MLP shared by the cards
    place  card-present fraud rows only:  score(p) = backbone logit(p) + b_p + w * [p = place of the customer's previous card-present fraud]
           (b: one trained value per place, w: one trained value)
    masks  (not trained, as in the adopted model) an online row's place is ONLINE, a card-present row's place is never ONLINE;
           the card is never the rare token

The memory is the adopted one (card counts of normal rows, the card of the first fraud row, the place of the last card-present
fraud row) plus the card of the customer's previous fraud row (train: where a customer's fraud moves to another card it stays there). Training reads TRAIN customers only (the fit's own internal split: 900 to train, 100 for early stopping).
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from benchmarks.argn_place_state import LABEL, MERCHANT, CHANNEL, CARD, PLACE, RARE, ONLINE, ONLINE_PLACE

K_RID = "tgt:cl/rid__x"      # "tgt:" so that the engine's collator slices and pads it with the row; value = global row id + 1 (0 = padding)
HIDDEN, PROJ, L2_PLACE = 32, 16, 1.0


class MemoryLayer(nn.Module):
    def __init__(self, n_cards, n_places, d_card, hidden=HIDDEN, proj=PROJ):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d_card, proj) for _ in range(2)])      # 0: normal rows, 1: fraud rows
        self.score = nn.ModuleList([nn.Sequential(nn.Linear(5 + 3 + proj, hidden), nn.ReLU(), nn.Linear(hidden, 1)) for _ in range(2)])
        self.place_bias = nn.Parameter(torch.zeros(n_places)); self.place_same = nn.Parameter(torch.zeros(()))
        for s in self.score:      # the layer starts as the backbone itself
            nn.init.zeros_(s[2].weight); nn.init.zeros_(s[2].bias)

    def card_delta(self, k, logits, x, cc, fcard, lcard, pos):
        """k: 0 normal rows, 1 fraud rows. logits (N,C) backbone logits, x (N,d), cc (N,C) earlier normal rows per card, fcard (N,) code or -1, pos (N,) rows so far."""
        N, C = logits.shape; used = cc.gt(0).float(); isf = torch.zeros_like(logits); has = fcard.ge(0)
        ar = torch.arange(N, device=logits.device); isf[ar[has], fcard[has]] = 1.0; isl = torch.zeros_like(logits); isl[ar[has], lcard[has]] = 1.0
        phi = torch.stack([torch.log_softmax(logits, -1).clamp(min=-20.0) / 4.0, torch.log1p(cc) / 4.0, used, isf, isl], -1)                # (N,C,5)
        psi = torch.stack([has.float(), used.sum(1) / 8.0, torch.log1p(pos.float()) / 8.0], -1)                                            # (N,3)
        h = self.proj[k](x)
        return self.score[k](torch.cat([phi, psi.unsqueeze(1).expand(N, C, 3), h.unsqueeze(1).expand(N, C, h.shape[-1])], -1)).squeeze(-1)

    def place_delta(self, g):
        """Card-present fraud rows. g (N,): place code of the customer's previous card-present fraud row, or -1."""
        d = self.place_bias.unsqueeze(0).repeat(len(g), 1); has = g.ge(0); same = torch.zeros_like(d)
        same[torch.arange(len(g), device=g.device)[has], g[has]] = 1.0
        return d + self.place_same * same


def _codes(stats, col):
    return {str(a): int(b) for a, b in stats["columns"][col]["codes"].items()}


def memory_rows(raw, stats):
    """One pass over the raw rows (one customer after another, rows in order) with exactly the memory the generator keeps.
    Returns per row: cc (rows, C) earlier normal rows per card code, fcard, fplace (code or -1), pos, and the row's own codes."""
    cm, pm, um = _codes(stats, CARD), _codes(stats, PLACE), _codes(stats, CHANNEL); C = len(cm); on_u, on_p = um[ONLINE], pm[ONLINE_PLACE]
    card = raw[CARD].astype(str).map(lambda s: cm.get(s, cm[RARE])).to_numpy(); place = raw[PLACE].astype(str).map(lambda s: pm.get(s, pm[RARE])).to_numpy()
    u = raw[CHANNEL].astype(str).map(lambda s: um.get(s, um[RARE])).to_numpy(); y = pd.to_numeric(raw[LABEL], errors="coerce").fillna(0).astype(int).eq(1).to_numpy()
    n = len(raw); cc = np.zeros((n, C), dtype=np.float32); fcard = np.full(n, -1, dtype=np.int64); lcard = np.full(n, -1, dtype=np.int64); fplace = np.full(n, -1, dtype=np.int64); pos = np.zeros(n, dtype=np.int64)
    ids = raw["customer_id"].to_numpy(); start = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]; end = np.r_[start[1:], n]
    assert len(start) == raw["customer_id"].nunique(), "the rows of a customer are not contiguous"
    for a, b in zip(start, end):
        cnt = np.zeros(C, dtype=np.float32); fc = -1; lc = -1; fp = -1
        for t in range(a, b):
            cc[t] = cnt; fcard[t] = fc; lcard[t] = lc; fplace[t] = fp; pos[t] = t - a
            if y[t]:
                if fc < 0:
                    fc = card[t]
                lc = card[t]
                if u[t] != on_u and place[t] != on_p:
                    fp = place[t]
            else:
                cnt[card[t]] += 1
    present = (u != on_u) & (place != on_p)
    return dict(cc=cc, fcard=fcard, lcard=lcard, fplace=fplace, pos=pos, card=card, place=place, online=(u == on_u), present=present, y=y, start=start, end=end)


def side_records(ws, stats, part):
    """The fit's encoded sequences of one partition with the global row id of every row (alignment as in explore_state.side_records)."""
    from benchmarks.argn_output_heads import argn_column
    enc_path = [p for p in (ws.encoded_data_trn if part == "trn" else ws.encoded_data_val).fetch_all()][0]
    enc = pd.read_parquet(enc_path); raw = pd.read_parquet(Path(enc_path).parents[1] / "tgt-data" / Path(enc_path).name)
    mem = memory_rows(raw, stats); mkey = argn_column(stats, MERCHANT) + "__cat"; ckey = argn_column(stats, CARD) + "__cat"; lkey = argn_column(stats, LABEL) + "__cat"
    codes = _codes(stats, MERCHANT); rare = codes[RARE]; mcode = raw[MERCHANT].astype(str).map(lambda s: codes.get(s, rare)).to_numpy(); fraud_code = int(stats["columns"][LABEL]["codes"]["1"])
    seqs = [(a, mcode[a:b]) for a, b in zip(mem["start"], mem["end"])]; index = {}
    for k, (a, code) in enumerate(seqs):
        index.setdefault(tuple(code[:20]), []).append(k)
    assert len(seqs) == len(enc), (len(seqs), len(enc)); records = enc.to_dict("records"); used = set(); totals = dict(rows=0, cut_sequences=0, shifted_sequences=0)
    for r in records:
        e = np.asarray(r[mkey]).reshape(-1); n = len(e); found = None
        for k in index.get(tuple(e[:20]), []) + [k for k in range(len(seqs)) if len(seqs[k][1]) > n]:
            code = seqs[k][1]
            if k in used or len(code) < n:
                continue
            if np.array_equal(code[:n], e):
                found = (k, 0); break
            hit = [o for o in np.flatnonzero(code[: len(code) - n + 1] == e[0]) if np.array_equal(code[o:o + n], e)]
            if hit:
                found = (k, int(hit[0])); break
        assert found is not None, "an encoded sequence has no raw counterpart"
        k, o = found; used.add(k); a = seqs[k][0]; rid = a + o + np.arange(n)
        assert np.array_equal(mem["card"][rid], np.asarray(r[ckey]).reshape(-1)), "card codes of encoded rows and raw rows differ"
        assert np.array_equal(mem["y"][rid], np.asarray(r[lkey]).reshape(-1) == fraud_code), "labels of encoded rows and raw rows differ"
        r[K_RID] = rid + 1; totals["rows"] += n; totals["cut_sequences"] += int(n < len(seqs[k][1])); totals["shifted_sequences"] += int(o > 0)
    return records, mem, totals


def cache_fit(ws, device="cuda", batch_size=4):
    """The frozen backbone's card / place outputs for every train row of the fit (evaluation mode, real previous values), with the memory of that row."""
    from torch.utils.data import DataLoader
    from mostlyai.engine._common import get_cardinalities
    from mostlyai.engine._tabular.training import BatchCollator
    from benchmarks.argn_output_heads import argn_column, build_model, label_first_order
    from benchmarks.argn_routed_heads import _valid_mask
    ts = ws.tgt_stats.read(); card = get_cardinalities(ts); order = label_first_order(ts, card); model, ts, card = build_model(ws, device, order); model.eval()
    ckey = argn_column(ts, CARD) + "__cat"; pkey = argn_column(ts, PLACE) + "__cat"; grab = {}
    model.predictors.register_forward_hook(lambda mod, args, out: grab.__setitem__(args[1], (args[0].detach(), out.detach())) if args[1] in (ckey, pkey) else None)
    res = {}
    for part in ("trn", "val"):
        records, mem, totals = side_records(ws, ts, part); loader = DataLoader(records, shuffle=False, batch_size=batch_size, collate_fn=BatchCollator(True, None, torch.device(device)))
        rid, lc, xc, lp = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                grab.clear(); model(batch, mode="trn"); v = _valid_mask(batch); r = batch[K_RID].squeeze(-1)[v].long().cpu().numpy() - 1; assert (r >= 0).all()
                x, out = grab[ckey]; rid.append(r); lc.append(out[v].float().cpu()); xc.append(x[v].float().cpu())
                fp = torch.as_tensor(mem["y"][r] & mem["present"][r]); lp.append(grab[pkey][1][v].float().cpu()[fp])      # place logits are kept for card-present fraud rows only
        rid = np.concatenate(rid); assert len(np.unique(rid)) == len(rid) == totals["rows"]; fp = mem["y"][rid] & mem["present"][rid]; t = torch.as_tensor
        res[part] = dict(logits=torch.cat(lc), x=torch.cat(xc), cc=t(mem["cc"][rid]), fcard=t(mem["fcard"][rid]), lcard=t(mem["lcard"][rid]), pos=t(mem["pos"][rid]), card=t(mem["card"][rid]), y=t(mem["y"][rid]),
                         place_logits=torch.cat(lp), fplace=t(mem["fplace"][rid][fp]), place=t(mem["place"][rid][fp]), totals=totals)
    pm = _codes(ts, PLACE); cm = _codes(ts, CARD)
    res["meta"] = dict(n_cards=len(cm), n_places=len(pm), d_card=int(res["trn"]["x"].shape[1]), online_place=pm[ONLINE_PLACE], real_cards=[i for s, i in cm.items() if s.isdigit()])
    return res


def card_scores(layer, d, rows, k, real):
    logits = d["logits"][rows]; s = logits + layer.card_delta(k, logits, d["x"][rows], d["cc"][rows], d["fcard"][rows], d["lcard"][rows], d["pos"][rows])
    return s.masked_fill(~real.unsqueeze(0), -1e9)


def place_scores(layer, logits, g, on_p):
    s = logits + layer.place_delta(g); s[:, on_p] = -1e9      # a card-present row is never ONLINE
    return s


def train_layer(cache, seed, device="cuda", lr=1e-3, batch=8192, max_epochs=40, patience=3, fraud_lr=1e-2, fraud_steps=3000, fraud_every=20, fraud_patience=10, place_steps=500, place_lr=0.05, log=print):
    """Backpropagation of the column's cross-entropy into the layer only (the backbone's outputs are fixed).
    normal-row card scorer: minibatches over all normal rows, early stopping on the internal-validation customers;
    fraud-row card scorer: full batch, early stopping on the validation customers' fraud rows;
    fraud place: full batch with an L2 penalty (too few validation rows for early stopping), fixed number of steps."""
    torch.manual_seed(seed); np.random.seed(seed); m = cache["meta"]; layer = MemoryLayer(m["n_cards"], m["n_places"], m["d_card"]).to(device)
    real = torch.zeros(m["n_cards"], dtype=torch.bool, device=device); real[m["real_cards"]] = True; ce = nn.CrossEntropyLoss(reduction="mean"); t0 = time.time()
    D = {p: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cache[p].items()} for p in ("trn", "val")}; idx = {p: {k: torch.nonzero(D[p]["y"] == bool(k)).squeeze(1) for k in (0, 1)} for p in ("trn", "val")}

    def val_ce(k, layer_on=True):
        tot = 0.0; rows = idx["val"][k]
        with torch.no_grad():
            for i in range(0, len(rows), 65536):
                r = rows[i:i + 65536]; s = card_scores(layer, D["val"], r, k, real) if layer_on else D["val"]["logits"][r].masked_fill(~real.unsqueeze(0), -1e9)
                tot += float(nn.functional.cross_entropy(s, D["val"]["card"][r], reduction="sum"))
        return tot / max(len(rows), 1)

    rep = dict(seed=seed, rows={p: {("fraud" if k else "normal"): int(len(idx[p][k])) for k in (0, 1)} for p in ("trn", "val")}, backbone_val_ce=dict(normal=val_ce(0, False), fraud=val_ce(1, False)), history=[])
    # normal rows
    params = list(layer.proj[0].parameters()) + list(layer.score[0].parameters()); opt = torch.optim.Adam(params, lr=lr); best, bad, best_state = float("inf"), 0, None; rows = idx["trn"][0]
    for epoch in range(1, max_epochs + 1):
        perm = rows[torch.randperm(len(rows), device=device)]; tl = []
        for i in range(0, len(perm), batch):
            r = perm[i:i + batch]; loss = ce(card_scores(layer, D["trn"], r, 0, real), D["trn"]["card"][r]); opt.zero_grad(); loss.backward(); opt.step(); tl.append(float(loss))
        v = val_ce(0); rep["history"].append(dict(part="card_normal", epoch=epoch, trn=float(np.mean(tl)), val=v)); log(f"layer seed={seed} card normal epoch={epoch} trn={np.mean(tl):.4f} val={v:.4f}")
        if v < best - 1e-5:
            best, bad, best_state = v, 0, {n: p.detach().clone() for n, p in layer.state_dict().items()}; rep["card_normal"] = dict(best_epoch=epoch, val_ce=v)
        else:
            bad += 1
            if bad >= patience:
                break
    layer.load_state_dict(best_state)
    # fraud rows
    params = list(layer.proj[1].parameters()) + list(layer.score[1].parameters()); opt = torch.optim.Adam(params, lr=fraud_lr); best, bad, best_state = val_ce(1), 0, {n: p.detach().clone() for n, p in layer.state_dict().items()}; rows = idx["trn"][1]; rep["card_fraud"] = dict(best_step=0, val_ce=best)
    for step in range(1, fraud_steps + 1):
        loss = ce(card_scores(layer, D["trn"], rows, 1, real), D["trn"]["card"][rows]); opt.zero_grad(); loss.backward(); opt.step()
        if step % fraud_every == 0:
            v = val_ce(1); rep["history"].append(dict(part="card_fraud", step=step, trn=float(loss), val=v))
            if v < best - 1e-5:
                best, bad, best_state = v, 0, {n: p.detach().clone() for n, p in layer.state_dict().items()}; rep["card_fraud"] = dict(best_step=step, val_ce=v)
            else:
                bad += 1
                if bad >= fraud_patience:
                    break
    layer.load_state_dict(best_state); log(f"layer seed={seed} card fraud best step={rep['card_fraud']['best_step']} val={rep['card_fraud']['val_ce']:.4f}")
    # fraud place (card-present fraud rows)
    on_p = m["online_place"]; opt = torch.optim.Adam([layer.place_bias, layer.place_same], lr=place_lr); T = D["trn"]; n = len(T["place"])

    def place_ce(d, layer_on=True):
        with torch.no_grad():
            s = place_scores(layer, d["place_logits"], d["fplace"], on_p) if layer_on else d["place_logits"].clone().index_fill_(1, torch.tensor([on_p], device=device), -1e9)
            return float(nn.functional.cross_entropy(s, d["place"])) if len(d["place"]) else None
    rep["fraud_place"] = dict(trn_rows=int(n), val_rows=int(len(D["val"]["place"])), backbone_val_ce=place_ce(D["val"], False), backbone_trn_ce=place_ce(T, False), l2=L2_PLACE, steps=place_steps)
    for step in range(place_steps):
        loss = nn.functional.cross_entropy(place_scores(layer, T["place_logits"], T["fplace"], on_p), T["place"], reduction="sum") + 0.5 * L2_PLACE * (layer.place_bias.pow(2).sum() + layer.place_same.pow(2))
        opt.zero_grad(); loss.backward(); opt.step()
    rep["fraud_place"].update(trn_ce=place_ce(T), val_ce=place_ce(D["val"]), same_place_weight=float(layer.place_same), bias_abs_max=float(layer.place_bias.abs().max()))
    log(f"layer seed={seed} fraud place trn={rep['fraud_place']['trn_ce']:.4f} val={rep['fraud_place']['val_ce']} w={rep['fraud_place']['same_place_weight']:.3f}")
    rep.update(trainable_parameters=int(sum(p.numel() for p in layer.parameters())), seconds=round(time.time() - t0, 1), hidden=HIDDEN, proj=PROJ, lr=lr, fraud_lr=fraud_lr, batch=batch, patience=patience)
    return layer.cpu(), rep


def rule_val_ce(cache, params):
    """The adopted fitted rule (argn_place_state._pl_replace, parts fraud + card) on the same validation rows, as a per-row cross-entropy
    (probabilities floored at 1e-12, as the generator does). The rule's values were fitted on all train customers, these included."""
    d = cache["val"]; m = cache["meta"]; C = m["n_cards"]; real = torch.zeros(C, dtype=torch.bool); real[m["real_cards"]] = True; N = len(d["card"]); ar = torch.arange(N)
    back = torch.softmax(d["logits"].double(), -1); cc = d["cc"].double(); used = cc.gt(0); any_used = used.any(1); ca = torch.where(used, cc.clamp(min=1.0) ** params.get("card_alpha", 1.0), torch.zeros_like(cc)); p_used = ca / ca.sum(1, keepdim=True).clamp(min=1e-300)
    pn = back.masked_fill(used | ~real.unsqueeze(0), 0.0); can_new = pn.sum(1).gt(1e-12); pn = pn / pn.sum(1, keepdim=True).clamp(min=1e-300)
    nu_t = torch.tensor(params["nu"], dtype=torch.float64); b = torch.bucketize(d["pos"].double(), torch.tensor(params["pos_edges"], dtype=torch.float64), right=True); nu = nu_t[used.sum(1).clamp(max=8), b]
    nu = torch.where(any_used, nu, torch.ones_like(nu)); nu = torch.where(can_new, nu, torch.zeros_like(nu)); new = back.clone(); fraud = d["y"].bool()
    ok = ~fraud & (can_new | any_used); new[ok] = (nu.unsqueeze(1) * pn + (1 - nu).unsqueeze(1) * p_used)[ok]
    fc = d["fcard"]; has = fraud & fc.ge(0); oh = torch.zeros_like(new); oh[ar, fc.clamp(min=0)] = 1.0; new[has] = oh[has]; first = fraud & fc.lt(0) & any_used; new[first] = p_used[first]
    lp = new.clamp(min=1e-12).log()[ar, d["card"]]; out = dict(card_normal=float(-lp[~fraud].mean()), card_fraud=float(-lp[fraud].mean()), card_fraud_rows_on_another_card=int((has & d["card"].ne(fc)).sum()))
    g = d["fplace"]; n = len(g)
    if n:
        fp = torch.tensor(params["fraud_place"], dtype=torch.float64); oh = torch.zeros((n, len(fp)), dtype=torch.float64); oh[torch.arange(n), g.clamp(min=0)] = 1.0
        r = torch.where(g.ge(0), torch.full((n,), float(params["r_same"]), dtype=torch.float64), torch.zeros(n, dtype=torch.float64)); pr = r.unsqueeze(1) * oh + (1 - r).unsqueeze(1) * fp.unsqueeze(0)
        out["fraud_place"] = float(-pr.clamp(min=1e-12).log()[torch.arange(n), d["place"]].mean())
    return out


@contextmanager
def layer_module(stats, layer_state, meta):
    """Wrap the current generation.SequentialModel (the adopted stack). Enter LAST. The trained layer adds its scores at the card and
    place output; the memory rides on the LSTM state tuple, as in argn_place_state."""
    import mostlyai.engine._tabular.generation as generation
    from mostlyai.engine._common import get_argn_name

    def key(col):
        s = stats["columns"][col]; return get_argn_name(s["argn_processor"], s["argn_table"], s["argn_column"]) + "__cat"
    label_key, u_key, card_key, place_key = key(LABEL), key(CHANNEL), key(CARD), key(PLACE)
    c1 = int(stats["columns"][LABEL]["codes"]["1"]); on_u = int(stats["columns"][CHANNEL]["codes"][ONLINE]); on_p = int(stats["columns"][PLACE]["codes"][ONLINE_PLACE])
    P, C = len(stats["columns"][PLACE]["codes"]), len(stats["columns"][CARD]["codes"]); assert P == meta["n_places"] and C == meta["n_cards"] and on_p == meta["online_place"]
    parent_model = generation.SequentialModel; counter = dict(rows=0, card_rows_normal=0, card_rows_fraud=0, fraud_place_rows=0, place_rows_online=0)

    class LayerModel(parent_model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cl_layer = [MemoryLayer(C, P, meta["d_card"])]      # in a list: not a sub-module, so the engine's strict weight loader does not see it
            self.cl_layer[0].load_state_dict(layer_state); self.cl_layer[0].to(self.device).eval()
            self.cl_real = torch.zeros(C, dtype=torch.bool, device=self.device); self.cl_real[meta["real_cards"]] = True
            self.cl_label = self.cl_u = None; self.cl_hooked = False; self.cl_n = torch.zeros(3, dtype=torch.long, device=self.device); counter["tensor"] = self.cl_n      # fraud card rows, fraud place rows, online rows (read once at the end)
            self.embedders.get(label_key).register_forward_pre_hook(lambda mod, a: self._cl_capture("cl_label", a))
            self.embedders.get(u_key).register_forward_pre_hook(lambda mod, a: self._cl_capture("cl_u", a))

        def _cl_capture(self, name, args):
            out = args[0]
            if out.dim() == 2:
                setattr(self, name, out.reshape(-1).long())

        def _cl_replace(self, module, args, output):
            x, sub = args
            if sub not in (card_key, place_key) or self.cl_label is None:
                return output
            layer = self.cl_layer[0]; fraud = self.cl_label.eq(c1); logits = output[:, -1, :].float(); st = self.cl_st
            with torch.no_grad():
                if sub == card_key:
                    xx = (x[:, -1, :] if x.dim() == 3 else x).float(); d = [layer.card_delta(k, logits, xx, self.cl_ccount, st[:, 0], st[:, 3], st[:, 2]) for k in (0, 1)]      # both scorers for every row, then the row's own one (no row selection on the GPU)
                    s = (logits + torch.where(fraud.unsqueeze(1), d[1], d[0])).masked_fill(~self.cl_real.unsqueeze(0), -1e9); self.cl_n[0] += fraud.sum()
                else:
                    if self.cl_u is None:
                        return output
                    online = self.cl_u.eq(on_u); rows = fraud & ~online; s = torch.where(rows.unsqueeze(1), logits + layer.place_delta(st[:, 1]), logits)
                    only = torch.zeros_like(s, dtype=torch.bool); only[:, on_p] = True; s = s.masked_fill(only ^ online.unsqueeze(1), -1e9)      # online row: ONLINE only; card-present row: never ONLINE
                    self.cl_n[1] += rows.sum(); self.cl_n[2] += online.sum()
                new = torch.softmax(s.double(), -1)
            out = output.clone(); out[:, -1, :] = new.clamp(min=1e-12).log().to(output.dtype)
            return out

        def forward(self, x, mode, **kwargs):
            if mode != "gen":
                return super().forward(x, mode, **kwargs)
            state = kwargs.get("history_state")
            if state is None:
                B = kwargs["batch_size"]; dev = self.device; st = torch.full((B, 4), -1, dtype=torch.long, device=dev); st[:, 2] = 0      # first fraud card, fraud place, rows so far, last fraud card
                ccount = torch.zeros((B, C), dtype=torch.float32, device=dev)
            else:
                st, ccount = (s[0] for s in state[-2:]); kwargs["history_state"] = tuple(state[:-2])
            self.cl_st, self.cl_ccount = st, ccount; self.cl_label = self.cl_u = None
            if not self.cl_hooked:      # after load_model_weights -> after the other modules' hooks
                self.predictors.register_forward_hook(self._cl_replace); self.cl_hooked = True
            outputs, history, recurrent = super().forward(x, mode, **kwargs)
            lab = outputs[label_key].reshape(-1).eq(c1); u = outputs[u_key].reshape(-1).long(); cd = outputs[card_key].reshape(-1).long(); pl = outputs[place_key].reshape(-1).long()
            B = len(cd); ar = torch.arange(B, device=cd.device); pres = u.ne(on_u) & pl.ne(on_p); counter["rows"] += B
            st = st.clone(); ccount = ccount.clone(); ccount[ar, cd] += (~lab).float()
            st[:, 0] = torch.where(lab & st[:, 0].lt(0), cd, st[:, 0]); st[:, 1] = torch.where(lab & pres, pl, st[:, 1]); st[:, 2] = st[:, 2] + 1; st[:, 3] = torch.where(lab, cd, st[:, 3])
            return outputs, history, (*recurrent, st.unsqueeze(0), ccount.unsqueeze(0))

    generation.SequentialModel = LayerModel
    info = dict(keys=dict(label=label_key, channel=u_key, card=card_key, place=place_key), counter=counter)
    try:
        yield info
    finally:
        generation.SequentialModel = parent_model; n = counter.pop("tensor", None)
        if n is not None:
            counter.update(card_rows_fraud=int(n[0]), card_rows_normal=counter["rows"] - int(n[0]), fraud_place_rows=int(n[1]), place_rows_online=int(n[2]))
