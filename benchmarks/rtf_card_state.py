"""card_place_v1 section 16: the fraud-card part on a frozen REaLTabFormer relational fit (arm RLf).

The same part as benchmarks/argn_place_state.py with parts ("fraud", "card"), realised as a LogitsProcessor at the card and place
token positions of every generated row (the row's label and channel are earlier columns of the same row):
  card    normal rows: a new card with the table probability nu (cards used so far x position bin; the backbone's card distribution
                       restricted to cards not used yet), else a used card with probability proportional to usage ** alpha
          fraud rows : the customer's fraud card; at the first fraud row it is drawn among the used cards by usage ** alpha and kept
  place   online rows: ONLINE; card-present normal rows: the backbone's distribution without ONLINE (native top-k kept);
          card-present fraud rows: the previous fraud place with probability r, else the fitted distribution of fraud places
The values (nu, alpha, r, the fraud places, the position edges) are those fitted on train customers for the TabularARGN side
(place_state.json), only re-indexed by value. Per-customer memory (normal rows per card, the fraud card, the last fraud place, the
number of rows so far) is carried across the customer's windows and extended with the rows already generated in the current window,
read from `input_ids`. As in benchmarks/rtf_merchant_memory.py the sampler is called with top_k=0 and this processor applies the
identical top-k filter at every other position. Backbone weights and every other column are untouched.
"""
import math

import numpy as np
import torch
from transformers import LogitsProcessor

from realtabformer.data_utils import SPECIAL_COL_SEP
from benchmarks.rtf_ibm_module import original_column
from benchmarks.rtf_merchant_memory import TOP_K, top_k_filter

CARD, PLACE, CHANNEL, ONLINE, ONLINE_PLACE = "card", "place", "use_chip", "Online Transaction", "ONLINE"


class CardGeometry:
    """Card, place and channel sub-columns of a fitted relational model: token ids, values and compact indexing."""

    def __init__(self, geom):
        orig = [original_column(c) for c in geom.cols]

        def column(name):
            js = [j for j, o in enumerate(orig) if o == name]; assert len(js) == 1, (orig, name); j = js[0]; prefix = geom.cols[j] + SPECIAL_COL_SEP
            ids = list(geom.col_ids[j]); toks = [geom.i2t[t] for t in ids]; assert all(t.startswith(prefix) for t in toks)
            compact = torch.full((geom.V,), -1, dtype=torch.long); compact[torch.tensor(ids)] = torch.arange(len(ids))
            return j, torch.tensor(ids, dtype=torch.long), [t[len(prefix):] for t in toks], compact
        self.j_card, self.card_ids, self.card_values, self.card_compact = column(CARD)
        self.j_place, self.place_ids, self.place_values, self.place_compact = column(PLACE)
        self.j_chan, chan_ids, chan_values, _ = column(CHANNEL)
        assert geom.j_label < self.j_chan < self.j_card < self.j_place, "the row order must be label .. channel .. card, place"
        self.online_id = int(chan_ids[chan_values.index(ONLINE)]); self.online_place = self.place_values.index(ONLINE_PLACE)
        self.C, self.P = len(self.card_values), len(self.place_values)

    def fraud_places(self, by_value):
        """The fitted distribution of fraud places, indexed by this model's place tokens. Returns (tensor, mass on places without a token)."""
        p = torch.zeros(self.P, dtype=torch.float64); lost = 0.0
        for v, w in by_value.items():
            if v in self.place_values and v != ONLINE_PLACE:
                p[self.place_values.index(v)] = float(w)
            else:
                lost += float(w)
        return p / p.sum(), lost


def empty_state(n, C):
    """Per-customer memory: normal rows per card (n, C), fraud card (n,), last fraud place (n,), rows so far (n,)."""
    return torch.zeros((n, C), dtype=torch.float64), torch.full((n,), -1, dtype=torch.long), torch.full((n,), -1, dtype=torch.long), torch.zeros(n, dtype=torch.long)


class FraudCardProcessor(LogitsProcessor):
    def __init__(self, geom, cg, params, fraud_places, counts0, fraud_card0, fraud_place0, rows0, parts=("fraud", "card"), top_k=TOP_K):
        assert set(parts) <= {"fraud", "card"}
        self.g, self.c, self.top_k = geom, cg, top_k; dev = counts0.device; self.do_fraud, self.do_card = "fraud" in parts, "card" in parts
        self.counts0, self.fc0, self.fp0, self.n0 = counts0, fraud_card0, fraud_place0, rows0
        self.nu = torch.tensor(params["nu"], dtype=torch.float64, device=dev); self.edges = torch.tensor(params["pos_edges"], dtype=torch.float64, device=dev)
        self.alpha = float(params["card_alpha"]); self.alpha_f = float(params.get("fraud_card_alpha", params["card_alpha"])); self.r = float(params["r_same"]); self.fp = fraud_places.to(dev)
        self.card_ids, self.place_ids = cg.card_ids.to(dev), cg.place_ids.to(dev); self.card_compact, self.place_compact = cg.card_compact.to(dev), cg.place_compact.to(dev)
        self.counter = dict(card_rows_normal=0, card_rows_fraud=0, card_rows_fraud_first=0, place_rows_online=0, place_rows_fraud=0, place_rows_fraud_previous=0, card_steps=0, place_steps=0)

    def __call__(self, input_ids, scores):
        idx = input_ids.shape[1] - 2
        if idx >= 0:
            k, c = divmod(idx, self.g.S + 2)
            if c - 1 == self.c.j_card:
                return self._card(input_ids, scores, k)
            if c - 1 == self.c.j_place:
                return self._place(input_ids, scores, k)
        return top_k_filter(scores, self.top_k) if self.top_k else scores

    def _tok(self, input_ids, j, rows):
        return input_ids[:, 3 + j + rows * (self.g.S + 2)]

    def _past(self, input_ids, k):
        """Memory before row k of this window: the carried state + this window's rows 0..k-1."""
        g, c = self.g, self.c; dev = input_ids.device; counts = self.counts0.clone(); fc = self.fc0.clone(); fp = self.fp0.clone()
        if k > 0:
            rows = torch.arange(k, device=dev); fraud = self._tok(input_ids, g.j_label, rows).eq(g.fraud_id); card = self.card_compact[self._tok(input_ids, c.j_card, rows)]
            place = self.place_compact[self._tok(input_ids, c.j_place, rows)]; online = self._tok(input_ids, c.j_chan, rows).eq(c.online_id)
            counts.scatter_add_(1, card.clamp(min=0), (~fraud & card.ge(0)).double())
            first = fraud.float().argmax(1); here = torch.gather(card, 1, first.unsqueeze(1)).squeeze(1); fc = torch.where(fc.ge(0) | ~fraud.any(1), fc, here)
            fpres = fraud & ~online & place.ne(c.online_place) & place.ge(0)
            last = (fpres.long() * (rows + 1)).argmax(1); there = torch.gather(place, 1, last.unsqueeze(1)).squeeze(1); fp = torch.where(fpres.any(1), there, fp)
        return counts, fc, fp

    def _card(self, input_ids, scores, k):
        g = self.g; B = input_ids.shape[0]; dev = scores.device; ar = torch.arange(B, device=dev); native = top_k_filter(scores, self.top_k) if self.top_k else scores
        counts, fc, _ = self._past(input_ids, k); fraud = self._tok(input_ids, g.j_label, torch.tensor([k], device=dev)).squeeze(1).eq(g.fraud_id)
        back = torch.softmax(scores[:, self.card_ids].double(), -1); new = back.clone(); replaced = torch.zeros(B, dtype=torch.bool, device=dev)
        used = counts.gt(0); any_used = used.any(1); ca = torch.where(used, counts.clamp(min=1.0) ** self.alpha, torch.zeros_like(counts)); p_used = ca / ca.sum(1, keepdim=True).clamp(min=1e-300)
        if self.do_card:
            pn = back.masked_fill(used, 0.0); can_new = pn.sum(1).gt(1e-12); pn = pn / pn.sum(1, keepdim=True).clamp(min=1e-300)
            b = torch.bucketize((self.n0 + k).double(), self.edges, right=True); nu = self.nu[used.sum(1).clamp(max=8), b]
            nu = torch.where(any_used, nu, torch.ones_like(nu)); nu = torch.where(can_new, nu, torch.zeros_like(nu))
            pr = nu.unsqueeze(1) * pn + (1 - nu).unsqueeze(1) * p_used; ok = ~fraud & (can_new | any_used); new[ok] = pr[ok]; replaced |= ok; self.counter["card_rows_normal"] += int(ok.sum())
        if self.do_fraud and fraud.any():
            has = fraud & fc.ge(0); oh = torch.zeros_like(new); oh[ar, fc.clamp(min=0)] = 1.0; new[has] = oh[has]
            cf = torch.where(used, counts.clamp(min=1.0) ** self.alpha_f, torch.zeros_like(counts)); p_first = cf / cf.sum(1, keepdim=True).clamp(min=1e-300)      # 2026-12-12 (section 18): the first fraud card has its own exponent (default = alpha)
            first = fraud & fc.lt(0) & any_used; new[first] = p_first[first]; replaced |= has | first
            self.counter["card_rows_fraud"] += int(fraud.sum()); self.counter["card_rows_fraud_first"] += int((fraud & fc.lt(0)).sum())
        self.counter["card_steps"] += 1; out = torch.full_like(scores, -math.inf); out[:, self.card_ids] = new.clamp(min=1e-12).log().to(scores.dtype)
        return torch.where(replaced.unsqueeze(1), out, native)

    def _place(self, input_ids, scores, k):
        g, c = self.g, self.c; B = input_ids.shape[0]; dev = scores.device; ar = torch.arange(B, device=dev); row = torch.tensor([k], device=dev)
        sc = scores[:, self.place_ids]; native = top_k_filter(sc, self.top_k) if self.top_k else sc      # the native top-k among the place tokens (generation is constrained to the column's tokens)
        fraud = self._tok(input_ids, g.j_label, row).squeeze(1).eq(g.fraud_id); online = self._tok(input_ids, c.j_chan, row).squeeze(1).eq(c.online_id); pres = ~online
        back = torch.softmax(native.double(), -1); back[:, c.online_place] = 0.0
        empty = back.sum(1).le(1e-12)                      # the native top-k kept only ONLINE: fall back to the unfiltered distribution without ONLINE
        if empty.any():
            full = torch.softmax(scores[:, self.place_ids].double(), -1); full[:, c.online_place] = 0.0; back[empty] = full[empty]
        new = back / back.sum(1, keepdim=True).clamp(min=1e-300)
        oh = torch.zeros_like(new); oh[:, c.online_place] = 1.0; new[online] = oh[online]; self.counter["place_rows_online"] += int(online.sum())
        rows = pres & fraud
        if self.do_fraud and rows.any():
            _, _, fp = self._past(input_ids, k); prev = torch.zeros_like(new); prev[ar, fp.clamp(min=0)] = 1.0
            r = torch.where(fp.ge(0), torch.full((B,), self.r, dtype=torch.float64, device=dev), torch.zeros(B, dtype=torch.float64, device=dev))
            pr = r.unsqueeze(1) * prev + (1 - r).unsqueeze(1) * self.fp.unsqueeze(0); new[rows] = pr[rows]
            self.counter["place_rows_fraud"] += int(rows.sum()); self.counter["place_rows_fraud_previous"] += int((rows & fp.ge(0)).sum())
        self.counter["place_steps"] += 1; out = torch.full_like(scores, -math.inf); out[:, self.place_ids] = new.clamp(min=1e-12).log().to(scores.dtype)
        return out


def update_state(samples, kept_rows, geom, cg, counts, fraud_card, fraud_place, rows):
    """After a window batch: samples (B, T) generated token ids (numpy), kept_rows (B,) rows kept per window. The carried state
    (CPU tensors, one row per window of the batch) is updated in place with the kept rows, exactly as the processor reads them."""
    cc, pc = cg.card_compact.numpy(), cg.place_compact.numpy(); step = geom.S + 2; T = samples.shape[1]
    for b in range(samples.shape[0]):
        for k in range(int(kept_rows[b])):
            base = 3 + k * step
            if base + cg.j_place >= T:
                break
            lab = samples[b, base + geom.j_label]
            if lab not in (geom.fraud_id, geom.normal_id):
                break
            card = int(cc[samples[b, base + cg.j_card]]); place = int(pc[samples[b, base + cg.j_place]]); online = samples[b, base + cg.j_chan] == cg.online_id
            if lab == geom.normal_id:
                if card >= 0:
                    counts[b, card] += 1.0
            else:
                if int(fraud_card[b]) < 0:
                    fraud_card[b] = card
                if not online and place >= 0 and place != cg.online_place:
                    fraud_place[b] = place
        rows[b] += int(kept_rows[b])
