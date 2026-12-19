"""Generation-time owner-location state for the frozen native mostlyai-engine (1.0.4) SequentialModel with `card` and `place` columns.
Registered in study1_state_first/card_place_v1/PROTOCOL.md (section 10).

Data property (train, IBM/TabFormer 2013): a customer's card-present rows follow where the customer is - the place persists in stretches,
first visits happen where the customer knows few merchants, a repeat goes to a merchant used at the current place - while a card-present
FRAUD row happens where the owner is not, and fraud stays on one of the customer's cards.

Per customer the module keeps: the current place z and the length of the stretch, how many card-present normal rows each place has
(home = the place with most), how many first visits happened at each place (familiarity k), the place where each merchant was last used,
how many normal rows each card has, and the card / place of the customer's fraud rows.

Per row (the label is generated first, as in the adopted stack):
  before the merchant   a proposal z' = stay at z (trained logistic on the stretch length, separately for home and away) or move
                        (from away: home with a fitted probability, else a destination table by home)
  merchant              normal rows: the adopted first-visit probability is shifted on the logit scale by a trained function of k(z') and
                        away(z'); the repeat choice multiplies merchants last used at z' by a fitted weight   (inside argn_merchant_memory)
  card                  normal rows: a new card with a table probability (cards so far x position bin), else by the customer's card usage;
                        fraud rows: the customer's fraud card (chosen by usage at the first fraud row)
  place                 online rows: ONLINE; card-present normal rows: z'; card-present fraud rows: the previous fraud place with a fitted
                        probability, else the table of fraud places - never read from the owner's z, and never written to it
The memory rides on the LSTM state tuple, like the other modules. `parts` selects what is active (ablation arms).
"""
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

LABEL, MERCHANT, CHANNEL, CARD, PLACE, RARE, ONLINE, ONLINE_PLACE = "event_is_fraud", "receiver_or_mark", "use_chip", "card", "place", "_RARE_", "Online Transaction", "ONLINE"
PARTS = ("place", "merchant", "fraud", "card", "fraud_card", "fraud_place")      # 2026-12-19 (PROTOCOL section 23): "fraud" = "fraud_card" + "fraud_place"; the two halves can be switched separately for the ablation arms
GATE_FEATURES = ["const", "log1p(k)", "log1p(k)^2", "k==0", "away", "no place yet"]
ALPHAS = np.round(np.linspace(0.0, 1.5, 16), 2)      # exponent on a card's past usage when a used card is chosen


def _logit(q):
    q = np.clip(q, 1e-9, 1 - 1e-9); return np.log(q) - np.log1p(-q)


def _logistic(X, y, off, l2=1.0, iters=300):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(off + X @ b, -30, 30))); g = X.T @ (y - p) - l2 * b; H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.clip(np.linalg.solve(H, g), -1.0, 1.0); b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def _ll(y, z):
    return float(np.mean(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z)))


def gate_features(k, away, none):
    lk = np.log1p(k); return np.c_[np.ones(len(lk)), lk, lk ** 2, (k == 0).astype(float), away.astype(float), none.astype(float)]


def walk(train, stats, prior_by_code, pos_edges, home_by_entity=None):
    """One pass over the train rows with exactly the memory the generator keeps. Returns the rows each fitted piece needs."""
    cm = {str(a): int(b) for a, b in stats["columns"][MERCHANT]["codes"].items()}; rare = cm[RARE]; cp = {str(a): int(b) for a, b in stats["columns"][PLACE]["codes"].items()}; rare_p = cp[RARE]
    d = train.sort_values(["entity_id", "event_index"], kind="stable"); gate, rep, stay, fraud, card = [], [], [], [], []; usage = {0: np.zeros(len(ALPHAS)), 1: np.zeros(len(ALPHAS))}; usage_n = {0: 0, 1: 0}
    for e, x in d.groupby("entity_id", sort=False):
        raw = x[MERCHANT].astype(str).to_numpy(); loc, uniq = pd.factorize(raw); code = np.array([cm.get(s, rare) for s in uniq]); nonrare = code != rare; prior = np.asarray(prior_by_code)[code]
        pl = np.array([cp.get(s, rare_p) for s in x[PLACE].astype(str)]); pres = (x[PLACE].astype(str) != ONLINE_PLACE).to_numpy(); y = pd.to_numeric(x[LABEL], errors="coerce").fillna(0).astype(int).to_numpy(); cd = x[CARD].astype(str).to_numpy()
        cnt = np.zeros(len(uniq)); lastplace = np.full(len(uniq), -1); z = -1; run = 0; pcount = {}; kfirst = {}; cards = {}; fplace = -1; fixed_home = int((home_by_entity or {}).get(e, -1))
        for t in range(len(x)):
            m = loc[t]; home = fixed_home if fixed_home >= 0 else (max(pcount, key=pcount.get) if pcount else -1); b = int(np.searchsorted(pos_edges, t, side="right")); known = cnt[m] > 0
            if y[t] == 0:
                zt = pl[t] if pres[t] else z
                gate.append((e, b, int(not known), kfirst.get(zt, 0), int(zt >= 0 and home >= 0 and zt != home), int(zt < 0)))
                if known and nonrare[m]:
                    v = (cnt + prior) * (cnt > 0) * nonrare; inz = (lastplace == zt) & (zt >= 0); rep.append((e, v[m], float(inz[m]), v[inz].sum(), v[~inz].sum()))
                if pres[t] and z >= 0:
                    stay.append((e, int(z != home), run, int(pl[t] == z), int(pl[t] == home), home, pl[t]))
                card.append((e, min(len(cards), 8), b, int(cd[t] not in cards)))
                if cd[t] in cards and len(cards) > 1:      # a used card among several: how strongly does usage follow past usage?
                    cv = np.fromiter(cards.values(), float); la = ALPHAS[:, None] * np.log(cv)[None, :]; usage[int(e) % 2] += ALPHAS * np.log(cards[cd[t]]) - np.log(np.exp(la).sum(1)); usage_n[int(e) % 2] += 1
                if pres[t]:
                    if not known:
                        kfirst[pl[t]] = kfirst.get(pl[t], 0) + 1
                    run = run + 1 if pl[t] == z else 1; z = pl[t]; pcount[pl[t]] = pcount.get(pl[t], 0) + 1
                    if nonrare[m]:
                        lastplace[m] = pl[t]
                cards[cd[t]] = cards.get(cd[t], 0) + 1
            elif pres[t]:
                fraud.append((e, pl[t], int(fplace >= 0), int(pl[t] == fplace), int(home >= 0 and pl[t] != home), int(pl[t] == z))); fplace = pl[t]
            cnt[m] += 1
    return (pd.DataFrame(gate, columns=["entity_id", "bin", "new", "k", "away", "none"]), pd.DataFrame(rep, columns=["entity_id", "v", "inz", "s_in", "s_out"]),
            pd.DataFrame(stay, columns=["entity_id", "away", "run", "stay", "to_home", "home", "dest"]), pd.DataFrame(fraud, columns=["entity_id", "place", "has_prev", "same_prev", "away", "at_owner"]),
            pd.DataFrame(card, columns=["entity_id", "ncards", "bin", "new"]), (usage, usage_n))


def fit_place_state(train, stats, gate_normal, pos_edges, prior_by_code, home_by_entity=None, l2=1.0, smooth=0.5, dest_kappa=5.0):
    """Every fitted piece, from train customers only. `gate_normal`: the adopted first-visit table of normal rows by position bin (the offset of the gate)."""
    P = len(stats["columns"][PLACE]["codes"]); C = len(stats["columns"][CARD]["codes"]); gate, rep, stay, fraud, card, (usage, usage_n) = walk(train, stats, prior_by_code, np.asarray(pos_edges), home_by_entity); gt = np.asarray(gate_normal, float)
    even = lambda f: f[f.entity_id % 2 == 0]; odd = lambda f: f[f.entity_id % 2 == 1]

    def fit_gate(f):
        return _logistic(gate_features(f.k.to_numpy(float), f.away.to_numpy(), f.none.to_numpy()), f.new.to_numpy(float), _logit(gt[f.bin.to_numpy()]), l2)

    def ll_gate(f, b=None):
        off = _logit(gt[f.bin.to_numpy()]); return _ll(f.new.to_numpy(float), off + (gate_features(f.k.to_numpy(float), f.away.to_numpy(), f.none.to_numpy()) @ b if b is not None else 0.0))

    def ll_rep(f, w):
        return float(np.mean(np.log(f.v * np.exp(w * f.inz) / (f.s_out + np.exp(w) * f.s_in))))
    grid = np.linspace(-1, 6, 141); best_w = lambda f: float(grid[int(np.argmax([ll_rep(f, g) for g in grid]))])

    def fit_stay(f, quad=True):
        out = {}
        for name, a in (("home", 0), ("away", 1)):
            s = f[f.away.eq(a)]; lr = np.log1p(s.run.to_numpy(float)); out[name] = _logistic(np.c_[np.ones(len(s)), lr, lr ** 2] if quad else np.c_[np.ones(len(s)), lr], s.stay.to_numpy(float), np.zeros(len(s)), l2).tolist()
            out[name] = out[name] + [0.0] * (3 - len(out[name]))
        return out

    def ll_stay(f, co=None):
        z = np.zeros(len(f))
        for name, a in (("home", 0), ("away", 1)):
            m = f.away.eq(a).to_numpy()
            lr = np.log1p(f.run.to_numpy(float)[m]); z[m] = (co[name][0] + co[name][1] * lr + co[name][2] * lr ** 2) if co is not None else _logit(f.stay[m].mean())
        return _ll(f.stay.to_numpy(float), z)
    ge = fit_gate(even(gate)); we = best_w(even(rep)); se = fit_stay(even(stay), quad=True); se1 = fit_stay(even(stay), quad=False); ae = int(np.argmax(usage[0])); aa = int(np.argmax(usage[0] + usage[1]))
    held = dict(first_visit=dict(adopted_table=ll_gate(odd(gate)), with_place=ll_gate(odd(gate), ge)), repeat_choice=dict(count=ll_rep(odd(rep), 0.0), with_place=ll_rep(odd(rep), we)),
                stay=dict(constant_by_state=ll_stay(odd(stay)), with_stretch_length=ll_stay(odd(stay), se1), with_stretch_length_quadratic_not_used=ll_stay(odd(stay), se)),
                used_card=dict(by_usage_count=float(usage[1][list(ALPHAS).index(1.0)] / usage_n[1]), fitted_exponent=float(usage[1][ae] / usage_n[1]), uniform_over_used_cards=float(usage[1][0] / usage_n[1]), exponent_fitted_on_even=float(ALPHAS[ae])))
    theta = fit_gate(gate); w = best_w(rep); st = fit_stay(stay, quad=False); mv = stay[stay.stay.eq(0)]; q_home = float((mv.to_home[mv.away.eq(1)].sum() + smooth) / (mv.away.eq(1).sum() + 2 * smooth))
    # destinations of a move that does not go home: counts by the customer's home, backed off to the global distribution
    dm = mv[(mv.to_home.eq(0)) & mv.home.ge(0)]; glob = np.bincount(dm.dest, minlength=P).astype(float) + smooth; glob[stats["columns"][PLACE]["codes"][ONLINE_PLACE]] = 0.0; glob /= glob.sum()
    dest = np.tile(dest_kappa * glob, (P + 1, 1))                                      # row P: the customer has no home yet
    np.add.at(dest, (dm.home.to_numpy(), dm.dest.to_numpy()), 1.0); dest[P] = glob; dest /= dest.sum(1, keepdims=True)
    fp = np.bincount(fraud.place, minlength=P).astype(float) + smooth * (np.bincount(fraud.place, minlength=P) > 0); fp[stats["columns"][PLACE]["codes"][ONLINE_PLACE]] = 0.0; fp /= fp.sum()
    hp = fraud[fraud.has_prev.eq(1)]; r_same = float((hp.same_prev.sum() + smooth) / (len(hp) + 2 * smooth))
    nb = len(pos_edges) + 1; nu = np.zeros((9, nb))
    for a in range(9):
        for b in range(nb):
            s = card[(card.ncards.eq(a)) & (card.bin.eq(b))]; pool = card[card.ncards.eq(a)]; base = (pool.new.sum() + smooth) / (len(pool) + 2 * smooth) if len(pool) else 0.0
            nu[a, b] = (s.new.sum() + smooth) / (len(s) + 2 * smooth) if len(s) >= 20 else base
    nu[0] = 1.0
    report = dict(rows=dict(gate=int(len(gate)), repeat=int(len(rep)), stay=int(len(stay)), fraud_card_present=int(len(fraud)), card=int(len(card))), held_out_mean_log_likelihood=held,
                  gate_coefficients=dict(zip(GATE_FEATURES, np.round(theta, 4).tolist())), repeat_log_weight=w, stay=st, stay_rate=dict(home=float(stay.stay[stay.away.eq(0)].mean()), away=float(stay.stay[stay.away.eq(1)].mean())),
                  to_home_when_leaving_an_away_place=q_home, card_usage_exponent=float(ALPHAS[aa]), fraud=dict(same_place_as_previous_fraud_row=r_same, away_share=float(fraud.away.mean()), at_the_owners_current_place=float(fraud.at_owner.mean()), places_used=int((np.bincount(fraud.place, minlength=P) > 0).sum())),
                  new_card_rate_by_cards_so_far=[float(card.new[card.ncards.eq(a)].mean()) if card.ncards.eq(a).any() else None for a in range(9)])
    params = dict(theta=theta.tolist(), w=w, stay=st, q_home=q_home, dest=dest.tolist(), fraud_place=fp.tolist(), r_same=r_same, nu=nu.tolist(), card_alpha=float(ALPHAS[aa]), pos_edges=[int(v) for v in pos_edges], n_places=P, n_cards=C)
    return params, report


@contextmanager
def place_module(stats, params, parts=PARTS, home_codes=None):
    """Wrap the current generation.SequentialModel (the adopted stack, merchant module inside). Enter LAST.
    home_codes: one place code per context row, in the order of the context table (-1 = unknown: the place with most rows so far is used)."""
    import mostlyai.engine._tabular.generation as generation
    from mostlyai.engine._common import get_argn_name
    assert set(parts) <= set(PARTS)

    def key(col):
        s = stats["columns"][col]; return get_argn_name(s["argn_processor"], s["argn_table"], s["argn_column"]) + "__cat"
    label_key, m_key, u_key, card_key, place_key = key(LABEL), key(MERCHANT), key(CHANNEL), key(CARD), key(PLACE)
    c1 = int(stats["columns"][LABEL]["codes"]["1"]); rare = int(stats["columns"][MERCHANT]["codes"][RARE]); on_u = int(stats["columns"][CHANNEL]["codes"][ONLINE]); on_p = int(stats["columns"][PLACE]["codes"][ONLINE_PLACE])
    P, C, V = len(stats["columns"][PLACE]["codes"]), len(stats["columns"][CARD]["codes"]), len(stats["columns"][MERCHANT]["codes"]); assert P == params["n_places"] and C == params["n_cards"]
    card_real = torch.tensor([i for s, i in stats["columns"][CARD]["codes"].items() if str(s).isdigit()], dtype=torch.long)       # real card codes (not the rare / null tokens)
    parent_model = generation.SequentialModel; do = {p: (p in parts) for p in PARTS}; do_fc = do["fraud"] or do["fraud_card"]; do_fp = do["fraud"] or do["fraud_place"]      # with "fraud" both are on, as before
    counter = dict(rows=0, proposals_stay=0.0, proposals_move=0.0, place_rows_from_state=0, place_rows_from_backbone=0, place_rows_online=0, fraud_place_rows=0, card_rows_normal=0, card_rows_fraud=0, gate_rows=0)

    class PlaceModel(parent_model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs); t = lambda v: torch.tensor(v, dtype=torch.float64, device=self.device)
            self.pl_theta = t(params["theta"]); self.pl_stay = t([params["stay"]["home"], params["stay"]["away"]]); self.pl_dest = t(params["dest"]); self.pl_fp = t(params["fraud_place"]); self.pl_nu = t(params["nu"])
            self.pl_edges = torch.tensor(params["pos_edges"], dtype=torch.float64, device=self.device); self.pl_card_real = card_real.to(self.device)
            self.pl_label = self.pl_u = None; self.pl_hooked = False; self.pl_shift = self.pl_inplace = None; self.pl_w = float(np.exp(params["w"]))
            self.embedders.get(label_key).register_forward_pre_hook(lambda mod, a: self._pl_capture("pl_label", a))
            self.embedders.get(u_key).register_forward_pre_hook(lambda mod, a: self._pl_capture("pl_u", a))

        def _pl_capture(self, name, args):
            out = args[0]
            if out.dim() == 2:
                setattr(self, name, out.reshape(-1).long())

        def _pl_home(self):
            running = torch.where(self.pl_pcount.sum(1).gt(0), self.pl_pcount.argmax(1), torch.full_like(self.pl_st[:, 0], -1))
            return torch.where(self.pl_st[:, 4].ge(0), self.pl_st[:, 4], running)

        def _pl_pre(self, module, args):
            """Before the merchant is predicted: the proposal z' and what the merchant module reads from it."""
            if len(args) < 2 or args[1] != m_key or self.pl_label is None:
                return None
            st = self.pl_st; z, run = st[:, 0], st[:, 1]; B = len(z); dev = z.device; home = self._pl_home(); ar = torch.arange(B, device=dev)
            if do["place"]:
                away = z.ne(home) & z.ge(0); lr = torch.log1p(run.double()); co = self.pl_stay[away.long()]; stay = torch.rand(B, device=dev, dtype=torch.float64) < torch.sigmoid(co[:, 0] + co[:, 1] * lr + co[:, 2] * lr ** 2)
                pd_ = self.pl_dest[torch.where(home.ge(0), home, torch.full_like(home, P))].clone(); pd_[ar, z.clamp(min=0)] = 0.0; pd_[ar, home.clamp(min=0)] = torch.where(home.ge(0), torch.zeros(B, dtype=torch.float64, device=dev), pd_[ar, home.clamp(min=0)])
                pd_ = pd_ / pd_.sum(1, keepdim=True).clamp(min=1e-300); other = torch.multinomial(pd_.clamp(min=1e-300), 1).squeeze(1)
                go_home = away & (torch.rand(B, device=dev, dtype=torch.float64) < params["q_home"]); moved = torch.where(go_home, home, other)
                zp = torch.where(z.lt(0), z, torch.where(stay, z, moved)); counter["proposals_stay"] += float((stay & z.ge(0)).sum()); counter["proposals_move"] += float((~stay & z.ge(0)).sum())
            else:
                zp = z
            self.pl_zp = zp
            if do["merchant"]:
                k = self.pl_kfirst[ar, zp.clamp(min=0)].double() * zp.ge(0); lk = torch.log1p(k); none = zp.lt(0)
                x = torch.stack([torch.ones_like(lk), lk, lk ** 2, (k.eq(0) & ~none).double() + none.double() * 1.0, (zp.ne(home) & zp.ge(0) & home.ge(0)).double(), none.double()], -1)
                self.pl_shift = (x * self.pl_theta).sum(-1); self.pl_inplace = self.pl_lastplace.eq(zp.unsqueeze(1)) & zp.ge(0).unsqueeze(1); counter["gate_rows"] += B
            return None

        def _pl_replace(self, module, args, output):
            sub = args[1]
            if sub not in (card_key, place_key) or self.pl_label is None:
                return output
            fraud = self.pl_label.eq(c1); B = len(fraud); dev = output.device; ar = torch.arange(B, device=dev); back = torch.softmax(output[:, -1, :].double(), -1); new = back.clone(); st = self.pl_st
            if sub == card_key and (do["card"] or do_fc):
                cc = self.pl_ccount.double(); used = cc.gt(0); any_used = used.any(1); ca = torch.where(used, cc.clamp(min=1.0) ** params.get("card_alpha", 1.0), torch.zeros_like(cc)); p_used = ca / ca.sum(1, keepdim=True).clamp(min=1e-300)
                if do["card"]:
                    real = torch.zeros(C, dtype=torch.bool, device=dev); real[self.pl_card_real] = True; pn = back.masked_fill(used | ~real.unsqueeze(0), 0.0); can_new = pn.sum(1).gt(1e-12); pn = pn / pn.sum(1, keepdim=True).clamp(min=1e-300)
                    n = self.mm_counts.sum(1); b = torch.bucketize(n, self.pl_edges, right=True); nu = self.pl_nu[used.sum(1).clamp(max=8), b]; nu = torch.where(any_used, nu, torch.ones_like(nu)); nu = torch.where(can_new, nu, torch.zeros_like(nu))
                    pr = nu.unsqueeze(1) * pn + (1 - nu).unsqueeze(1) * p_used; ok = ~fraud & (can_new | any_used); new[ok] = pr[ok]; counter["card_rows_normal"] += int(ok.sum())
                if do_fc and fraud.any():
                    fc = st[:, 2]; has = fraud & fc.ge(0); oh = torch.zeros_like(new); oh[ar, fc.clamp(min=0)] = 1.0; new[has] = oh[has]
                    first = fraud & fc.lt(0) & any_used; fa = params.get("fraud_card_alpha")      # 2026-12-12 (PROTOCOL section 18): a separate exponent for the first fraud card; absent = the card exponent, as before
                    if fa is None:
                        p_first = p_used
                    else:
                        cf = torch.where(used, cc.clamp(min=1.0) ** float(fa), torch.zeros_like(cc)); p_first = cf / cf.sum(1, keepdim=True).clamp(min=1e-300)
                    new[first] = p_first[first]; counter["card_rows_fraud"] += int(fraud.sum())
            elif sub == place_key and (do["place"] or do_fp) and self.pl_u is not None:
                online = self.pl_u.eq(on_u); oh_on = torch.zeros_like(new); oh_on[:, on_p] = 1.0; new[online] = oh_on[online]; counter["place_rows_online"] += int(online.sum())
                pres = ~online; nb_ = back.clone(); nb_[:, on_p] = 0.0; nb_ = nb_ / nb_.sum(1, keepdim=True).clamp(min=1e-300); new[pres] = nb_[pres]              # a card-present row is never ONLINE
                if do["place"]:
                    zp = self.pl_zp; rows = pres & ~fraud & zp.ge(0); oh = torch.zeros_like(new); oh[ar, zp.clamp(min=0)] = 1.0; new[rows] = oh[rows]
                    counter["place_rows_from_state"] += int(rows.sum()); counter["place_rows_from_backbone"] += int((pres & ~fraud & zp.lt(0)).sum())
                if do_fp:
                    rows = pres & fraud
                    if rows.any():
                        fpl = st[:, 3]; oh = torch.zeros_like(new); oh[ar, fpl.clamp(min=0)] = 1.0; r = torch.where(fpl.ge(0), torch.full((B,), params["r_same"], dtype=torch.float64, device=dev), torch.zeros(B, dtype=torch.float64, device=dev))
                        pr = r.unsqueeze(1) * oh + (1 - r).unsqueeze(1) * self.pl_fp.unsqueeze(0); new[rows] = pr[rows]; counter["fraud_place_rows"] += int(rows.sum())
            else:
                return output
            out = output.clone(); out[:, -1, :] = new.clamp(min=1e-12).log().to(output.dtype)
            return out

        def forward(self, x, mode, **kwargs):
            if mode != "gen":
                return super().forward(x, mode, **kwargs)
            state = kwargs.get("history_state")
            if state is None:
                B = kwargs["batch_size"]; dev = self.device
                st = torch.full((B, 5), -1, dtype=torch.long, device=dev); st[:, 1] = 0
                if home_codes is not None:      # one batch holds every context row in order (asserted)
                    assert B == len(home_codes), (B, len(home_codes)); st[:, 4] = torch.tensor(home_codes, dtype=torch.long, device=dev)
                pcount = torch.zeros((B, P), dtype=torch.float32, device=dev); kfirst = torch.zeros((B, P), dtype=torch.float32, device=dev)
                lastplace = torch.full((B, V), -1, dtype=torch.long, device=dev); ccount = torch.zeros((B, C), dtype=torch.float32, device=dev)
            else:
                st, pcount, kfirst, lastplace, ccount = (s[0] for s in state[-5:]); kwargs["history_state"] = tuple(state[:-5])
            self.pl_st, self.pl_pcount, self.pl_kfirst, self.pl_lastplace, self.pl_ccount = st, pcount, kfirst, lastplace, ccount
            self.pl_label = self.pl_u = None; self.pl_shift = self.pl_inplace = None; self.pl_zp = st[:, 0]
            if not self.pl_hooked:  # after load_model_weights -> after the other modules' hooks
                self.predictors.register_forward_pre_hook(self._pl_pre); self.predictors.register_forward_hook(self._pl_replace); self.pl_hooked = True
            outputs, history, recurrent = super().forward(x, mode, **kwargs)
            lab = outputs[label_key].reshape(-1).eq(c1); m = outputs[m_key].reshape(-1).long(); u = outputs[u_key].reshape(-1).long(); cd = outputs[card_key].reshape(-1).long(); pl = outputs[place_key].reshape(-1).long()
            B = len(m); ar = torch.arange(B, device=m.device); pres = u.ne(on_u) & pl.ne(on_p); npres = ~lab & pres; counter["rows"] += B
            known = torch.gather(self.mm_counts, 1, m.unsqueeze(1)).squeeze(1).gt(0) & m.ne(rare)       # merchant memory BEFORE this row (the merchant module updated a clone)
            st = st.clone(); pcount = pcount.clone(); kfirst = kfirst.clone(); lastplace = lastplace.clone(); ccount = ccount.clone()
            kfirst[ar, pl] += (npres & ~known).float(); pcount[ar, pl] += npres.float()
            same = pl.eq(st[:, 0]); st[:, 1] = torch.where(npres, torch.where(same, st[:, 1] + 1, torch.ones_like(st[:, 1])), st[:, 1]); st[:, 0] = torch.where(npres, pl, st[:, 0])
            rows = npres & m.ne(rare); lastplace[ar[rows], m[rows]] = pl[rows]
            ccount[ar, cd] += (~lab).float()
            st[:, 2] = torch.where(lab & st[:, 2].lt(0), cd, st[:, 2]); st[:, 3] = torch.where(lab & pres, pl, st[:, 3])
            return outputs, history, (*recurrent, st.unsqueeze(0), pcount.unsqueeze(0), kfirst.unsqueeze(0), lastplace.unsqueeze(0), ccount.unsqueeze(0))

    generation.SequentialModel = PlaceModel
    try:
        yield dict(parts=list(parts), keys=dict(label=label_key, merchant=m_key, channel=u_key, card=card_key, place=place_key), counter=counter)
    finally:
        generation.SequentialModel = parent_model
