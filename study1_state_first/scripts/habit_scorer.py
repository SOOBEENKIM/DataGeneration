"""habit_scorer_v1: a trained scorer for the repeat choice of a FRAUD row (study1_state_first/habit_scorer_v1/PROTOCOL.md). Train table only.

The adopted merchant module picks the merchant of a repeat fraud row among the customer's known merchants in proportion to
(visit count + prior) x a fitted weight of the merchant's type (fraud_branch_v1, part M): the customer's habit (visit count) enters with a
fixed exponent of one. Here the score of a known merchant m is learned:

    score(m) = b[type(m)] + theta . x(m),      P(m) = softmax over the customer's known merchants

    x0 = log(1 + visits of m in the card's NORMAL rows)          how strong a habit m is for the owner
    x1 = 1[m was visited in a normal row]
    x2 = log(1 + visits of m in the card's earlier FRAUD rows)   the memory of the fraud rows themselves
    x3 = 1[m was visited in an earlier fraud row]
    x4 = x3 * log(1 + number of the card's earlier fraud rows)
    x5 = -log(rows since the last visit of m)

`b` (one bias per merchant type) and `theta` are trained by maximum likelihood (cross-entropy over the candidates) with an L2 penalty.
The same feature code is used for training (numpy -> torch) and inside the generator (torch).
"""
import numpy as np
import pandas as pd
import torch

RARE = "_RARE_"; F = 6; L2S = (.1, .3, 1.0, 3.0)
FEATURE_SETS = {"type": [], "type+habit": [0, 1], "type+habit+fraud memory": [0, 1, 2, 3, 4], "full": [0, 1, 2, 3, 4, 5], "habit+fraud memory+recency (no type)": [0, 1, 2, 3, 4, 5]}


def features(n_owner, n_intr, tot_f, age):
    """torch tensors of equal shape (tot_f broadcastable) -> (..., F). age >= 1."""
    has_i = n_intr.gt(0).to(n_owner.dtype)
    return torch.stack([torch.log1p(n_owner), n_owner.gt(0).to(n_owner.dtype), torch.log1p(n_intr), has_i, has_i * torch.log1p(tot_f), -torch.log(age.clamp(min=1.0))], -1)


def walk(train, codes, rare_code, cat_of_m, prior):
    """Repeat fraud rows of train in the generator's code space: the candidates (known non-rare codes), their counts, and the chosen one."""
    d = train.sort_values(["entity_id", "event_index"], kind="stable"); m = d.receiver_or_mark.astype(str).map(codes).fillna(rare_code).astype(int).to_numpy()
    y = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy(); ent = d.entity_id.to_numpy(); start = np.flatnonzero(np.r_[True, ent[1:] != ent[:-1]]); end = np.r_[start[1:], len(d)]
    rows = []
    for i, j in zip(start, end):
        if not y[i:j].any():
            continue
        no = {}; ni = {}; last = {}; tot_f = 0
        for t in range(i, j):
            c = m[t]; k = t - i
            if y[t]:
                known = c != rare_code and c in last
                if known:
                    cand = np.fromiter(last.keys(), int)
                    rows.append(dict(entity_id=int(ent[t]), cand=cand, n_owner=np.array([no.get(q, 0) for q in cand], float), n_intr=np.array([ni.get(q, 0) for q in cand], float),
                                     age=np.array([k - last[q] for q in cand], float), tot_f=float(tot_f), type=cat_of_m[cand], prior=prior[cand], chosen=int(np.flatnonzero(cand == c)[0])))
                tot_f += 1
            if c != rare_code:
                (ni if y[t] else no)[c] = (ni if y[t] else no).get(c, 0) + 1; last[c] = k
    return rows


def pack(rows):
    n = len(rows); L = max(len(r["cand"]) for r in rows); z = lambda: torch.zeros((n, L), dtype=torch.float64)
    no, ni, age, pr = z(), z(), z() + 1, z(); ty = torch.zeros((n, L), dtype=torch.long); mask = torch.zeros((n, L), dtype=torch.bool); ch = torch.zeros(n, dtype=torch.long); tf = torch.zeros((n, 1), dtype=torch.float64)
    for i, r in enumerate(rows):
        k = len(r["cand"]); no[i, :k] = torch.from_numpy(r["n_owner"]); ni[i, :k] = torch.from_numpy(r["n_intr"]); age[i, :k] = torch.from_numpy(r["age"]); pr[i, :k] = torch.from_numpy(np.asarray(r["prior"], float))
        ty[i, :k] = torch.from_numpy(np.asarray(r["type"])); mask[i, :k] = True; ch[i] = r["chosen"]; tf[i, 0] = r["tot_f"]
    return dict(x=features(no, ni, tf.expand(n, L), age), type=ty, mask=mask, chosen=ch, count=no + ni, prior=pr)


def _logp(p, theta, b, use, with_type=True):
    s = (p["x"][..., use] * theta[use]).sum(-1) + (b[p["type"]] if with_type else 0.0)
    return torch.log_softmax(s.masked_fill(~p["mask"], -1e30), -1).gather(1, p["chosen"].unsqueeze(1)).squeeze(1)


def fit(rows, K, l2, use=(0, 1, 2, 3, 4, 5), with_type=True, iters=300):
    p = pack(rows); use = list(use); theta = torch.zeros(F, dtype=torch.float64, requires_grad=True); b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta, b], lr=1.0, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); loss = -_logp(p, theta, b, use, with_type).sum() + .5 * l2 * (b ** 2).sum() + .5 * 1e-3 * (theta ** 2).sum(); loss.backward(); return loss
    opt.step(closure); th = theta.detach().clone(); keep = torch.zeros(F, dtype=torch.bool); keep[use] = True; th[~keep] = 0.0
    return dict(theta=th.tolist(), bias=(b.detach() if with_type else torch.zeros(K, dtype=torch.float64)).tolist())


def loglik(rows, params):
    p = pack(rows); return float(_logp(p, torch.tensor(params["theta"], dtype=torch.float64), torch.tensor(params["bias"], dtype=torch.float64), list(range(F))).mean())


def loglik_counts(rows, w_type=None):
    """The adopted forms: (count + prior), optionally x the fitted type weight of fraud_branch_v1 (M)."""
    p = pack(rows); s = (p["count"] + p["prior"]) * (torch.as_tensor(w_type, dtype=torch.float64)[p["type"]] if w_type is not None else 1.0); s = s * p["mask"]
    return float(torch.log((s.gather(1, p["chosen"].unsqueeze(1)).squeeze(1) / s.sum(1)).clamp(min=1e-12)).mean())
