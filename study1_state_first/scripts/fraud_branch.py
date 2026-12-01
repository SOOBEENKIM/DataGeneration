"""fraud_branch_v1: the two tables that correct the fraud branch of the adopted merchant and attribute modules
(study1_state_first/fraud_branch_v1/PROTOCOL.md). Train table only.

  M  repeat choice of a fraud row. The adopted merchant module picks a repeated merchant by the customer's visit counts whatever the
     label. For fraud rows the weight of a past merchant m becomes (count_m + kappa * rho[type(m)]) * w[type(m)], with one weight per
     merchant type fitted by maximum likelihood on the repeat fraud rows of train (smoothed by `alpha` pseudo-rows at weight 1).
  C  channel of a fraud row. The adopted attribute module draws it from two cells (merchant new / repeated to the customer). It becomes
     P(online | fraud, category, new / repeated), each cell shrunk to its two-cell value by `kappa_c` pseudo-rows.
"""
import numpy as np
import pandas as pd

ONLINE = "Online Transaction"; RARE = "_RARE_"
ALPHAS = (.5, 1.0, 2.0); KAPPAS = (.5, 1.0, 2.0, 5.0)


def walk(train, codes, rare_code, cat_of_m, prior, K):
    """Fraud rows of train in the generator's code space: for each, whether its merchant is a repeat (known code visited before),
    and the mass of the adopted repeat distribution per merchant type just before the row (counts + prior over visited known codes)."""
    d = train.sort_values(["entity_id", "event_index"], kind="stable"); m = d.receiver_or_mark.astype(str).map(codes).fillna(rare_code).astype(int).to_numpy()
    y = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy(); ent = d.entity_id.to_numpy(); start = np.flatnonzero(np.r_[True, ent[1:] != ent[:-1]]); end = np.r_[start[1:], len(d)]
    rows = []
    for i, j in zip(start, end):
        if not y[i:j].any():
            continue
        mass = np.zeros(K); seen = {}
        for t in range(i, j):
            c = m[t]
            if y[t]:
                rows.append(dict(entity_id=int(ent[t]), repeat=bool(c != rare_code and c in seen), type=int(cat_of_m[c]), mass=mass.copy()))
            if c != rare_code:
                if c not in seen:
                    seen[c] = 0; mass[cat_of_m[c]] += prior[c]
                seen[c] += 1; mass[cat_of_m[c]] += 1.0
    return rows


def fit_weights(rows, K, alpha, iters=500):
    """MLE of w in P(type | repeat fraud row) = mass_k * w_k / sum_k' mass_k' * w_k' (minorise-maximise updates)."""
    S = np.stack([r["mass"] for r in rows]); S = S / S.sum(1, keepdims=True); n = np.bincount([r["type"] for r in rows], minlength=K).astype(float); w = np.ones(K)
    for _ in range(iters):
        d = (S / (S @ w)[:, None]).sum(0); new = (n + alpha) / (d + alpha); new = np.where(d > 0, new, 1.0)
        if np.abs(new - w).max() < 1e-9:
            w = new; break
        w = new
    return w


def loglik(rows, w):
    S = np.stack([r["mass"] for r in rows]); k = np.array([r["type"] for r in rows]); p = S[np.arange(len(k)), k] * w[k] / (S * w).sum(1)
    return float(np.log(np.clip(p, 1e-12, None)).mean())


def fraud_rows(train):
    d = train.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); d["y"] = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int)
    d["on"] = d.use_chip.astype(str).eq(ONLINE).astype(int); d["rep"] = d.duplicated(["entity_id", "receiver_or_mark"]).astype(int); d["cat"] = d.category.astype(str)
    return d[d.y.eq(1)][["entity_id", "cat", "on", "rep"]]


def channel_table(f, kappa, two=None):
    """P(online | fraud, new (0) / repeated (1), category) as a dict; `two` = the two-cell values (new, repeated)."""
    two = two if two is not None else (float(f[f.rep.eq(0)].on.mean()), float(f[f.rep.eq(1)].on.mean())); g = f.groupby(["rep", "cat"]).on.agg(["sum", "size"])
    return {(int(r), c): float((s + kappa * two[int(r)]) / (n + kappa)) for (r, c), (s, n) in zip(g.index, g.to_numpy())}, two


def channel_loglik(f, table, two):
    p = np.array([table.get((int(r), c), two[int(r)]) for r, c in zip(f.rep, f.cat)]); p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.where(f.on.to_numpy() == 1, np.log(p), np.log(1 - p)).mean())
