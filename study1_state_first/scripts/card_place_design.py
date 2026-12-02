"""card_place_v1, design check before the component is registered (train customers only; no detector; no generation).

Question: in the adopted merchant module a normal row is a first visit with a probability that depends on the row number only, and a repeat
goes to a known merchant by visit count. Does knowing WHERE the customer is (the place of the current stretch) predict these two choices on
held-out customers?  Fit on even customers, scored on odd customers.

  z_t = the place of the row if card-present, else the place of the customer's previous card-present row (the stretch the customer is in)
  k_t = number of distinct merchants the customer has already used at z_t (card-present rows)

  A. first visit or not (normal rows):   position table (adopted form)   vs   position table + place familiarity (logistic on the table's logit)
  B. which known merchant (normal repeat rows):  (count + kappa)          vs   (count + kappa) x exp(w * 1[merchant already used at z_t])
     (kappa = 8 for every type here; the adopted module uses kappa x a type rate - a simplification of this check)

    python -I study1_state_first/scripts/card_place_design.py
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PREP = ROOT / "artifacts/study1/card_place_v1/prep"; REPORTS = ROOT / "study1_state_first/card_place_v1/reports"; POS_EDGES = np.array([1, 5, 20, 100, 500]); KAPPA = 8.0


def walk(d):
    """Per normal row: position bin, first visit, k (merchants known at the current place), rows at the place, away; for repeat rows the four sums of part B."""
    d = d.sort_values(["entity_id", "event_index"], kind="stable"); out = []
    for e, x in d.groupby("entity_id", sort=False):
        m = pd.factorize(x.receiver_or_mark)[0]; pl = x.place.to_numpy(); y = pd.to_numeric(x.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy(); M = m.max() + 1
        cnt = np.zeros(M); at = {}; z = None; nplace = {}; home_cnt = {}
        for t in range(len(x)):
            pres = pl[t] != "ONLINE"; zt = pl[t] if pres else z
            if y[t] == 0:
                s = at.get(zt); known = cnt[m[t]] > 0; k = len(s) if s is not None else 0; home = max(home_cnt, key=home_cnt.get) if home_cnt else None
                row = [e, t, int(np.searchsorted(POS_EDGES, t, side="right")), int(not known), k, nplace.get(zt, 0), int(zt is not None and home is not None and zt != home), int(pres), int(zt is None), np.nan, np.nan, np.nan, np.nan]
                if known:
                    v = (cnt + KAPPA) * (cnt > 0); inz = np.zeros(M, bool)
                    if s:
                        inz[list(s)] = True
                    row[9:] = [v[m[t]], float(inz[m[t]]), v[inz].sum(), v[~inz].sum()]
                out.append(row)
            # update with every row (fraud rows too: the generator's memory counts every row)
            cnt[m[t]] += 1
            if pres:
                at.setdefault(pl[t], set()).add(m[t]); nplace[pl[t]] = nplace.get(pl[t], 0) + 1; z = pl[t]
                if y[t] == 0:
                    home_cnt[pl[t]] = home_cnt.get(pl[t], 0) + 1
    return pd.DataFrame(out, columns=["entity_id", "t", "pos", "new", "k", "n_place", "away", "present", "no_place_yet", "v_chosen", "chosen_in_place", "v_in", "v_out"])


def logistic(X, y, off, l2=1.0, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(off + X @ b, -30, 30))); g = X.T @ (y - p) - l2 * b; H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1]); step = np.clip(np.linalg.solve(H, g), -1.0, 1.0); b += step   # damped Newton
        if np.abs(step).max() < 1e-9:
            break
    return b


def feats(w):
    lk = np.log1p(w.k.to_numpy(float))
    return np.c_[np.ones(len(w)), lk, lk ** 2, (w.k == 0).to_numpy(float), w.away.to_numpy(float), w.no_place_yet.to_numpy(float)]


def main():
    t0 = time.time(); d = pd.read_parquet(PREP / "train.parquet"); w = walk(d); ev = w[w.entity_id % 2 == 0]; od = w[w.entity_id % 2 == 1]; res = dict(rows=int(len(w)), fit_rows=int(len(ev)), scored_rows=int(len(od)))
    # A
    tab = (ev.groupby("pos").new.sum() + .5) / (ev.groupby("pos").new.size() + 1); lo = lambda q: np.log(q) - np.log1p(-q); off_e = lo(ev.pos.map(tab).to_numpy()); off_o = lo(od.pos.map(tab).to_numpy())
    ll = lambda y, z: float(np.mean(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z))); b = logistic(feats(ev), ev.new.to_numpy(float), off_e)
    res["A_first_visit"] = dict(held_out_log_likelihood_per_row=dict(position_table=ll(od.new.to_numpy(float), off_o), position_table_plus_place=ll(od.new.to_numpy(float), off_o + feats(od) @ b)),
                                coefficients=dict(zip(["const", "log1p(k)", "log1p(k)^2", "k==0", "away", "no place yet"], b.round(4).tolist())),
                                first_visit_rate_by_k=od.assign(kb=pd.cut(od.k, [-1, 0, 1, 3, 7, 15, 31, 10**6], labels=["0", "1", "2-3", "4-7", "8-15", "16-31", "32+"])).groupby("kb", observed=True).new.mean().round(4).to_dict())
    pp = 1 / (1 + np.exp(-(off_o + feats(od) @ b))); p0 = 1 / (1 + np.exp(-off_o)); cp = od.present.eq(1).to_numpy(); aw = od.away.eq(1).to_numpy() & cp; hm = od.away.eq(0).to_numpy() & cp
    res["A_first_visit"]["implied_first_visit_rate_card_present"] = dict(real=dict(away=float(od.new[aw].mean()), home=float(od.new[hm].mean())), position_table=dict(away=float(p0[aw].mean()), home=float(p0[hm].mean())), with_place=dict(away=float(pp[aw].mean()), home=float(pp[hm].mean())))
    # B
    re, ro = ev[ev.new.eq(0)], od[od.new.eq(0)]

    def llb(r, wgt):
        num = r.v_chosen * np.exp(wgt * r.chosen_in_place); den = r.v_out + np.exp(wgt) * r.v_in; return float(np.mean(np.log(num / den)))
    grid = np.linspace(-1, 6, 141); best = float(grid[int(np.argmax([llb(re, g) for g in grid]))])
    res["B_repeat_choice"] = dict(repeat_rows_scored=int(len(ro)), fitted_log_weight_of_merchants_used_at_the_place=best, held_out_log_likelihood_of_the_merchant=dict(count=llb(ro, 0.0), count_x_place=llb(ro, best)),
                                  share_of_repeat_rows_at_a_merchant_already_used_at_the_place=float(ro.chosen_in_place.mean()), share_of_the_count_mass_at_the_place=float((ro.v_in / (ro.v_in + ro.v_out)).mean()))
    res["seconds"] = round(time.time() - t0, 1); res["development_or_test_rows_read"] = 0
    (REPORTS / "DESIGN_CHECK.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
