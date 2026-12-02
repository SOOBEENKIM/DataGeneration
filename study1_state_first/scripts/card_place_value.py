"""Train customers only. Does the registered detector gain on REAL rows when it also sees the card and the place? (even half trains, odd half is scored)"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT))
import benchmarks.fraud_utility as fu
from sklearn.metrics import average_precision_score
d = pd.read_parquet(ROOT / "artifacts/study1/card_streams_v1/train_2013_with_card.parquet"); fu.configure(d)
f = fu.features(d); g = f.entity_id; pres = ~f.use_chip.astype(str).str.contains("Online"); st = f.state.where(pres)
home = st.groupby(g).agg(lambda x: x.value_counts().index[0] if x.notna().any() else None); f["away"] = (pres & st.ne(g.map(home))).astype(int)
ps = st.groupby(g).ffill().groupby(g).shift(); f["same_state_prev"] = (pres & st.eq(ps)).astype(int)
# previous 5 card-present rows: how many in the same state as this row / how many away
pp = f[pres].copy(); gp = pp.entity_id; cnt = pd.Series(0.0, index=pp.index); aw = pd.Series(0.0, index=pp.index)
for k in range(1, 6):
    cnt += pp.state.groupby(gp).shift(k).eq(pp.state).astype(float); aw += pp.away.groupby(gp).shift(k).fillna(0)
f["same_state_5"] = cnt.reindex(f.index).fillna(-1); f["away_5"] = aw.reindex(f.index).fillna(-1)
f["seen_merchant_card"] = f.duplicated(["entity_id", "card", "receiver_or_mark"]).astype(int); f["same_card_prev"] = f.card.eq(f.card.groupby(g).shift()).astype(int)
n_card = f.groupby(["entity_id", "card"]).cumcount(); f["card_share_past"] = (n_card / f.event_index.clip(lower=1)).clip(upper=1)
last = f.groupby(["entity_id", "card"]).event_index.shift(); f["rows_since_card"] = np.log1p((f.event_index - last).fillna(2000))
sc5 = pd.Series(0.0, index=f.index)
for k in range(1, 6):
    sc5 += f.card.groupby(g).shift(k).eq(f.card).astype(float)
f["same_card_5"] = sc5
BASE = fu.select_columns(list(fu.ROW) + fu.HISTORY); PLACE = ["away", "same_state_prev", "same_state_5", "away_5"]; CARD = ["seen_merchant_card", "same_card_prev", "card_share_past", "rows_since_card", "same_card_5"]
tr = f[f.entity_id % 2 == 0]; te = f[f.entity_id % 2 == 1]; y = te.y.to_numpy().astype(bool); online = te["chan_Online Transaction"].to_numpy() == 1; k = int(round(.01 * len(te)))
print("fraud rows scored", y.sum(), "card-present", (y & ~online).sum())
for name, cols in (("registered features", BASE), ("+ place", BASE + PLACE), ("+ card", BASE + CARD), ("+ place + card", BASE + PLACE + CARD), ("+ away only", BASE + ["away"])):
    r = []
    for seed in (20261108, 20261109, 20261110):
        clf = fu.fit(tr, cols, seed=seed, detector="stable"); p = clf.predict_proba(te[cols].to_numpy())[:, 1]; al = np.zeros(len(te), bool); al[np.argsort(-p, kind="stable")[:k]] = True
        r.append((average_precision_score(y, p), al[y].mean(), al[y & online].mean(), al[y & ~online].mean()))
    r = np.mean(r, 0); print(f"{name:22s} AUPRC {r[0]:.3f}  caught {r[1]:.3f}  online {r[2]:.3f}  card-present {r[3]:.3f}")
yy = f.y.to_numpy().astype(bool); pr = pres.to_numpy(); new = f.seen_merchant.to_numpy() == 0
for nm, m in (("card-present fraud", yy & pr), ("card-present normal, first visit", ~yy & pr & new), ("card-present normal, repeat", ~yy & pr & ~new)):
    print(f"{nm:34s} away {f.away.to_numpy()[m].mean():.3f}  same state as previous card-present row {f.same_state_prev.to_numpy()[m].mean():.3f}  of last 5 in this state {f.same_state_5.to_numpy()[m].mean():.2f}  of last 5 away {f.away_5.to_numpy()[m].mean():.2f}")
a = f.away.to_numpy()[pr & ~yy]; e = f.entity_id.to_numpy()[pr & ~yy]; nxt = np.r_[a[1:], 0]; same_e = np.r_[e[1:] == e[:-1], False]
print("normal card-present rows: P(next away | away) %.3f, P(next away | home) %.3f" % (nxt[(a == 1) & same_e].mean(), nxt[(a == 0) & same_e].mean()))
print("first visits among normal card-present rows: away %.3f, home %.3f" % (new[pr & ~yy][a == 1].mean(), new[pr & ~yy][a == 0].mean()))
