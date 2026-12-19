import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(sys.argv[1]); d = pd.read_parquet(ROOT / "artifacts/study1/card_streams_v1/train_2013_with_card.parquet").sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
y = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy().astype(bool); g = d.entity_id; rng = np.random.default_rng(0)
print("rows", len(d), "customers", g.nunique(), "frauds", y.sum())
nc = d.groupby("entity_id").card.nunique(); print("cards per customer: mean %.2f median %d; share with 1 card %.3f, 2 %.3f, 3 %.3f, 4+ %.3f" % (nc.mean(), nc.median(), (nc == 1).mean(), (nc == 2).mean(), (nc == 3).mean(), (nc >= 4).mean()))
top = d.groupby(["entity_id", "card"]).size().groupby("entity_id").max() / d.groupby("entity_id").size(); print("share of rows on the customer's most used card: mean %.3f" % top.mean())
# 1. does the card persist from row to row?
same = (d.card.eq(d.card.groupby(g).shift())) & g.eq(g.shift()); multi = g.map(nc).gt(1).to_numpy(); valid = g.eq(g.shift()).to_numpy()
p_same = same.to_numpy()[valid & multi].mean()
sh = d.card.groupby(g).transform(lambda x: rng.permutation(x.to_numpy())); same_sh = (sh.eq(sh.groupby(g).shift())).to_numpy()[valid & multi].mean()
print("customers with 2+ cards: next row on the same card %.3f (cards shuffled within customer %.3f)" % (p_same, same_sh))
# 2. what does the card decide?  channel, merchants
mc = d[multi]; chan = mc.groupby(["entity_id", "card"]).use_chip.agg(lambda x: x.value_counts(normalize=True).to_dict())
tab = mc.groupby(["entity_id", "card", "use_chip"]).size().unstack(fill_value=0); print(tab.sum().to_dict())
onl = tab[[c for c in tab if "Online" in c][0]] / tab.sum(1); print("per card, online share: mean %.3f, sd across a customer's cards (mean) %.3f" % (onl.mean(), onl.groupby("entity_id").std().mean()))
# merchants shared between a customer's cards
sets = mc.groupby(["entity_id", "card"]).receiver_or_mark.agg(set); ov = []
for e, s in sets.groupby("entity_id"):
    s = list(s)
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            ov.append(len(s[i] & s[j]) / max(1, min(len(s[i]), len(s[j]))))
print("merchant overlap between two cards of a customer (shared / smaller set): mean %.3f" % np.mean(ov))
# a row's merchant: known to this card / only to the customer's other cards / new
seen_cust = d.duplicated(["entity_id", "receiver_or_mark"]).to_numpy(); seen_card = d.duplicated(["entity_id", "card", "receiver_or_mark"]).to_numpy()
for name, m in (("normal", ~y & multi), ("fraud", y & multi)):
    print(f"{name} rows (2+ cards): merchant known to this card %.3f, known only through another card %.3f, new to the customer %.3f  (n={m.sum()})" % (seen_card[m].mean(), (seen_cust & ~seen_card)[m].mean(), (~seen_cust)[m].mean()))
# 3. fraud and the card
f = d[y]; per = f.groupby("entity_id").card.agg(lambda x: x.value_counts(normalize=True).iloc[0]); ncf = f.groupby("entity_id").card.nunique(); print("customers with fraud %d; fraud rows on one card only: %.3f of customers; mean share on the main fraud card %.3f; cards of those customers (mean) %.2f" % (len(per), (ncf == 1).mean(), per.mean(), nc[per.index].mean()))
# inside the fraud period of a customer (first to last fraud row): rows on the fraud card vs other cards
rows = []
for e, x in d[g.isin(per.index)].groupby("entity_id"):
    yy = pd.to_numeric(x.event_is_fraud, errors="coerce").fillna(0).astype(int).to_numpy().astype(bool); ix = np.flatnonzero(yy); fc = set(x.card.to_numpy()[yy]); span = np.zeros(len(x), bool); span[ix[0]:ix[-1] + 1] = True
    # runs: fraud episodes = stretches where gaps between fraud rows < 50 rows
    on = np.isin(x.card.to_numpy(), list(fc)); rows.append(dict(e=e, span_rows=int(span.sum()), span_fraud=int(yy[span].sum()), on_card=int((span & on).sum()), on_card_fraud=int((span & on & yy).sum()), off_card=int((span & ~on).sum()), cards=x.card.nunique(), fraud_cards=len(fc)))
r = pd.DataFrame(rows); print("between a customer's first and last fraud row: rows %d, fraud %d; on a fraud card %d of which fraud %.3f; on other cards %d of which fraud 0 by construction" % (r.span_rows.sum(), r.span_fraud.sum(), r.on_card.sum(), r.on_card_fraud.sum() / r.on_card.sum(), r.off_card.sum()))
# local: within fraud runs (consecutive fraud rows separated by normal rows): normal rows sandwiched between two fraud rows within 5 rows - which card?
yi = y.astype(int); nxt = pd.Series(yi).groupby(g).shift(-1).fillna(0).to_numpy(); prv = pd.Series(yi).groupby(g).shift(1).fillna(0).to_numpy(); sand = (~y) & (nxt == 1) & (prv == 1)
pc = d.card.groupby(g).shift(1).to_numpy(); print("normal rows sandwiched between two fraud rows: %d; on the same card as the fraud row before %.3f" % (sand.sum(), (d.card.to_numpy()[sand] == pc[sand]).mean()))
fr_next_same = (d.card.to_numpy() == pc)[y & (prv == 1)]; print("fraud row after a fraud row: same card %.3f (n=%d)" % (fr_next_same.mean(), len(fr_next_same)))
# fraud card: does it also carry normal rows during the fraud days?
d["day"] = d.timestamp // 86400; fd = d[y].groupby(["entity_id", "card", "day"]).size().rename("fr").reset_index(); allr = d.groupby(["entity_id", "card", "day"]).size().rename("all").reset_index(); k = fd.merge(allr, on=["entity_id", "card", "day"])
print("on days when a card has fraud: share of that card's rows that are fraud %.3f (card-days %d)" % (k.fr.sum() / k["all"].sum(), len(k)))
# 4. errors and place
print("errors: share of rows with an error normal %.4f fraud %.4f" % (d.errors.notna()[~y].mean(), d.errors.notna()[y].mean())); print(d.errors[y].value_counts().head(5).to_string()); print(d.errors[~y].value_counts(normalize=True).head(5).round(4).to_string())
home = d[~y & d.state.notna()].groupby("entity_id").state.agg(lambda x: x.value_counts().index[0]); hs = g.map(home); pres = ~d.use_chip.astype(str).str.contains("Online").to_numpy(); away = (d.state.ne(hs) & d.state.notna()).to_numpy()
print("card-present rows outside the customer's main state: normal %.3f fraud %.3f; first-visit normal %.3f, repeat normal %.3f" % (away[pres & ~y].mean(), away[pres & y].mean(), away[pres & ~y & ~seen_cust].mean(), away[pres & ~y & seen_cust].mean()))
