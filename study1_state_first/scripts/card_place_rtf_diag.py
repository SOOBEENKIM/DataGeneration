"""card_place_v1, PROTOCOL.md section 17: why AUPRC stays the same on REaLTabFormer with the fraud-card part (diagnostic).

    python -I study1_state_first/scripts/card_place_rtf_diag.py

Reads the existing score files (reports/UTILITY_*.csv), the existing generated tables of R, RLf and of BA, LfA at the same seeds,
and the train table (train customers). No detector is trained, nothing is generated, the development table is not read.
Writes reports/DIAG_RTF_PART.json.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as ss  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import card_place_eval as ce  # noqa: E402  (feats_v2 only; _init, which reads the development table, is never called)

REPORTS = ce.REPORTS; ARMS = ["BA", "LfA", "R", "RLf"]; FITS = [20261108, 20261109, 20261110]; FEATS = ce.PLACE_F + ce.CARD_F
SETS = ["old", "place", "card", "v2"]; TAG = ""          # 2026-12-13 (PROTOCOL section 18): --arms / --tag re-measure A, B, D on other arms into separately named files


def seeds(i):
    return [20261100 + 10 * i, 20261101 + 10 * i]


def scores():
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))], ignore_index=True)
    return t.drop_duplicates(["arm", "fit_seed", "generation_seed"])


def measure_a(t):
    out = {}
    for arm in ARMS:
        d = t[t.arm.eq(arm)]; per = d.groupby("fit_seed")[[f"{s}_auprc" for s in SETS]].mean(); per.columns = SETS
        per["place_minus_old"] = per.place - per.old; per["card_minus_old"] = per.card - per.old; per["v2_minus_old"] = per.v2 - per.old
        out[arm] = dict(runs=int(len(per)), tables=int(len(d)), mean=per.mean().round(4).to_dict(), std=per.std(ddof=1).round(4).to_dict(), per_run={int(k): v for k, v in per.round(4).to_dict(orient="index").items()})
    return out


def separation(f):
    """Per feature: mean on fraud rows, mean on normal rows, one-feature AUROC; over all rows, online rows, card-present rows."""
    y = f.y.to_numpy().astype(bool); online = f.use_chip.astype(str).eq(ce.ONLINE).to_numpy(); res = {}
    for name, m in (("all", np.ones(len(f), bool)), ("online", online), ("card_present", ~online)):
        r = dict(rows=int(m.sum()), fraud_rows=int((m & y).sum()))
        for c in FEATS:
            x = f[c].to_numpy(dtype=float)
            if (m & y).sum() < 2 or (name == "online" and c in ce.PLACE_F):
                continue
            r[c] = dict(fraud=float(x[m & y].mean()), normal=float(x[m & ~y].mean()), auroc=float(roc_auc_score(y[m], x[m])))
        res[name] = r
    return res


def measure_b():
    out = {"real_train": separation(ce.feats_v2(pd.read_parquet(ce.TRAIN)))}; print("real train done", flush=True)
    for arm in ARMS:
        per = []
        for i, fs in enumerate(FITS):
            for gs in seeds(i):
                p = ce.table_path(arm, fs, gs); assert p.exists(), p
                per.append(dict(fit_seed=fs, generation_seed=gs, **separation(ce.feats_v2(pd.read_parquet(p))))); print(arm, fs, gs, flush=True)
        mean = {}
        for part in ("all", "online", "card_present"):
            mean[part] = dict(fraud_rows=float(np.mean([q[part]["fraud_rows"] for q in per])))
            for c in FEATS:
                v = [q[part][c] for q in per if c in q[part]]
                if v:
                    mean[part][c] = {k: float(np.mean([w[k] for w in v])) for k in ("fraud", "normal", "auroc")}; mean[part][c]["tables"] = len(v)
        out[arm] = dict(tables=len(per), mean=mean, per_table=per)
    return out


def measure_c(t):
    d = t[t.arm.isin(["R", "RLf"])].sort_values(["fit_seed", "generation_seed", "arm"]); rows = d[["arm", "fit_seed", "generation_seed", "train_fraud", "old_auprc", "v2_auprc"]].round(4).to_dict(orient="records"); rho = {}
    for s in ("old_auprc", "v2_auprc"):
        r = ss.spearmanr(d.train_fraud, d[s]); rho[s] = dict(spearman=float(r.statistic), tables=int(len(d)))
        for arm in ("R", "RLf"):
            q = d[d.arm.eq(arm)]; rho[s][arm] = float(ss.spearmanr(q.train_fraud, q[s]).statistic)
    return dict(tables=rows, rank_correlation=rho)


def first_card(frame, alpha=.7):
    """Section 17.1: the card of each fraud customer's first fraud row against the cards used before it."""
    d = frame.sort_values(["entity_id", "event_index"], kind="stable"); d = d.assign(card=d.card.astype(str), y=pd.to_numeric(d.event_is_fraud, errors="coerce").eq(1)); rows = []
    for _, g in d[d.entity_id.isin(d.entity_id[d.y].unique())].groupby("entity_id", sort=False):
        i = int(np.argmax(g.y.to_numpy())); past = g.card.iloc[:i].value_counts(); f = g.card.iloc[i]; n = past.to_numpy(dtype=float)
        r = dict(past_rows=int(n.sum()), cards_before=int(len(n)), new_card=bool(f not in past.index))
        if len(n) >= 2 and not r["new_card"]:
            sh = n / n.sum(); pa = n ** alpha / (n ** alpha).sum(); top = int(np.argmax(n)); r.update(fraud_card_share=float(past[f] / n.sum()), fraud_card_is_top=bool(past.index[top] == f), rule_share=float((pa * sh).sum()), rule_top=float(pa[top]), uniform_share=float(sh.mean()), uniform_top=float(1 / len(n)))
        rows.append(r)
    t = pd.DataFrame(rows); q = t.dropna(subset=["fraud_card_share"]) if "fraud_card_share" in t else t.iloc[:0]
    return dict(fraud_customers=int(len(t)), first_fraud_on_a_card_not_used_before=float(t.new_card.mean()), no_row_before_first_fraud=int((t.past_rows == 0).sum()), customers_with_2_or_more_cards_before=int(len(q)),
                **({k: float(q[k].astype(float).mean()) for k in ("fraud_card_is_top", "fraud_card_share", "rule_top", "rule_share", "uniform_top", "uniform_share")} if len(q) else {}))


def measure_d():
    out = {"real_train": first_card(pd.read_parquet(ce.TRAIN))}
    for arm in ARMS:
        per = [dict(fit_seed=fs, generation_seed=gs, **first_card(pd.read_parquet(ce.table_path(arm, fs, gs)))) for i, fs in enumerate(FITS) for gs in seeds(i)]
        keys = [k for k in per[0] if k not in ("fit_seed", "generation_seed")]; out[arm] = dict(tables=len(per), mean={k: float(np.mean([q[k] for q in per if k in q])) for k in keys}, per_table=per); print(arm, flush=True)
    (REPORTS / f"DIAG_RTF_PART_FIRSTCARD{TAG}.json").write_text(json.dumps(dict(section="PROTOCOL 17.1 (added after A-C were seen; table statistics only)", D_first_fraud_card=out), indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, json.dumps({a: round(b, 3) for a, b in (v if k == "real_train" else v["mean"]).items()}))


def main():
    global ARMS, TAG
    if "--arms" in sys.argv:
        i = sys.argv.index("--arms"); j = i + 1
        while j < len(sys.argv) and not sys.argv[j].startswith("--"):
            j += 1
        ARMS = sys.argv[i + 1:j]
    if "--tag" in sys.argv:
        TAG = "_" + sys.argv[sys.argv.index("--tag") + 1]
    if len(sys.argv) > 1 and sys.argv[1] == "first_card":
        return measure_d()
    t = scores(); res = dict(section="PROTOCOL 17 (diagnostic; no detector run, the development table is not read)", A_auprc_by_feature_group=measure_a(t), C_fraud_rows_and_auprc=measure_c(t))
    res["B_feature_separation"] = measure_b()
    (REPORTS / f"DIAG_RTF_PART{TAG}.json").write_text(json.dumps(res, indent=1), encoding="utf-8"); print("written", REPORTS / f"DIAG_RTF_PART{TAG}.json")


if __name__ == "__main__":
    main()
