"""card_place_v1: result figures in the form of the prior papers (no new experiment, no detector run).

    python -I study1_state_first/scripts/card_place_result_figures.py

Reads: the train table (train customers only), the generated tables that were already scored (arms BA, LfA, R, RLf), the stored score
tables (reports/UTILITY_*.csv) and the fitted values (stack/place_state.json). The development table is not read.
Writes: card_place_v1/figures/{data_property,structure,detection}.{png,pdf} and reports/FIGURE_STATS.json (the numbers drawn).
Colour follows the entity in every figure: real = grey, without the fraud-card layer = blue, with it = orange.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/study1/card_place_v1"; REPORTS = ROOT / "study1_state_first/card_place_v1/reports"; FIG = ROOT / "study1_state_first/card_place_v1/figures"
LABEL = "event_is_fraud"; REAL, BEFORE, AFTER, FRAUD = "#9a9a9a", "#257de0", "#f47230", "#dc3c3d"; INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BACKBONES = [("TabularARGN-based", "BA", "LfA"), ("REaLTabFormer", "R", "RLf")]; MAXC = 8; WINDOW = 30; RUNS = 3

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8.5, "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("written", FIG / f"{name}.png")


def structure(df):
    cards = df.groupby("entity_id").card.nunique(); fr = df[df[LABEL].astype(str).eq("1")]
    return np.bincount(cards.clip(upper=MAXC), minlength=MAXC + 1)[1:] / len(cards), float(cards.mean()), (float(fr.groupby("entity_id").card.nunique().eq(1).mean()) if len(fr) else np.nan)


def scores():
    return pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*2*.csv"))], ignore_index=True).drop_duplicates(["arm", "fit_seed", "generation_seed"])


def arm_structure(arm, t):
    keys = t[t.arm.eq(arm)][["fit_seed", "generation_seed"]].astype(int).drop_duplicates().sort_values(["fit_seed", "generation_seed"]).itertuples(index=False)   # the scored tables only
    rows = [structure(pd.read_parquet(ART / f"stack/gen/{arm}_{f}/generated_validation_{g}.parquet", columns=["entity_id", "card", LABEL])) for f, g in keys]
    return dict(tables=len(rows), dist=np.mean([r[0] for r in rows], axis=0), cards=float(np.mean([r[1] for r in rows])), one_card=float(np.nanmean([r[2] for r in rows])))


def fig_data_property(train, stats):
    t = train.sort_values(["entity_id", "event_index"]).copy(); t["day"] = t.gap.fillna(0).groupby(t.entity_id).cumsum() / 86400.; fr = t[t[LABEL].astype(str).eq("1")]
    per = fr.groupby("entity_id").agg(cards=("card", "nunique"), n=("card", "size"), days=("day", lambda d: d.astype(int).nunique())); per["ncards"] = t.groupby("entity_id").card.nunique()
    cand = per[(per.cards == 1) & (per.ncards >= 3)].reset_index().sort_values(["days", "n", "entity_id"], ascending=[False, False, True]); eid = int(cand.entity_id.iloc[0])   # fixed rule, see stats["example_customer"]
    c = t[t.entity_id.eq(eid)]; f0 = c[LABEL].astype(str).eq("1"); lo, hi = c.day[f0].min() - WINDOW, c.day[f0].max() + WINDOW; total_cards = int(c.card.nunique()); c = c[c.day.between(lo, hi)]
    day = c.day.to_numpy(); f = c[LABEL].astype(str).eq("1").to_numpy()
    order = c.card.value_counts().index.tolist(); pos = c.card.map({k: i for i, k in enumerate(order)}).to_numpy(); rng = np.random.default_rng(0); jit = rng.uniform(-.16, .16, len(c))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 2.9), gridspec_kw=dict(width_ratios=[2.15, 1], wspace=.42))
    a.scatter(day[~f], (pos + jit)[~f], s=13, color=REAL, alpha=.7, linewidths=0, label="normal transaction")
    a.scatter(day[f], (pos + jit)[f], s=40, marker="X", color=FRAUD, edgecolors="white", linewidths=.5, zorder=3, label="fraud transaction")
    a.set_yticks(range(len(order))); a.set_yticklabels([f"card {i + 1}" for i in range(len(order))]); a.set_ylim(len(order) - .5, -.5); a.set_xlabel("days since the customer's first transaction in 2013")
    a.set_title(f"(a) One customer: {total_cards} cards, {int(f.sum())} fraud transactions, all on one card"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.26), ncol=2); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True)
    vals = [stats["real"]["one_card"], stats["real"]["same_place"]]; labs = ["fraud customers whose fraud\nis on a single card", "card-present fraud at the same\nplace as the previous fraud"]
    b.barh([0, 1], vals, height=.5, color=REAL); b.set_yticks([0, 1]); b.set_yticklabels(labs); b.set_ylim(1.6, -.6); b.set_xlim(0, 1.18); b.set_xticks([0, .5, 1]); b.set_xticklabels(["0%", "50%", "100%"])
    for i, v in enumerate(vals):
        b.text(v + .02, i, f"{100 * v:.1f}%", va="center", fontweight="bold")
    b.set_title("(b) All train customers"); b.grid(axis="x", color=GRID, lw=.6); b.set_axisbelow(True)
    stats["example_customer"] = dict(entity_id=eid, cards=total_cards, cards_in_window=len(order), transactions_in_window=int(len(c)), frauds=int(f.sum()), rule="train customer with >= 3 cards and fraud on exactly one card whose fraud falls on the most distinct days (ties: most fraud rows, then smallest id)"); save(fig, "data_property")


def fig_structure(stats):
    fig, ax = plt.subplots(1, 3, figsize=(11.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1], wspace=.3)); x = np.arange(1, MAXC + 1); w = .27
    for a, (name, before, after), tag in zip(ax[:2], BACKBONES, "ab"):
        for k, (key, col, lab) in enumerate([("real", REAL, "real"), (before, BEFORE, "generated, without the fraud–card layer"), (after, AFTER, "generated, with the fraud–card layer")]):
            a.bar(x + (k - 1) * w, stats[key]["dist"], width=w - .03, color=col, label=lab)
        a.set_xticks(x); a.set_xticklabels([str(i) for i in x[:-1]] + [f"{MAXC}+"]); a.set_xlabel("cards per customer"); a.set_ylim(0, .62); a.set_yticks([0, .2, .4, .6]); a.set_yticklabels(["0%", "20%", "40%", "60%"])
        a.set_title(f"({tag}) {name}"); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
        a.text(.98, .96, "mean cards per customer\n" + f"real {stats['real']['cards']:.2f}   without {stats[before]['cards']:.2f}   with {stats[after]['cards']:.2f}", transform=a.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
    ax[0].set_ylabel("share of customers"); ax[0].legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -.2)); c = ax[2]; g = np.arange(2); bw = .34
    for k, (idx, col, lab) in enumerate([(1, BEFORE, "without"), (2, AFTER, "with")]):
        v = [stats[b[idx]]["one_card"] for b in BACKBONES]; c.bar(g + (k - .5) * bw, v, width=bw - .03, color=col, label=lab)
        for gi, vi in zip(g, v):
            c.text(gi + (k - .5) * bw, vi + .02, f"{vi:.3f}".lstrip("0") if vi < 1 else "1.000", ha="center", fontsize=8.5)
    r = stats["real"]["one_card"]; c.axhline(r, color=REAL, ls="--", lw=1.2); c.text(-.52, r - .075, f"real {r:.3f}".replace("0.", "."), ha="left", color=INK2, fontsize=8.5)
    c.set_xticks(g); c.set_xticklabels(["TabularARGN-\nbased", "REaLTabFormer"]); c.set_ylim(0, 1.22); c.set_yticks([0, .5, 1]); c.set_xlim(-.55, 1.55)
    c.set_title("(c) Fraud on a single card\n(share of fraud customers)"); c.grid(axis="y", color=GRID, lw=.6); c.set_axisbelow(True)
    save(fig, "structure")


def fig_detection(stats, t):
    metrics = [("v2_auprc", "AUPRC", "(a) Fraud detection, AUPRC"), ("v2_caught_card_present", "Recall@1%", "(b) Card-present fraud, Recall@1%")]; run = t.groupby(["arm", "fit_seed"])[[m[0] for m in metrics]].mean()
    real = json.loads((REPORTS / "UTILITY_REAL.json").read_text()); stats["detection"] = {}; stats["real_train_detector"] = real
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw=dict(wspace=.28)); bw = .34
    for a, (m, ylab, title) in zip(ax, metrics):
        for gi, (name, before, after) in enumerate(BACKBONES):
            rb, ra = run.loc[before][m], run.loc[after][m]
            for k, (r, col, arm) in enumerate([(rb, BEFORE, before), (ra, AFTER, after)]):
                xc = gi + (k - .5) * bw; mean = float(r.mean()); sd = float(r.std(ddof=1)) if len(r) > 1 else 0.
                a.scatter([xc] * len(r), r.to_numpy(), s=26, color=col, edgecolors="white", linewidths=.7, zorder=4)
                if len(r) >= RUNS:
                    a.bar(xc, mean, width=bw - .03, color=col, alpha=.45, label=("without" if k == 0 else "with") if gi == 0 else None); a.errorbar(xc, mean, yerr=sd, color=INK, lw=1.1, capsize=3, zorder=3)
                    a.text(xc, .015, f"{mean:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
                else:
                    a.text(xc, .015, f"{len(r)} of {RUNS}\nruns done", ha="center", va="bottom", fontsize=8, color=INK2)
                stats["detection"][f"{arm}:{m}"] = dict(runs={int(f): float(v) for f, v in r.items()}, mean=mean, std=sd)
            for f in rb.index.intersection(ra.index):
                a.plot([gi - .5 * bw, gi + .5 * bw], [rb[f], ra[f]], color=INK2, lw=.8, zorder=2)
        key = [k for k in real if k.replace("real_", "") == m or k == m]; rv = float(real[key[0]]) if key else None
        if rv is not None:
            a.axhline(rv, color=REAL, ls="--", lw=1.2); a.text(1.52, rv + .012, f"trained on real data {rv:.3f}".replace("0.", "."), ha="right", color=INK2, fontsize=8.5)
        a.set_xticks([0, 1]); a.set_xticklabels([b[0] for b in BACKBONES]); a.set_xlim(-.55, 1.55); a.set_ylim(0, .86); a.set_ylabel(ylab); a.set_title(title); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    ax[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -.1), title="fraud–card layer   (bar: mean ± std over training runs, dots: runs, lines: same run)", title_fontsize=8.5); save(fig, "detection")


def main():
    train = pd.read_parquet(ART / "task/prepared/train.parquet", columns=["entity_id", "event_index", "gap", "card", LABEL]); d, cards, one = structure(train)
    t = scores(); stats = dict(real=dict(source="train customers", dist=d, cards=cards, one_card=one, same_place=float(json.loads((ART / "stack/place_state.json").read_text())["r_same"])))
    for _, before, after in BACKBONES:
        stats[before] = arm_structure(before, t); stats[after] = arm_structure(after, t)
    fig_data_property(train, stats); fig_structure(stats); fig_detection(stats, t)
    (REPORTS / "FIGURE_STATS.json").write_text(json.dumps(stats, indent=1, default=lambda o: o.tolist()))
    for k in ("real", "BA", "LfA", "R", "RLf"):
        print(k, "tables", stats[k].get("tables"), "cards", round(stats[k]["cards"], 3), "one card", round(stats[k]["one_card"], 3))


if __name__ == "__main__":
    main()
