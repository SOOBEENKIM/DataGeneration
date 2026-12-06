"""Architecture figure of the adopted model on the task table with card and place (arm LfA of card_place_v1): no data is read.

(a) how one transaction row of one customer is generated (frozen TabularARGN backbone, the modules of the base model, the fraud-card layer)
(b) the fraud-card layer itself, as benchmarks/argn_place_state.py implements it with parts ("fraud", "card")
    python -I study1_state_first/scripts/card_place_figure.py        # writes card_place_v1/figures/architecture.{pdf,svg,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "card_place_v1/figures"
GRAY, BLUE, ORANGE, WHITE = ("#ECECEC", "#6B6B6B"), ("#DCE9F7", "#3B6EA8"), ("#FCE4CC", "#D9730D"), ("#FFFFFF", "#333333")
RED, INK, FS = "#C0392B", "#111111", 6.1
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "svg.fonttype": "none"})


def box(ax, x0, y0, x1, y1, text="", c=WHITE, fs=FS, bold=False, r=0.8, lw=0.8, ls="-", z=2, color=INK):
    ax.add_patch(FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, boxstyle=f"round,pad={r}", fc=c[0], ec=c[1], lw=lw, ls=ls, zorder=z))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", zorder=z + 1, color=color, linespacing=1.2)


def arrow(ax, p, q, c="#333333", lw=0.8, style="-|>", ms=6, ls="-", cs="arc3", z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=c, ls=ls, connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))


def note(ax, x, y, text, fs=5.9, **kw):
    ax.text(x, y, text, fontsize=fs, va=kw.pop("va", "center"), ha=kw.pop("ha", "left"), color=kw.pop("color", "#444444"), linespacing=1.2, **kw)


def panel_a(ax):
    ax.text(0, 147.5, "(a) Generating transaction $t$ of one customer", fontsize=8, fontweight="bold", va="center")
    for x, (c, name) in zip((82, 107, 147), ((GRAY, "frozen backbone"), (BLUE, "modules of the base model"), (ORANGE, "proposed layer"))):
        box(ax, x, 146, x + 4, 149, c=c, r=0.4); note(ax, x + 5.2, 147.5, name, color=INK)
    cx = [30 + 18.5 * (i + 0.5) for i in range(8)]
    # backbone
    box(ax, 0, 137.3, 27, 142.3, "customer context", GRAY); box(ax, 0, 130.7, 27, 135.7, "transactions $1,\\ldots,t-1$", GRAY)
    box(ax, 30, 131, 178, 142, "TabularARGN backbone (frozen):  context processor  +  history encoder (LSTM)  $\\rightarrow$  $[\\,c_{ctx},\\ h_{t-1}\\,]$", GRAY, fs=6.8)
    arrow(ax, (27, 139.8), (30, 139.8)); arrow(ax, (27, 133.2), (30, 133.2))
    # heads
    note(ax, 28, 122.5, "output heads\n(routed by $y_t$)", ha="right")
    box(ax, cx[0] - 8.5, 118, cx[0] + 8.5, 127, "head", GRAY)
    for x in cx[1:]:
        box(ax, x - 8.5, 122.7, x + 8.5, 127, "normal head", GRAY, fs=5.9, r=0.5); box(ax, x - 8.5, 118, x + 8.5, 122.3, "fraud head", BLUE, fs=5.9, r=0.5)
    # modules
    note(ax, 28, 108.5, "modules: replace or\nreweight a head output", ha="right")
    mods = [(cx[0] - 8.5, cx[0] + 8.5, "state-first\ntransition"), (cx[1] - 8.5, cx[1] + 8.5, "gap tables"), (cx[2] - 8.5, cx[2] + 8.5, "merchant\nmemory, stay"),
            (cx[3] - 8.5, cx[3] + 8.5, "amount\nstage"), (cx[4] - 8.5, cx[5] + 8.5, "merchant attributes")]
    for x0, x1, text in mods:
        box(ax, x0, 103, x1, 114, text, BLUE)
    box(ax, cx[6] - 8.5, 103, cx[7] + 8.5, 114, "fraud–card layer\n(detail in b)", ORANGE, fs=7.0, bold=True, lw=1.4)
    # generated values
    note(ax, 28, 94.5, "generated row $t$\n(in order 1 to 8)", ha="right")
    names = ["fraud label", "gap", "merchant", "amount", "category", "channel", "card", "place"]; syms = ["y_t", "\\Delta_t", "m_t", "a_t", "k_t", "u_t", "c_t", "z_t"]
    for i, x in enumerate(cx):
        edge = RED if i == 0 else ORANGE[1] if i >= 6 else WHITE[1]
        box(ax, x - 7.3, 91, x + 7.3, 98, f"{names[i]}\n${syms[i]}$", r=1.6, c=("#FFFFFF", edge), lw=0.8 if edge == WHITE[1] else 1.1)
        note(ax, x - 6.4, 100.3, str(i + 1), fs=5.6, ha="center", fontweight="bold")
        arrow(ax, (x, 131), (x, 127)); arrow(ax, (x, 118), (x, 114)); arrow(ax, (x, 103), (x, 98))
    # memory
    note(ax, 28, 82.5, "per-customer memory\n(with the recurrent state)", ha="right")
    box(ax, cx[0] - 8.5, 79, cx[1] + 8.5, 86, "fraud-run state", BLUE); box(ax, cx[2] - 8.5, 79, cx[2] + 8.5, 86, "merchants\nused", BLUE)
    box(ax, cx[6] - 8.5, 79, cx[7] + 8.5, 86, "card usage $n$,  fraud card $c^{*}$,\nlast fraud place $z^{*}$", ORANGE, lw=1.4)
    for x, c in ((cx[0] + 8.0, BLUE[1]), (cx[1] - 8.0, BLUE[1]), (cx[2] + 8.0, BLUE[1]), ((cx[6] + cx[7]) / 2, ORANGE[1])):
        arrow(ax, (x, 86), (x, 103), c=c, style="<|-|>", ms=5, lw=0.9)


def panel_b(ax):
    box(ax, 0, 0, 180, 73, c=("#FFFAF4", ORANGE[1]), ls=(0, (4, 2)), lw=1.0, z=0, r=1.2)
    ax.text(2.5, 69, "(b) Fraud–card layer", fontsize=8, fontweight="bold", va="center")
    # data property
    note(ax, 3, 61.5, "Data property", fs=6.6, fontweight="bold", color=INK)
    for name, y in (("card 1", 53), ("card 2", 46), ("card 3", 39)):
        note(ax, 3, y, name); ax.plot([12.5, 39], [y, y], color="#BBBBBB", lw=0.6, zorder=1)
    for y, xs in ((53, (14, 17.5, 20, 24.5, 30.5, 35, 37.5)), (46, (15.5, 19, 22.5, 36.5)), (39, (16.5, 21.5, 25.5, 29, 33.5, 38))):
        ax.scatter(xs, [y] * len(xs), s=9, color="#8A8A8A", zorder=3, linewidths=0)
    ax.scatter((26.5, 28.5, 31, 33), [46] * 4, s=16, color=RED, marker="X", zorder=4, linewidths=0)
    arrow(ax, (12.5, 34.5), (39, 34.5), lw=0.6, ms=5); note(ax, 39, 32.3, "time", ha="right", fs=5.6)
    ax.scatter([4.5], [28], s=9, color="#8A8A8A", linewidths=0); note(ax, 6.2, 28, "normal"); ax.scatter([18.5], [28], s=16, color=RED, marker="X", linewidths=0); note(ax, 20.2, 28, "fraud")
    note(ax, 3, 15, "A customer's fraud rows stay\non one of the customer's cards;\ncard-present fraud happens\naway from where the owner is.", color=INK)
    ax.plot([42, 42], [4, 64], color=ORANGE[1], lw=0.5, ls=(0, (2, 2)))
    # inputs
    box(ax, 44, 48, 64, 55, "head output\n(card, place)", GRAY, fs=5.9)
    box(ax, 44, 38.5, 64, 45.5, "fraud label $y_t$\n(generated first)", ("#FFFFFF", RED), r=1.6, lw=1.1, fs=5.9)
    box(ax, 44, 26, 64, 34, "memory\n$n$,  $c^{*}$,  $z^{*}$", ORANGE, lw=1.2)
    # the layer: rows = label, columns = card / place
    X0, X1, X2, X3, YH, Y1, Y2, Y3 = 67, 80, 114, 148, 64, 56, 42, 23
    box(ax, X1, Y1, X2, YH, "card $c_t$", WHITE, fs=6.8, bold=True, r=0.5); box(ax, X2, Y1, X3, YH, "place $z_t$", WHITE, fs=6.8, bold=True, r=0.5)
    box(ax, X0, Y2, X1, Y1, "normal row\n$y_t=0$", WHITE, r=0.5, fs=5.9); box(ax, X0, Y3, X1, Y2, "fraud row\n$y_t=1$", ("#FBE9E7", RED), r=0.5, bold=True, color=RED, fs=5.9)
    box(ax, X1, Y2, X2, Y1, "new card with prob. $\\nu$,\nelse a card used before:\n$p(c)\\ \\propto\\ n_c^{\\,\\alpha}$", WHITE, r=0.5)
    box(ax, X2, Y2, X3, Y1, "head output\n(online channel $u_t$:  ONLINE)", GRAY, r=0.5)
    box(ax, X1, Y3, X2, Y2, "the customer's fraud card\n$c_t = c^{*}$\nfirst fraud:  $c^{*}$ drawn $\\propto\\ n_c^{\\,\\alpha}$", ORANGE, r=0.5, lw=1.2)
    box(ax, X2, Y3, X3, Y2, "card-present:  previous fraud\nplace $z^{*}$ with prob. $r$,\nelse  $z_t\\sim\\pi_F$", ORANGE, r=0.5, lw=1.2)
    arrow(ax, (64, 51.5), (X0, 51.5)); arrow(ax, (64, 42), (X0, 42), c=RED, lw=1.1); arrow(ax, (64, 30), (X0, 30), c=ORANGE[1])
    # outputs and the memory update
    box(ax, 90, 13, 104, 19, "card $c_t$", ("#FFFFFF", ORANGE[1]), r=1.6, lw=1.1); box(ax, 124, 13, 138, 19, "place $z_t$", ("#FFFFFF", ORANGE[1]), r=1.6, lw=1.1)
    arrow(ax, (97, Y3), (97, 19)); arrow(ax, (131, Y3), (131, 19)); arrow(ax, (97, 13), (97, 10)); arrow(ax, (131, 13), (131, 10))
    box(ax, 72, 2, 148, 10, "memory update      normal row:  $n_{c_t}\\leftarrow n_{c_t}+1$\nfraud row:  $c^{*}\\leftarrow c_t$  (first fraud),    $z^{*}\\leftarrow z_t$  (card-present)", ORANGE, fs=5.9)
    arrow(ax, (72, 6), (54, 26), c=ORANGE[1], cs="arc3,rad=-0.25"); note(ax, 54, 10.5, "to row $t+1$", fs=5.6, color=ORANGE[1], ha="center")
    # what is estimated
    box(ax, 151, 23, 178.5, 64, c=WHITE, ls=(0, (3, 2)), r=0.8)
    note(ax, 164.75, 59, "estimated on\ntraining customers", ha="center", fontweight="bold", color=INK)
    for y, s, d in ((51, "\\nu", "new-card rate"), (45.5, "\\alpha", "usage exponent"), (40, "r", "same-place rate"), (34.5, "\\pi_F", "fraud places")):
        note(ax, 153.5, y, f"${s}$", fs=6.6, color=INK); note(ax, 158.5, y, d)
    note(ax, 164.75, 27.5, "backbone weights\nunchanged", fs=5.6, ha="center")


def main():
    fig = plt.figure(figsize=(7.2, 6.1)); ax = fig.add_axes([0.005, 0.005, 0.99, 0.99]); ax.set_xlim(-1, 181); ax.set_ylim(-1, 151.5); ax.set_aspect("equal"); ax.axis("off")
    panel_a(ax); panel_b(ax); OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"architecture.{ext}", dpi=300)
    print("written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
