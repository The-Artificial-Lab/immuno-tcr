#!/usr/bin/env python3
"""Figures for the paper. Built from scratch, following FIGURE_STANDARD.md.

Usage:
    python paper/tools/make_figures_v3.py [--only 1] [--outdir ...]
    python paper/tools/check_figures.py           # acceptance tests

The MESSAGE of each figure is the first line of its docstring (R1: message
first, design follows). No figure carries a title inside it (R12) -- the
title lives in the LaTeX caption.

Data comes from `paper/tools/data/*.json`: the --json output of the audit
scripts.

Figures are written to `<repo root>/figures` by default; use --outdir to
send them somewhere else (for example an Overleaf figures folder, which is
not part of this repository).
"""
from __future__ import annotations
import argparse, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "paper", "tools", "data")
OUTDIR = os.path.join(ROOT, "figures")
fs.apply()

ORDER = [("epitcr/train.csv", "epiTCR train"), ("epitcr/test01.csv", "epiTCR test01"),
         ("held_out_v1.csv", "held_out_v1"), ("drost/processed_data/mutation.csv", "Drost mut."),
         ("drost/processed_data/mutation-mouse.csv", "Drost mut-mouse"),
         ("teinet/test.csv", "TEINet test"),
         ("nettcr22/IMMREP_train_all_peptides.csv", "NetTCR-2.2 train"),
         ("nettcr22/IMMREP_test_all_peptides.csv", "NetTCR-2.2 test"),
         ("nettcr22/all_peptides_redundancy_reduced.csv", "NetTCR-2.2 r-r"),
         ("nettcr/train_beta_90.csv", "NetTCR-2.0 b90"),
         ("nettcr21/train.csv", "NetTCR-2.1 train"),
         ("immrep23_benchmark.csv", "ImmRep23"), ("panpep/Example_majority.csv", "PanPep")]
# No `naming` column: it is unmeasurable in all 13 datasets (R8, a mark that
# carries nothing gets removed)
CH = [("v_gene annotated", "v gene"), ("j_gene annotated", "j gene"),
      ("hla annotated", "HLA"), ("source positive rate", "source"),
      ("epitope positive rate", "epitope"), ("TCR repeat count", "TCR rep."),
      ("len(CDR3b) [control]", "len")]


def load(n):
    return json.load(open(os.path.join(DATA, n), encoding="utf-8"))


def sets():
    by = {r["path"]: r for r in load("leakage_null_bands.json")}
    return [(lab, next(v for k, v in by.items() if k.endswith(f)))
            for f, lab in ORDER
            if any(k.endswith(f) for k in by)]


def save(fig, outdir, stem):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print(f"  {stem}")


# ============================================================== 1
def fig1(outdir):
    """MESSAGE: only 0.75% of what epiTCR reports above chance comes from the receptor."""
    fig, ax = plt.subplots(figsize=(fs.COL1, 1.55))
    ax.axis("off"); ax.set_aspect("equal")
    ax.set_xlim(-1.15, 3.05); ax.set_ylim(-1.38, 1.12)
    share = (0.98 - 0.9764) / (0.98 - 0.5)
    ax.add_patch(plt.Circle((0, 0), 1, facecolor=fs.PAPER2,
                            edgecolor=fs.RULE_SOLID, lw=0.7))
    th = np.linspace(np.pi / 2, np.pi / 2 - share * 2 * np.pi, 24)
    ax.fill([0, *np.cos(th)], [0, *np.sin(th)], color=fs.ACCENT,
            edgecolor=fs.ACCENT, lw=0.9, zorder=3)
    ax.annotate("the receptor: 0.75%", xy=(0.02, 0.86), xytext=(1.30, 0.70),
                fontsize=fs.T_SUB, color=fs.ACCENT, fontweight="bold",
                va="center", ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.ACCENT,
                                shrinkA=0, shrinkB=3))
    ax.annotate("obtainable with no\nreceptor at all: 99.25%",
                xy=(0.70, -0.42), xytext=(1.30, -0.46),
                fontsize=fs.T_SUB, color=fs.MUTED, va="center", ha="left",
                linespacing=1.3,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.RULE_SOLID,
                                shrinkA=0, shrinkB=3))
    ax.text(0, -1.22, "epiTCR's edge over chance", ha="center", va="center",
            fontsize=fs.T_SUB, color=fs.SOFT)
    save(fig, outdir, "fig1_receptor_share")


# ============================================================== 2
def fig2(outdir):
    """MESSAGE: every dataset leaks through a metadata channel, but each through a different one."""
    rows = sets()
    fig, ax = plt.subplots(figsize=(fs.COL2, 2.85))
    ax.axis("off")
    ax.set_xlim(-0.75, len(CH) - 0.25); ax.set_ylim(len(rows) + 1.15, -1.35)
    for j, (_k, short) in enumerate(CH):
        ax.text(j, -0.85, short, ha="center", va="bottom",
                fontsize=fs.T_SUB, color=fs.MUTED)          # R6: horizontal
    peak = []
    for i, (lab, rec) in enumerate(rows):
        ax.plot([-0.25, len(CH) - 0.55], [i, i], color=fs.RULE, lw=0.4, zorder=0)
        ax.text(-0.52, i, lab, ha="right", va="center", fontsize=fs.T_SUB,
                color=fs.INK if lab == "held_out_v1" else fs.MUTED,
                fontweight="bold" if lab == "held_out_v1" else "normal")
        best, bj = -1.0, None
        for j, (key, _s) in enumerate(CH):
            c = rec["channels"].get(key)
            if not c or c.get("empirical") is None:
                continue
            if c.get("construction_label"):
                ax.plot(j, i, "o", ms=3.2, mfc=fs.PAPER, mec=fs.RULE_SOLID,
                        mew=0.7, zorder=3)
                continue
            d, nb = abs(c["empirical"] - 0.5), c.get("null_band") or 0.0
            if d <= nb:
                ax.plot(j, i, "o", ms=1.7, color=fs.RULE_SOLID, zorder=3)
                continue
            ms = 2.6 + 8.2 * np.sqrt(min(1.0, d / 0.5))      # R5: area ~ value
            ax.plot(j, i, "o", ms=ms, color=fs.MUTED, alpha=.9, mec="none", zorder=3)
            if c["empirical"] < 0.5:
                ax.plot(j, i, "o", ms=ms * .40, color=fs.PAPER, mec="none", zorder=4)
            if d > best:
                best, bj = d, j
        if bj is not None:
            peak.append((bj, i))
    ax.plot(*zip(*peak), "-", color=fs.ACCENT, lw=1.0, zorder=5,
            solid_joinstyle="round")                          # R3: a single focus
    ax.plot(*zip(*peak), "o", ms=2.0, color=fs.ACCENT, mec="none", zorder=6)
    ax.annotate("the largest channel moves\nfrom dataset to dataset",
                xy=(peak[6][0], peak[6][1] - 0.1), xytext=(1.05, 7.4),
                fontsize=fs.T_SUB, color=fs.ACCENT, va="center", ha="left",
                linespacing=1.3,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.ACCENT,
                                shrinkA=2, shrinkB=3))
    yb = len(rows) + 0.75                                     # legend sits BELOW the rows
    for k, (ms, col, txt) in enumerate([(7.4, fs.MUTED, "exceeds its noise floor"),
                                        (1.7, fs.RULE_SOLID, "inside it")]):
        ax.plot(0.02 + k * 2.75, yb, "o", ms=ms, color=col, alpha=.9, mec="none")
        ax.text(0.26 + k * 2.75, yb, txt, va="center", fontsize=fs.T_SUB,
                color=fs.MUTED)
    ax.plot(4.85, yb, "o", ms=7.4, color=fs.MUTED, alpha=.9, mec="none")
    ax.plot(4.85, yb, "o", ms=3.0, color=fs.PAPER, mec="none")
    ax.text(5.09, yb, "reversed", va="center", fontsize=fs.T_SUB, color=fs.MUTED)
    save(fig, outdir, "fig2_field_map")


# ============================================================== 3
def fig3(outdir):
    """MESSAGE: dropping every single-class epitope does not remove the effect."""
    wo, wm = load("epitcr_withoutmhc_dispersion.json"), load("epitcr_withmhc_dispersion.json")
    fig, axes = plt.subplots(1, 2, figsize=(fs.COL2, 2.15), sharey=True,
                             gridspec_kw={"wspace": 0.05})
    rng = np.random.default_rng(17)
    for ax, (d, rep, sub, L) in zip(axes, [(wo, 0.98, "without MHC · 15 subsets", "a"),
                                           (wm, 0.97, "with MHC · 9 subsets", "b")]):
        ax.axhline(rep, color=fs.INK, lw=0.8, ls=(0, (4, 2)), zorder=2)
        ax.text(1.47, rep + 0.012, f"reported {rep:.2f}", fontsize=fs.T_SUB,
                va="bottom", ha="right", color=fs.INK)
        ax.axhline(0.5, color=fs.RULE_SOLID, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.text(-0.45, 0.512, "chance", fontsize=fs.T_SUB, color=fs.SOFT)
        for x, v, col in ((0, [r["auroc_all"] for r in d["per_test"]], fs.MUTED),
                          (1, [r["auroc_two_class_only"] for r in d["per_test"]], fs.ACCENT)):
            ax.scatter(x + rng.uniform(-.11, .11, len(v)), v, s=7, color=col,
                       alpha=.75, lw=0, zorder=3)
            m = float(np.mean(v))
            ax.hlines(m, x - .32, x + .32, color=col, lw=1.5, zorder=4)
            ax.text(x, m - 0.038, f"{m:.4f}", ha="center", va="top",
                    fontsize=7.4, fontweight="bold", color=col, zorder=5)
        ax.set_xticks([0, 1]); ax.set_xlim(-0.52, 1.52); ax.set_ylim(0.44, 1.03)
        ax.set_xticklabels(["all rows", "two-class epitopes only"],
                           fontsize=fs.T_SUB)
        ax.text(1, 0.452, f"{d['mean_two_class_row_share']:.0%} of rows kept",
                ha="center", fontsize=fs.T_SUB, color=fs.SOFT)
        ax.text(0.5, 1.012, sub, transform=ax.transAxes, ha="center",
                fontsize=fs.T_SUB, color=fs.SOFT)
        fs.despine(ax); fs.panel(ax, L, dx=-0.095 if L == "a" else -0.03, dy=1.05)
    axes[0].set_ylabel("AUROC without reading the CDR3β", fontsize=fs.T_AXIS)
    save(fig, outdir, "fig3_two_class_control")


# ============================================================== 4
def fig4(outdir):
    """MESSAGE: performance is unmeasurable for 81 of every 100 people in Turkey; three alleles bring it to 56."""
    fig, ax = plt.subplots(figsize=(fs.COL2, 1.85))
    ax.axis("off"); ax.set_aspect("equal")
    ax.set_xlim(-0.8, 45.0); ax.set_ylim(12.6, -4.9)

    def grid(ox, dim, cap):
        for i in range(100):
            r, c = divmod(i, 20)
            x, y = ox + c * 0.95, r * 2.0
            col = fs.ACCENT if i < dim else fs.PAPER2
            ax.add_patch(plt.Circle((x, y), 0.29, color=col, lw=0))
            ax.add_patch(plt.Rectangle((x - 0.29, y + 0.42), 0.58, 0.92,
                                       color=col, lw=0))
        ax.text(ox - 0.35, -3.3, str(dim), fontsize=13.5, fontweight="bold",
                color=fs.ACCENT, va="baseline", ha="left")
        ax.text(ox + 3.35, -3.3, "in 100", fontsize=fs.T_SUB, color=fs.SOFT,
                va="baseline", ha="left")
        ax.text(ox - 0.35, -1.55, cap, fontsize=fs.T_SUB, color=fs.MUTED,
                va="baseline", ha="left")
    grid(0, 81, "performance cannot be checked")
    grid(24, 56, "after data for three alleles")
    ax.annotate("", xy=(23.1, 5.0), xytext=(19.9, 5.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=fs.MUTED,
                                mutation_scale=7))
    ax.text(21.5, 3.3, "+3", ha="center", fontsize=fs.T_SUB, color=fs.SOFT)
    save(fig, outdir, "fig4_population")


# ============================================================== 5
def fig5(outdir):
    """MESSAGE: one fixed cut-off cannot serve a 300-fold range of dataset sizes."""
    rows = sorted(sets(), key=lambda r: r[1]["n_rows"])
    n = [r[1]["n_rows"] for r in rows]
    band = [max(c["null_band"] for c in r[1]["channels"].values()
                if c.get("null_band") is not None) for r in rows]
    fig, ax = plt.subplots(figsize=(fs.COL1, 1.95))
    x = np.arange(len(rows))
    ax.bar(x, band, width=0.66, lw=0,
           color=[fs.ACCENT if v > 0.05 else fs.MUTED for v in band])
    ax.axhline(0.05, color=fs.INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax.text(len(rows) - 0.5, 0.0545, "one fixed cut-off", ha="right",
            fontsize=fs.T_SUB, color=fs.INK)
    ax.annotate("floor above the cut-off:\nchance called leakage",
                xy=(0.55, 0.075), xytext=(1.9, 0.103), fontsize=fs.T_SUB,
                color=fs.ACCENT, va="center", ha="left", linespacing=1.3,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.ACCENT,
                                shrinkA=2, shrinkB=3))
    ax.annotate("floor far below it:\nreal channels missed",
                xy=(10.0, 0.0135), xytext=(5.4, 0.036), fontsize=fs.T_SUB,
                color=fs.MUTED, va="center", ha="left", linespacing=1.3,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.RULE_SOLID,
                                shrinkA=2, shrinkB=3))
    ax.set_xticks([0, len(rows) - 1])
    ax.set_xticklabels([f"{n[0]:,}", f"{n[-1]:,}"], fontsize=fs.T_SUB)
    ax.set_xlabel("13 datasets, ordered by size (rows)", fontsize=fs.T_AXIS)
    ax.set_ylabel("own noise floor", fontsize=fs.T_AXIS)
    ax.set_ylim(0, 0.128); ax.set_xlim(-0.8, len(rows) - 0.2)
    fs.despine(ax)
    save(fig, outdir, "fig5_fixed_cutoff")


# ============================================================== 6
def fig6(outdir):
    """MESSAGE: plugging one shortcut channel opened the next one."""
    fig, ax = plt.subplots(figsize=(fs.COL2, 1.45))
    ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(-14, 27)

    def vessel(ox, a, b, cap):
        ax.add_patch(plt.Rectangle((ox, 6), 23, 14, facecolor=fs.PAPER2,
                                   edgecolor=fs.RULE_SOLID, lw=0.8))
        for hx, st in ((ox + 5.5, a), (ox + 17.5, b)):
            leak = st == "leak"
            ax.add_patch(plt.Circle((hx, 6), 1.15,
                facecolor=fs.MUTED if st == "plug" else fs.PAPER,
                edgecolor=fs.ACCENT if leak else fs.RULE_SOLID, lw=1.0))
            if leak:
                ax.add_patch(plt.Polygon([(hx - .7, 5.1), (hx + .7, 5.1),
                                          (hx + .32, -4.6), (hx - .32, -4.6)],
                                         color=fs.ACCENT, lw=0))
                ax.add_patch(plt.Circle((hx, -6.6), 0.7, color=fs.ACCENT, lw=0))
        ax.text(ox + 11.5, 22.5, cap, ha="center", fontsize=fs.T_SUB,
                color=fs.MUTED)
    vessel(3, "leak", "shut", "background negatives")
    vessel(38.5, "plug", "shut", "the recommended fix")
    vessel(74, "plug", "leak", "and the next channel")
    for x0 in (27.5, 63):
        ax.annotate("", xy=(x0 + 7.5, 13), xytext=(x0, 13),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=fs.MUTED,
                                    mutation_scale=7))
    ax.text(8.5, -10.5, "CDR3β", fontsize=fs.T_SUB, color=fs.ACCENT, ha="center")
    ax.text(91.5, -10.5, "epitope", fontsize=fs.T_SUB, color=fs.ACCENT, ha="center")
    save(fig, outdir, "fig6_cascade")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", choices=sorted(FIGS))
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args()
    for k in (a.only or sorted(FIGS)):
        FIGS[k](a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
