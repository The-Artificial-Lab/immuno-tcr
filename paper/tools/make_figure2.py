#!/usr/bin/env python3
"""Figure 2 of the manuscript, drawn from committed vj_perm JSON outputs only.

Dumbbell comparison of seven published models on their own test files:
unperturbed AUROC, mean AUROC after permuting CDR3beta across rows (50 to
10,000 permutations, k = 0 reaching original), V/J-only shuffle (CDR3 intact,
for the two models that take V/J inputs: ERGO-II and NetTCR-2.2), and the
receptor-free baseline learned on each model's training rows (for TEINet, the
epitope-frequency baseline across its positive-only training rows, marked with
a dagger).

Every number plotted is read from paper/tools/data/vj_perm/*.json; nothing is
hardcoded. Complies with figstyle.py.

Usage:
    python paper/tools/make_figure2.py [--out figures/fig2.pdf]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
VJ_DIR = os.path.join(HERE, "data", "vj_perm")


def _load(name: str) -> dict:
    with open(os.path.join(VJ_DIR, name), encoding="utf-8") as fh:
        return json.load(fh)


def _fmt_n(n: int) -> str:
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


def load_rows() -> list[dict]:
    """Load all seven models from vj_perm JSONs and verify k == 0 everywhere."""
    rows: list[dict] = []

    epi = _load("epitcr_500.json")["results"][0]
    assert epi["shuffle_b3"]["n_perm_ge_original"] == 0
    rows.append({
        "label": f"epiTCR ({_fmt_n(epi['shuffle_b3']['n'])})",
        "orig": epi["original"],
        "shuf": epi["shuffle_b3"]["mean"],
        "vj": None,
        "base": epi["epitope_rate_learned_on_train"],
        "freq_base": False,
        "group": 0,
    })

    att = _load("attntap_1000.json")["results"][0]
    assert att["shuffle_cdr3_b"]["n_perm_ge_original"] == 0
    rows.append({
        "label": f"AttnTAP VDJdb ({_fmt_n(att['shuffle_cdr3_b']['n'])})",
        "orig": att["original"],
        "shuf": att["shuffle_cdr3_b"]["mean"],
        "vj": None,
        "base": att["epitope_rate_learned_on_folds_1_4"],
        "freq_base": False,
        "group": 0,
    })

    ergo = _load("ergo2_mcpas_300.json")["results"][0]
    assert ergo["shuffle_cdr3b"]["n_perm_ge_original"] == 0
    assert ergo["shuffle_va_ja_vb_jb"]["n_perm_ge_original"] == 0
    rows.append({
        "label": f"ERGO-II McPAS ({_fmt_n(ergo['shuffle_cdr3b']['n'])})",
        "orig": ergo["original"],
        "shuf": ergo["shuffle_cdr3b"]["mean"],
        "vj": ergo["shuffle_va_ja_vb_jb"]["mean"],
        "base": ergo["epitope_rate_learned_on_train"],
        "freq_base": False,
        "group": 1,
    })

    net_rs = _load("nettcr_100.json")["results"]
    assert all(r["shuffle_b3"]["n_perm_ge_original"] == 0 for r in net_rs)
    assert all(r["shuffle_v_loops_both"]["n_perm_ge_original"] == 0 for r in net_rs)
    k = len(net_rs)
    rows.append({
        "label": f"NetTCR-2.2 ({_fmt_n(net_rs[0]['shuffle_b3']['n'])})",
        "orig": sum(r["original"] for r in net_rs) / k,
        "shuf": sum(r["shuffle_b3"]["mean"] for r in net_rs) / k,
        "vj": sum(r["shuffle_v_loops_both"]["mean"] for r in net_rs) / k,
        "base": sum(r["epitope_rate_learned_on_other_partitions"] for r in net_rs) / k,
        "freq_base": False,
        "group": 1,
    })

    tei_doc = _load("teinet_10000.json")
    tei = tei_doc["results"][0]
    assert tei["shuffle_cdr3_b"]["n_perm_ge_original"] == 0
    rows.append({
        "label": f"TEINet ({_fmt_n(tei['shuffle_cdr3_b']['n'])})",
        "orig": tei["original"],
        "shuf": tei["shuffle_cdr3_b"]["mean"],
        "vj": None,
        "base": tei_doc["epitope_frequency_baseline"],
        "freq_base": True,
        "group": 1,
    })

    pan = _load("panpep_merged_240.json")
    assert pan["shuffle_cdr3"]["n_perm_ge_original"] == 0
    rows.append({
        "label": f"PanPep ({_fmt_n(pan['shuffle_cdr3']['n'])})",
        "orig": pan["original_mean"],
        "shuf": pan["shuffle_cdr3"]["mean"],
        "vj": None,
        "base": pan["epitope_rate_learned_on_train"],
        "freq_base": False,
        "group": 2,
    })

    dlp = _load("dlptcr_50.json")["results"][0]
    assert dlp["shuffle_cdr3_b"]["n_perm_ge_original"] == 0
    rows.append({
        "label": f"DLpTCR TRB ({_fmt_n(dlp['shuffle_cdr3_b']['n'])})",
        "orig": dlp["original"],
        "shuf": dlp["shuffle_cdr3_b"]["mean"],
        "vj": None,
        "base": dlp["epitope_rate_learned_on_train"],
        "freq_base": False,
        "group": 2,
    })

    return rows


def draw(ax, rows: list[dict]) -> None:
    """Plot top-to-bottom dumbbell rows with chance reference and V/J highlight."""
    n_rows = len(rows)
    ys = list(range(n_rows - 1, -1, -1))

    ax.axvline(0.50, color=fs.RULE_SOLID, lw=0.8, ls=(0, (4, 3)), zorder=1)
    fs.eyebrow(ax, 0.508, n_rows - 0.52, "chance", ha="left", va="bottom")

    for i in range(1, n_rows):
        if rows[i]["group"] != rows[i - 1]["group"]:
            ax.axhline((ys[i - 1] + ys[i]) / 2.0, color=fs.RULE,
                       lw=0.6, ls=(0, (2, 2)), zorder=1)

    for y, r in zip(ys, rows):
        ax.axhline(y, color=fs.RULE, lw=0.35, zorder=0)
        ax.plot([r["shuf"], r["orig"]], [y, y], color=fs.MUTED,
                lw=1.35, solid_capstyle="round", zorder=2)
        if r["vj"] is not None:
            ax.plot([r["vj"], r["shuf"]], [y, y], color=fs.ACCENT,
                    lw=1.35, solid_capstyle="round", zorder=2)
        ax.plot(r["base"], y, marker="|", ms=8.2, mew=1.35,
                color=fs.MUTED, ls="none", zorder=3)
        if r["freq_base"]:
            ax.text(r["base"] + 0.010, y + 0.14, r"$\dagger$",
                    fontsize=5.4, color=fs.MUTED, va="bottom", ha="left")
        ax.plot(r["shuf"], y, marker="o", ms=4.5, mew=0.95,
                mfc=fs.PAPER, mec=fs.INK, ls="none", zorder=4)
        if r["vj"] is not None:
            ax.plot(r["vj"], y, marker="^", ms=4.7, mew=0.7,
                    mfc=fs.ACCENT, mec=fs.ACCENT, ls="none", zorder=5)
        ax.plot(r["orig"], y, marker="o", ms=4.5, mew=0.7,
                mfc=fs.INK, mec=fs.INK, ls="none", zorder=6)

    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=5.6, color=fs.INK)
    ax.set_ylim(-0.65, n_rows - 0.10)
    ax.set_xlim(0.34, 1.03)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="x", labelsize=6.0)
    ax.set_xlabel("AUROC on model's own test file", fontsize=fs.T_AXIS - 0.4)

    handles = [
        Line2D([], [], marker="o", ls="none", ms=4.4, mew=0.7,
               mfc=fs.INK, mec=fs.INK, label="Original"),
        Line2D([], [], marker="o", ls="none", ms=4.4, mew=0.95,
               mfc=fs.PAPER, mec=fs.INK, label=r"CDR3$\beta$ shuffled"),
        Line2D([], [], marker="^", ls="none", ms=4.5, mew=0.7,
               mfc=fs.ACCENT, mec=fs.ACCENT, label=r"V/J-only shuffled"),
        Line2D([], [], marker="|", ls="none", ms=7.2, mew=1.35,
               color=fs.MUTED, label="Receptor-free baseline"),
    ]
    lg = ax.legend(handles=handles, fontsize=5.2, ncol=2,
                   loc="lower left", bbox_to_anchor=(-0.02, 1.01),
                   frameon=False, borderpad=0.1, handletextpad=0.35,
                   columnspacing=0.9, labelspacing=0.3)
    for t in lg.get_texts():
        t.set_color(fs.MUTED)
    fs.despine(ax)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "fig2.pdf"))
    ap.add_argument("--width", type=float, default=3.35)
    ap.add_argument("--height", type=float, default=2.05)
    a = ap.parse_args()

    fs.apply()
    rows = load_rows()
    fig, ax = plt.subplots(figsize=(a.width, a.height))
    draw(ax, rows)
    fig.subplots_adjust(left=0.33, right=0.97, top=0.79, bottom=0.20)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, bbox_inches=None,
                metadata={"CreationDate": None, "Producer": "", "Creator": ""})
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200,
                metadata={"Software": ""})
    print(f"written: {a.out}  ({a.width}x{a.height} in; {len(rows)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
