#!/usr/bin/env python3
"""Figure 1 of the manuscript, drawn from the committed derived outputs only.

Panel A -- every measured dataset exceeds its own chance band on at least one
channel, and the channel differs between datasets. One row per dataset, one
mark per channel. The horizontal position is

    |AUROC - 0.5|  minus  that channel's own 200-permutation null band,

so the vertical line at zero is chance *for that channel in that dataset* and
no fixed threshold is implied. Filled marks are AUROC > 0.5, open marks are
AUROC < 0.5 (the inverted direction, which a scan looking only for high values
would miss).

Panel B -- the boundary heuristic on seven public train/test pairs plus
epiTCR's contradicting split: receptor-free learned baseline against the
dispersion (IQR) of the per-epitope positive rate, with marks split by whether
test epitopes were seen in training.

Every number plotted is read from a JSON file in paper/tools/data/; nothing is
hardcoded. Monochrome by construction: channels are distinguished by marker
shape and direction by fill, so the figure survives greyscale printing and
colour blindness.

Usage:
    python paper/tools/make_figure1.py [--out figures/fig1.pdf]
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
DATA = os.path.join(HERE, "data")

# file name in the derived output -> label used in the manuscript
LABELS = {
    "train.csv@321498": "epiTCR train",
    "test01.csv@73501": "epiTCR test01",
    "held_out_v1.csv": "ours: held_out_v1",
    "annotation_balanced_v2.csv": "ours: annotation_balanced_v2",
    "mutation.csv": "Drost 2025 mutation",
    "mutation-mouse.csv": "Drost 2025 mutation-mouse",
    "train.csv@2005": "NetTCR-2.1 train",
    "IMMREP_train_all_peptides.csv": "NetTCR-2.2 IMMREP train",
    "IMMREP_test_all_peptides.csv": "NetTCR-2.2 IMMREP test",
    "all_peptides_redundancy_reduced.csv": "NetTCR-2.2 red.-reduced",
    "train_beta_90.csv": "NetTCR-2.0 train_beta_90",
    "immrep23_benchmark.csv": "ImmRep23",
    "test.csv@1000": "TEINet test",
    "Example_majority.csv": "PanPep example",
    "titan_tcrsplit_fold0_test.csv": "TITAN tcr_split test",
    "titan_strictsplit_fold0_test.csv": "TITAN strict_split test",
    "titan_full_data.csv": "TITAN full data",
    "panpep_majority_train.csv": "PanPep majority train",
    "panpep_majority_test.csv": "PanPep majority test",
    "attntap_vdjdb_test.csv": "AttnTAP VDJdb test",
    "attntap_mcpas_test.csv": "AttnTAP McPAS test",
    "dlptcr_trb_test.csv": "DLpTCR TRB test",
    "dlptcr_tra_test.csv": "DLpTCR TRA test",
}

# English channel keys in paper/tools/data/*.json -> (display label, marker)
CHANNELS = [
    ("annotation presence", "o", ("v_gene annotated", "j_gene annotated",
                                  "hla annotated")),
    ("epitope positive rate", "s", ("epitope positive rate",)),
    ("source positive rate", "^", ("source positive rate",)),
    ("TCR repeat count", "D", ("TCR repeat count",)),
    ("naming format", "p", ("naming format",)),
    (r"len(CDR3$\beta$)", "X", ("len(CDR3b) [control]",)),
]
CHAN_OF = {raw: (name, mk) for name, mk, raws in CHANNELS for raw in raws}


def load_sets() -> list[dict]:
    """Load the 23 measured datasets from the three committed leakage records."""
    files = ["leakage_null_bands.json",
             "external_sets_batch1.json",
             "external_sets_batch2.json"]
    out = []
    for f in files:
        with open(os.path.join(DATA, f), encoding="utf-8") as fh:
            entries = json.load(fh)
        for e in entries:
            base = os.path.basename(e["path"])
            key = base if base in LABELS else f"{base}@{e['n_rows']}"
            if key not in LABELS:
                print(f"UNMAPPED dataset: {key}", file=sys.stderr)
                return []
            label = LABELS[key]
            out.append({"label": label, "channels": e["channels"],
                        "ours": label.startswith("ours:")})
    return out


def panel_a(ax, sets) -> None:
    """Plot per-channel excess over each dataset's 200-permutation null band."""
    def strongest(s):
        return max(abs(c["empirical"] - 0.5) - c["null_band"]
                   for c in s["channels"].values())
    sets = sorted(sets, key=strongest)
    for y, s in enumerate(sets):
        ax.axhline(y, color=fs.RULE, lw=0.4, zorder=0)
        for raw, c in s["channels"].items():
            if raw not in CHAN_OF:
                continue
            _, mk = CHAN_OF[raw]
            x = abs(c["empirical"] - 0.5) - c["null_band"]
            up = c["empirical"] >= 0.5
            col = fs.ACCENT if s["ours"] else fs.INK
            ax.plot(x, y, marker=mk, ms=3.6, mew=0.7,
                    mfc=(col if up else fs.PAPER), mec=col,
                    ls="none", zorder=3)
    ax.axvline(0.0, color=fs.INK, lw=0.8, zorder=2)
    ax.axvspan(-0.12, 0.0, color=fs.PAPER2, zorder=1)
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([s["label"] for s in sets], fontsize=5.1)
    for t, st in zip(ax.get_yticklabels(), sets):
        t.set_color(fs.ACCENT if st["ours"] else fs.MUTED)
    ax.set_ylim(-1.9, len(sets) - 0.2)
    ax.set_xlim(-0.105, 0.52)
    ax.set_xlabel(r"$|\mathrm{AUROC}-0.5|$ minus that channel's own null band",
                  fontsize=fs.T_AXIS - 0.4)
    ax.tick_params(axis="x", labelsize=6)
    ax.text(-0.008, -1.35, "WITHIN\nCHANCE", fontsize=5.0, color=fs.SOFT,
            fontfamily="DejaVu Sans", ha="right", va="center",
            linespacing=1.05)
    ax.set_title("Every dataset file leaks, on a different channel",
                 fontsize=fs.T_NODE - 0.6, loc="left", color=fs.INK, pad=6)
    fs.panel(ax, "A", dx=-0.265, dy=1.015)
    handles = [Line2D([], [], marker=mk, ls="none", ms=3.8, mew=0.7,
                      mfc=fs.INK, mec=fs.INK, label=name)
               for name, mk, _ in CHANNELS]
    handles += [Line2D([], [], marker="o", ls="none", ms=3.8, mew=0.7,
                       mfc=fs.PAPER, mec=fs.INK, label=r"open: AUROC $<0.5$"),
                Line2D([], [], marker="s", ls="none", ms=3.8, mew=0.7,
                       mfc=fs.ACCENT, mec=fs.ACCENT, label="our own data")]
    lg = ax.legend(handles=handles, fontsize=5.2, loc="lower right",
                   frameon=False, borderpad=0.2, handletextpad=0.3,
                   labelspacing=0.32)
    for t in lg.get_texts():
        t.set_color(fs.MUTED)
    fs.despine(ax)


def panel_b(ax) -> None:
    """Plot learned receptor-free AUROC against test per-epitope rate IQR."""
    with open(os.path.join(DATA, "boundary_table.json"), encoding="utf-8") as fh:
        rec = json.load(fh)
    for r in rec["per_pair"]:
        seen = r["epitopes_seen_in_train"] > 0
        ax.plot(r["iqr_per_epitope_rate_test"], r["learned_auroc"],
                marker="o", ms=5.0, mew=0.9,
                mfc=(fs.INK if seen else fs.PAPER), mec=fs.INK, ls="none",
                zorder=3)
    # Counterexample from epiTCR's own split (Table S12, row P4):
    # zero IQR, yet a learned receptor-free baseline of 0.9773
    with open(os.path.join(DATA, "boundary_extension.json"), encoding="utf-8") as fh:
        ext = json.load(fh)
    p4 = next(r for r in ext["per_pair"] if r["id"] == "P4")
    ax.plot(p4["iqr_per_epitope_rate_test"], p4["learned_auroc"], marker="s",
            ms=5.0, mew=0.9, mfc=fs.INK, mec=fs.INK, ls="none", zorder=3)
    ax.annotate("epiTCR (P4)", (p4["iqr_per_epitope_rate_test"] + 0.016,
                                p4["learned_auroc"] - 0.034),
                fontsize=5.6, color=fs.INK)
    ax.axhline(0.5, color=fs.RULE_SOLID, lw=0.8, ls=(0, (4, 3)), zorder=2)
    nudge = {
        ("AttnTAP", "VDJdb"): (0.016, 0.013), ("AttnTAP", "McPAS"): (0.016, 0.013),
        ("TITAN", "tcr_split"): (0.016, -0.034), ("TITAN", "strict_split"): (-0.085, 0.020),
        ("DLpTCR", "TRB"): (0.016, 0.010), ("DLpTCR", "TRA"): (0.016, 0.014),
        ("PanPep", "majority"): (0.016, -0.034),
    }
    for r in rec["per_pair"]:
        dx, dy = nudge[(r["tool"], r["split"])]
        ax.annotate(f"{r['tool']} {r['split']}",
                    (r["iqr_per_epitope_rate_test"] + dx,
                     r["learned_auroc"] + dy), fontsize=5.6, color=fs.INK)
    ax.set_xlim(-0.04, 0.66)
    ax.set_ylim(0.30, 1.14)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("IQR of the per-epitope positive rate (test file)",
                  fontsize=fs.T_AXIS - 0.4)
    ax.set_ylabel("receptor-free learned AUROC", fontsize=fs.T_AXIS - 0.4)
    ax.tick_params(labelsize=6)
    ax.set_title("A heuristic, and its counterexample", fontsize=fs.T_NODE - 0.6,
                 loc="left", color=fs.INK, pad=6)
    fs.panel(ax, "B", dx=-0.135, dy=1.015)
    fs.eyebrow(ax, 0.235, 0.512, "chance", ha="left", va="bottom")
    lg = ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=4.6, mew=0.9, mfc=fs.INK,
               mec=fs.INK, label="test epitopes seen in training"),
        Line2D([], [], marker="o", ls="none", ms=4.6, mew=0.9, mfc=fs.PAPER,
               mec=fs.INK, label="test epitopes unseen"),
        Line2D([], [], marker="s", ls="none", ms=4.6, mew=0.9, mfc=fs.INK,
               mec=fs.INK, label="contradicts the heuristic")],
        fontsize=5.2, loc="upper left", frameon=False,
        borderpad=0.2, handletextpad=0.3, labelspacing=0.32)
    for t in lg.get_texts():
        t.set_color(fs.MUTED)
    fs.despine(ax)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "fig1.pdf"))
    ap.add_argument("--width", type=float, default=fs.COL2)
    ap.add_argument("--height", type=float, default=2.75)
    a = ap.parse_args()

    fs.apply()
    sets = load_sets()
    if not sets:
        return 1
    print(f"{len(sets)} datasets, "
          f"{sum(len(s['channels']) for s in sets)} channel measurements")
    # Check the figure's own claim: every dataset exceeds its own null band on >= 1 channel
    worst = min((max(abs(c["empirical"] - 0.5) - c["null_band"]
                     for c in s["channels"].values()), s["label"])
                for s in sets)
    if worst[0] <= 0:
        print(f"CLAIM BROKEN: {worst[1]} is within its own null band on every "
              f"channel (max excess {worst[0]:+.4f})", file=sys.stderr)
        return 1
    print(f"smallest strongest-channel excess: {worst[0]:+.4f} ({worst[1]})")

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(a.width, a.height),
        gridspec_kw={"width_ratios": [1.50, 1.0], "wspace": 0.34})
    panel_a(axA, sets)
    panel_b(axB)
    fig.subplots_adjust(left=0.195, right=0.975, top=0.905, bottom=0.145)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, bbox_inches=None,
                metadata={"CreationDate": None, "Producer": "", "Creator": ""})
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200,
                metadata={"Software": ""})
    print(f"written: {a.out}  ({a.width}x{a.height} in)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
