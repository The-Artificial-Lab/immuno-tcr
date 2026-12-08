"""Style and design contract for printed paper figures.

The palette and the principles are taken from the cathrynlavery/diagram-design
(MIT) skill and adapted to a PRINTED journal figure. Four things come from
there:

  1. SEMANTIC ROLES, not hex. Figure code says `ACCENT`, never "#bf4520".
  2. EMPHASIS DISCIPLINE: accent is a focus, not a flag -- one or two places
     per figure. Handing accent to thirty marks destroys the signal. (That
     was exactly the mistake in our first versions: about 30 dots were red
     on the pierced card.)
  3. DELETING IS THE BEST MOVE: every mark must carry its own idea. One that
     carries none is removed (example: the `naming` column, unmeasurable in
     every dataset, was dropped).
  4. CONTRAST CONTRACT: 4.5:1 for text, 3:1 for load-bearing marks.

Adaptation to print: white ground (journals print on white), DejaVu type
(embedded in matplotlib), sizes in points. Geist/Instrument Serif are not
used here.
"""
from __future__ import annotations
import matplotlib as mpl

COL1, COL2 = 3.5, 7.16          # IEEE single / double column, inches

# --- semantic roles (diagram-design light skin, adapted for print) ---
PAPER      = "#ffffff"
PAPER2     = "#f0f0f1"
INK        = "#2d3142"          # jet-black, slightly blue -- prints better than pure black
MUTED      = "#4f5d75"          # blue-slate
SOFT       = "#5a6580"
RULE       = "#d9dade"
RULE_SOLID = "#bfc0c0"          # silver
ACCENT     = "#bf4520"          # burnt-tangerine -- FOCUS ONLY
ACCENT_TINT= "#f2ded7"
LINK       = "#2e5aa8"

# --- typographic ramp (points) ---
T_NODE, T_SUB, T_EYEBROW, T_AXIS = 8.0, 6.6, 6.2, 7.0


def apply():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": T_NODE, "axes.labelsize": T_AXIS, "axes.titlesize": T_NODE,
        "xtick.labelsize": T_SUB, "ytick.labelsize": T_SUB, "legend.fontsize": T_SUB,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": RULE_SOLID, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "grid.color": RULE, "grid.linewidth": 0.4,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER, "savefig.dpi": 600,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def panel(ax, letter, dx=-0.05, dy=1.03):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left", color=INK)


def eyebrow(ax, x, y, text, **kw):
    """Tracked uppercase micro-label (the eyebrow role)."""
    ax.text(x, y, text.upper(), fontsize=T_EYEBROW, color=SOFT,
            fontfamily="DejaVu Sans", **kw)


def despine(ax, keep=("left", "bottom")):
    for n, sp in ax.spines.items():
        sp.set_visible(n in keep)
