"""Basili makale figurleri icin stil ve tasarim sozlesmesi.

Palet ve ilkeler cathrynlavery/diagram-design (MIT) skill'inden alinip
BASILI dergi figurune uyarlandi. Oradan gelen dort sey:

  1. SEMANTIK ROL, hex degil. Figur kodu `ACCENT` der, "#bf4520" demez.
  2. VURGU DISIPLINI: accent odaktir, bayrak degil -- figur basina 1-2 yer.
     Otuz isarete accent vermek sinyali yok eder. (Ilk surumlerimizin hatasi
     tam buydu: delikli kartta ~30 nokta kirmiziydi.)
  3. SILME EN IYI HAMLE: her isaret ayri bir fikir tasimali. Tasimayan
     cikarilir (ornek: hicbir sette olculemeyen `naming` sutunu silindi).
  4. KONTRAST SOZLESMESI: metin 4.5:1, tasiyici isaret 3:1.

Basiliya uyarlama: zemin beyaz (dergi beyaza basar), tipografi DejaVu
(matplotlib'de gomulu), olculer punto. Geist/Instrument Serif burada yok.
"""
from __future__ import annotations
import matplotlib as mpl

COL1, COL2 = 3.5, 7.16          # IEEE tek / cift sutun, inch

# --- semantik roller (diagram-design light skin, basiliya uyarlanmis) ---
PAPER      = "#ffffff"
PAPER2     = "#f0f0f1"
INK        = "#2d3142"          # jet-black, hafif mavi -- saf siyahtan iyi basar
MUTED      = "#4f5d75"          # blue-slate
SOFT       = "#5a6580"
RULE       = "#d9dade"
RULE_SOLID = "#bfc0c0"          # silver
ACCENT     = "#bf4520"          # burnt-tangerine -- SADECE odak
ACCENT_TINT= "#f2ded7"
LINK       = "#2e5aa8"

# --- tipografi rampasi (punto) ---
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
    """Tracked uppercase mikro-etiket (eyebrow rolu)."""
    ax.text(x, y, text.upper(), fontsize=T_EYEBROW, color=SOFT,
            fontfamily="DejaVu Sans", **kw)


def despine(ax, keep=("left", "bottom")):
    for n, sp in ax.spines.items():
        sp.set_visible(n in keep)
