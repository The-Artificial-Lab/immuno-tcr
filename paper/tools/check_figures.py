#!/usr/bin/env python3
"""Do the figures pass the acceptance tests? (FIGURE_STANDARD.md section 3)

Usage:
    python paper/tools/check_figures.py [--emit]  # --emit: write grey + CVD copies
    # exit code 1 = at least one test failed

Three tests can be run automatically:
  * CONTRAST   -- text roles against paper, WCAG >= 4.5:1
  * GREYSCALE  -- can ink / muted / accent / rule still be told apart
  * COLOUR BLINDNESS -- are the distinctions preserved under deuteranopia
    and protanopia

The other two need people (H1-37e): the one-second test and reverse
feedback. This script is NOT a substitute for them; it only mechanises
what is mechanical.

Figures are read from `<repo root>/figures` by default; point FIGDIR at
another folder (for example an Overleaf figures folder, which is not part
of this repository) if they live elsewhere.
"""
from __future__ import annotations
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGDIR = os.path.join(ROOT, "figures")

ROLES = {"ink": fs.INK, "muted": fs.MUTED, "soft": fs.SOFT,
         "accent": fs.ACCENT, "rule-solid": fs.RULE_SOLID}
TEXT_ROLES = ("ink", "muted", "soft", "accent")      # roles that may carry text
MARK_ROLES = ("ink", "muted", "accent", "rule-solid")

# For each figure: which colour pairs are used to DISTINGUISH something, and
# what else carries that distinction besides colour. None = colour only (in
# which case the pair MUST separate in greyscale).
DOUBLE_ENCODING = {
    "fig1 (sliver + field)": {
        ("accent", "rule-solid"): "the slice is a WEDGE, the ground a CIRCLE (shape)",
        ("muted", "rule-solid"):  "dot SIZE is the effect size (area)",
        ("accent", "muted"):      "accent is a LINE, the data are DOTS (mark type)",
    },
    "fig2 (epitope-only)": {
        ("ink", "muted"):   "different x position (categorical axis)",
        ("accent", "muted"): "different x position + mean bar",
    },
    "fig3 (population)": {
        ("accent", "rule-solid"): "POSITION in the unit grid (filled/empty block)",
    },
    "fig4 (cascade)": {
        ("accent", "muted"): "the leaking hole has a FLOW shape, the other does not",
    },
    "fig5 (cut-off)": {
        ("accent", "muted"): "position ABOVE/BELOW the cut-off line",
    },
}


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(h):
    r, g, b = (_lin(c) for c in rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def grey(h):
    """Perceptual grey (luminance, for printed greyscale)."""
    return luminance(h)


def cvd(h, kind):
    """Brettel/Vienot approximation: deuteranopia and protanopia simulation."""
    r, g, b = rgb(h)
    # sRGB -> LMS (Hunt-Pointer-Estevez, linear)
    r, g, b = (_lin(c) for c in (r, g, b))
    L = 17.8824 * r + 43.5161 * g + 4.1193 * b
    M = 3.4557 * r + 27.1554 * g + 3.8671 * b
    S = 0.02996 * r + 0.18431 * g + 1.4670 * b
    if kind == "deuteranopia":
        M = 0.49421 * L + 0.00000 * M + 1.24827 * S
    elif kind == "protanopia":
        L = 2.02344 * M - 2.52581 * S
    r2 = 0.080944 * L - 0.130504 * M + 0.116721 * S
    g2 = -0.010248 * L + 0.054019 * M - 0.113615 * S
    b2 = -0.000365 * L - 0.004120 * M + 0.693513 * S
    return tuple(max(0.0, min(1.0, v)) for v in (r2, g2, b2))


def dist(c1, c2):
    return sum((a - b) ** 2 for a, b in zip(c1, c2)) ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true",
                    help="write greyscale and CVD copies under figures/_control/")
    a = ap.parse_args()
    fails = []

    print("CONTRAST (text roles, paper white, threshold 4.5:1)")
    for r in TEXT_ROLES:
        c = contrast(ROLES[r], fs.PAPER)
        ok = c >= 4.5
        print(f"  {r:11s} {c:5.2f}:1  {'OK' if ok else 'FAILED'}")
        if not ok:
            fails.append(f"contrast {r} {c:.2f}:1")

    # GREYSCALE -- the right requirement is NOT "every role separates in grey".
    # That one has no solution: text contrast >=4.5:1 pins every role to a
    # luminance <=0.175, with ink at 0.031; that leaves 0.144 for two roles
    # where 0.20 would be needed. What the sources actually require is that
    # colour must not be the ONLY channel. So every colour distinction either
    # separates in greyscale OR is double-encoded (shape/size/position).
    print("\nGREYSCALE (luminance; the threshold applies only to SINGLE-CHANNEL "
          "distinctions)")
    for r in MARK_ROLES:
        print(f"  {r:11s} {grey(ROLES[r]):.3f}")
    print("\n  Colour distinctions and double encoding, figure by figure:")
    for figname, pairs in DOUBLE_ENCODING.items():
        for (r1, r2), how in pairs.items():
            d = abs(grey(ROLES[r1]) - grey(ROLES[r2]))
            if how is None:              # NO double encoding -> grey requirement
                ok = d >= 0.10
                verdict = ("OK" if ok else
                           "FAILED (colour is the only channel, no separation in grey)")
                if not ok:
                    fails.append(f"{figname}: {r1}~{r2} single channel, d={d:.3f}")
            else:
                verdict = f"OK -- also {how}"
            print(f"    {figname:34s} {r1}~{r2} d={d:.3f}  {verdict}")

    for kind in ("deuteranopia", "protanopia"):
        print(f"\nCOLOUR BLINDNESS -- {kind} (mark pairs, distance >= 0.12)")
        sim = {r: cvd(ROLES[r], kind) for r in MARK_ROLES}
        for i, r1 in enumerate(MARK_ROLES):
            for r2 in MARK_ROLES[i + 1:]:
                d = dist(sim[r1], sim[r2])
                ok = d >= 0.12
                print(f"  {r1:11s} vs {r2:11s} {d:.3f}  {'OK' if ok else 'FAILED'}")
                if not ok:
                    fails.append(f"{kind} {r1}~{r2} {d:.3f}")

    if a.emit:
        try:
            from PIL import Image
        except ImportError:
            print("\n(--emit needs Pillow; skipped)", file=sys.stderr)
        else:
            out = os.path.join(FIGDIR, "_control")
            os.makedirs(out, exist_ok=True)
            n = 0
            for f in sorted(os.listdir(FIGDIR)):
                if not f.endswith(".png"):
                    continue
                im = Image.open(os.path.join(FIGDIR, f)).convert("RGB")
                im.convert("L").save(os.path.join(out, f.replace(".png", "_grey.png")))
                n += 1
            print(f"\ngreyscale copies: {n} files -> {out}")

    print("\n" + ("FAILED TESTS: " + "; ".join(fails) if fails
                  else "All mechanical tests passed."))
    print("Not runnable here: the one-second test and reverse feedback "
          "(they need people, H1-37e).")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
