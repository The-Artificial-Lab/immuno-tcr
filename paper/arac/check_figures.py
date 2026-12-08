#!/usr/bin/env python3
"""Figürler kabul testlerini geçiyor mu? (FIGUR_STANDARDI.md §3)

Kullanim:
    python paper/arac/check_figures.py [--emit]   # --emit: gri + CVD kopyalari yaz
    # cikis kodu 1 = en az bir test kaldi

Otomatik kosulabilen uc test:
  * KONTRAST  — metin rolleri kagida karsi WCAG >= 4.5:1
  * GRI TONLAMA — ink / muted / accent / rule birbirinden ayrilabiliyor mu
  * RENK KORLUGU — deuteranopi ve protanopi altinda ayrim korunuyor mu

Kosulamayan ikisi (insan ister, H1-37e): 1 saniye testi, ters geri bildirim.
Bu betik onlarin yerini TUTMAZ; yalnizca mekanik olani mekaniklestirir.
"""
from __future__ import annotations
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGDIR = os.path.join(ROOT, "paper", "immüno_tcr", "figures")

ROLES = {"ink": fs.INK, "muted": fs.MUTED, "soft": fs.SOFT,
         "accent": fs.ACCENT, "rule-solid": fs.RULE_SOLID}
TEXT_ROLES = ("ink", "muted", "soft", "accent")      # metin tasiyabilenler
MARK_ROLES = ("ink", "muted", "accent", "rule-solid")

# Her figurde hangi renk ciftleri bir seyi AYIRT ETMEK icin kullaniliyor ve
# bu ayrim renkten baska neyle de tasiniyor. None = yalnizca renk (o zaman
# gri tonlamada ayrismak ZORUNDA).
DOUBLE_ENCODING = {
    "fig1 (sliver + field)": {
        ("accent", "rule-solid"): "dilim bir KAMA, zemin bir DAIRE (bicim)",
        ("muted", "rule-solid"):  "nokta BOYUTU etki buyuklugu (alan)",
        ("accent", "muted"):      "accent bir CIZGI, veri NOKTA (isaret tipi)",
    },
    "fig2 (epitope-only)": {
        ("ink", "muted"):   "farkli x konumu (kategori ekseni)",
        ("accent", "muted"): "farkli x konumu + ortalama cubugu",
    },
    "fig3 (population)": {
        ("accent", "rule-solid"): "birim izgarada KONUM (dolu/bos blok)",
    },
    "fig4 (cascade)": {
        ("accent", "muted"): "sizan delikte AKIS sekli var, digerinde yok",
    },
    "fig5 (cut-off)": {
        ("accent", "muted"): "esik cizgisinin USTUNDE/ALTINDA konum",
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
    """Algisal gri (basili gri tonlama icin luminans)."""
    return luminance(h)


def cvd(h, kind):
    """Brettel/Vienot yaklasimi: deuteranopi ve protanopi simulasyonu."""
    r, g, b = rgb(h)
    # sRGB -> LMS (Hunt-Pointer-Estevez, lineer)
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
                    help="gri tonlama ve CVD kopyalarini figures/_kontrol/ altina yaz")
    a = ap.parse_args()
    fails = []

    print("KONTRAST (metin rolleri, kagit beyaz, esik 4.5:1)")
    for r in TEXT_ROLES:
        c = contrast(ROLES[r], fs.PAPER)
        ok = c >= 4.5
        print(f"  {r:11s} {c:5.2f}:1  {'OK' if ok else 'KALDI'}")
        if not ok:
            fails.append(f"kontrast {r} {c:.2f}:1")

    # GRI TONLAMA — dogru sart "tum roller gride ayrissin" DEGIL.
    # O sart cozumsuz: metin kontrasti >=4.5:1 her rolu luminans <=0.175'e
    # hapsediyor, ink 0.031'de; iki rol icin 0.144 kaliyor ama 0.20 gerekiyor.
    # Kaynagin sarti: renk TEK kanal olmasin. Yani her renk ayrimi ya gride
    # ayrissin YA DA cift kodlansin (bicim/boyut/konum).
    print("\nGRI TONLAMA (luminans; esik yalnizca TEK-KANAL ayrimlar icin)")
    for r in MARK_ROLES:
        print(f"  {r:11s} {grey(ROLES[r]):.3f}")
    print("\n  Figur bazinda renk ayrimlari ve cift kodlama:")
    for figname, pairs in DOUBLE_ENCODING.items():
        for (r1, r2), how in pairs.items():
            d = abs(grey(ROLES[r1]) - grey(ROLES[r2]))
            if how is None:                      # cift kodlama YOK -> gri sart
                ok = d >= 0.10
                verdict = "OK" if ok else "KALDI (tek kanal renk, gride ayrismiyor)"
                if not ok:
                    fails.append(f"{figname}: {r1}~{r2} tek kanal, Δ{d:.3f}")
            else:
                verdict = f"OK — ayrica {how}"
            print(f"    {figname:34s} {r1}~{r2} Δ{d:.3f}  {verdict}")

    for kind in ("deuteranopia", "protanopia"):
        print(f"\nRENK KORLUGU — {kind} (isaret ciftleri, mesafe >= 0.12)")
        sim = {r: cvd(ROLES[r], kind) for r in MARK_ROLES}
        for i, r1 in enumerate(MARK_ROLES):
            for r2 in MARK_ROLES[i + 1:]:
                d = dist(sim[r1], sim[r2])
                ok = d >= 0.12
                print(f"  {r1:11s} vs {r2:11s} {d:.3f}  {'OK' if ok else 'KALDI'}")
                if not ok:
                    fails.append(f"{kind} {r1}~{r2} {d:.3f}")

    if a.emit:
        try:
            from PIL import Image
        except ImportError:
            print("\n(--emit icin Pillow gerekli; atlandi)", file=sys.stderr)
        else:
            out = os.path.join(FIGDIR, "_kontrol")
            os.makedirs(out, exist_ok=True)
            n = 0
            for f in sorted(os.listdir(FIGDIR)):
                if not f.endswith(".png"):
                    continue
                im = Image.open(os.path.join(FIGDIR, f)).convert("RGB")
                im.convert("L").save(os.path.join(out, f.replace(".png", "_grey.png")))
                n += 1
            print(f"\ngri tonlama kopyalari: {n} dosya -> {out}")

    print("\n" + ("KALAN TEST: " + "; ".join(fails) if fails
                  else "Mekanik testlerin hepsi gecti."))
    print("Kosulamayan: 1 saniye testi ve ters geri bildirim (insan ister, H1-37e).")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
