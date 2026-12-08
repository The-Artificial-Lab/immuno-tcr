#!/usr/bin/env python3
"""%80.9 ne kadar saglam, ve hangi aleli duzeltmek ne kazandirir?

Kullanim:
    python lab/scripts/hla_coverage_sensitivity.py [--n 10700] [--sims 2000] [--json o.json]

`hla_population_coverage.py` "nufusun %80.9'u performansin olculemedigi en az
bir alel tasiyor" diyor. Bu betik o sayinin iki sorusuna cevap verir:

1. ORNEKLEME BELIRSIZLIGI. Frekanslar N≈10.700 kisilik (2N kromozom) dort
   birincil kaynaktan derlendi. Her alel frekansi binom cekimiyle yeniden
   ornekleniyor ve Hardy-Weinberg uzerinden %95 araligi veriliyor.
   Olculen (2026-12-02, tohum 17): %80.4 - %81.3, genislik 1.0 puan.
   -> Frekans tablosunun belirsizligi iddiayi tehdit ETMIYOR.

2. NE YAPILMALI. Hangi aleli degerlendirilebilir yapmak kac puan kazandirir
   (leave-one-out) ve en yaygin k aleli duzeltmek nereye goturur.
   Olculen: yalniz C*04:01 -> 9.3 puan; en yaygin uc alel (C*04:01, B*51:01,
   C*06:02) -> %80.9'dan %55.6'ya; alti alel -> %34.3.
   -> Sikayeti SARTNAMEYE cevirir: bir benchmark'in hangi alellere iki
      sinifli epitop eklemesi gerektigi.

Sinir: "degerlendirilebilir yapmak" demek o alel icin en az bir epitopta hem
pozitif hem negatif TCR bulunmasi demek; model performansinin IYI olacagini
soylemez (bkz. EVAL_HLA_POPULATION_COVERAGE.md §1 notu).
"""
from __future__ import annotations
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hla_population_coverage import (  # noqa: E402
    BENCHMARKS, evaluable_alleles, hw_carrier, load_population_freq,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10700, help="frekans tablosunun kisi sayisi")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--json")
    a = ap.parse_args()

    freq = load_population_freq()
    union: collections.Counter = collections.Counter()
    for path in BENCHMARKS.values():
        union.update(evaluable_alleles(path, strict=True))
    lack = [x for x in freq if union.get(x, 0) == 0]
    base = hw_carrier(lack, freq)
    print(f"TEMEL: olculemez {len(lack)}/{len(freq)} alel -> tasiyici nufus %{base*100:.1f}\n")

    # 1) binom yeniden ornekleme (2N kromozom)
    rng = random.Random(a.seed)
    chrom = 2 * a.n
    sims = []
    for _ in range(a.sims):
        f2 = {x: rng.binomialvariate(chrom, f) / chrom if hasattr(rng, "binomialvariate")
              else sum(rng.random() < f for _ in range(chrom)) / chrom
              for x, f in freq.items()}
        sims.append(hw_carrier(lack, f2))
    sims.sort()
    lo, med, hi = sims[int(.025 * a.sims)], sims[a.sims // 2], sims[int(.975 * a.sims)]
    print(f"1) ORNEKLEME BELIRSIZLIGI (N={a.n}, {chrom} kromozom, {a.sims} simulasyon)")
    print(f"   %2.5 = %{lo*100:.1f}   medyan = %{med*100:.1f}   %97.5 = %{hi*100:.1f}")
    print(f"   -> %95 aralik genisligi {100*(hi-lo):.1f} puan\n")

    # 2) leave-one-out
    rows = []
    for x in sorted(lack, key=lambda z: -freq[z]):
        new = hw_carrier([z for z in lack if z != x], freq)
        rows.append({"allele": x, "freq": freq[x], "carrier_after": round(new, 4),
                     "gain_points": round((base - new) * 100, 1)})
    print("2) BIR ALELI DEGERLENDIRILEBILIR YAPMAK NE KAZANDIRIR")
    print(f"   {'alel':16s}{'TR frek':>9s}{'yeni %':>9s}{'kazanc':>9s}")
    for r in rows:
        print(f"   {r['allele']:16s}{r['freq']:9.4f}{r['carrier_after']*100:9.1f}{r['gain_points']:9.1f}")

    # 3) kumulatif
    order = [r["allele"] for r in rows]
    cum = []
    print("\n3) KUMULATIF (en yaygin k olculemez aleli duzeltmek)")
    for k in range(len(order) + 1):
        c = hw_carrier(order[k:], freq)
        cum.append({"k": k, "remaining": len(order) - k, "carrier": round(c, 4)})
        print(f"   k={k:2d}  kalan olculemez={len(order)-k:2d}  tasiyici nufus %{c*100:.1f}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"baseline_carrier": round(base, 4), "n_unevaluable": len(lack),
                       "n_alleles": len(freq), "ci95": [round(lo, 4), round(hi, 4)],
                       "ci95_width_points": round((hi - lo) * 100, 2),
                       "leave_one_out": rows, "cumulative": cum,
                       "n_persons": a.n, "sims": a.sims, "seed": a.seed},
                      fh, indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
