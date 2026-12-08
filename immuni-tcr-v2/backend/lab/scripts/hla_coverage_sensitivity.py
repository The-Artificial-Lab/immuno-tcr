#!/usr/bin/env python3
"""How robust is the 80.9% figure, and what does fixing each allele buy?

Usage:
    python lab/scripts/hla_coverage_sensitivity.py [--n 10700] [--sims 2000] [--json o.json]

`hla_population_coverage.py` reports that "80.9% of the population carries at
least one allele for which performance has never been measured". This script
answers the two questions that number raises:

1. SAMPLING UNCERTAINTY. The frequencies were compiled from four primary
   sources covering N~10,700 people (2N chromosomes). Each allele frequency is
   resampled with a binomial draw and a 95% interval is derived through
   Hardy-Weinberg.
   Measured (2026-12-02, seed 17): 80.4% - 81.3%, a width of 1.0 point.
   -> Uncertainty in the frequency table does NOT threaten the claim.

2. WHAT TO DO ABOUT IT. How many points does making a given allele evaluable
   buy (leave-one-out), and where does fixing the k most common ones land.
   Measured: C*04:01 alone -> 9.3 points; the three most common alleles
   (C*04:01, B*51:01, C*06:02) -> from 80.9% down to 55.6%; six alleles
   -> 34.3%.
   -> This turns the complaint into a SPECIFICATION: which alleles a benchmark
      needs to add two-class epitopes for.

Limit: "making an allele evaluable" means finding both a positive and a
negative TCR on at least one epitope for that allele; it says nothing about the
model's performance being GOOD (see the note in EVAL_HLA_POPULATION_COVERAGE.md
section 1).
"""
from __future__ import annotations
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hla_population_coverage import (  # noqa: E402
    BENCHMARKS, evaluable_alleles, hw_carrier, load_population_freq,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10700,
                    help="number of people behind the frequency table")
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
    print(f"BASELINE: {len(lack)}/{len(freq)} alleles unmeasurable -> carrier population {base*100:.1f}%\n")

    # 1) binomial resampling (2N chromosomes)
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
    print(f"1) SAMPLING UNCERTAINTY (N={a.n}, {chrom} chromosomes, {a.sims} simulations)")
    print(f"   2.5% = {lo*100:.1f}%   median = {med*100:.1f}%   97.5% = {hi*100:.1f}%")
    print(f"   -> 95% interval width {100*(hi-lo):.1f} points\n")

    # 2) leave-one-out
    rows = []
    for x in sorted(lack, key=lambda z: -freq[z]):
        new = hw_carrier([z for z in lack if z != x], freq)
        rows.append({"allele": x, "freq": freq[x], "carrier_after": round(new, 4),
                     "gain_points": round((base - new) * 100, 1)})
    print("2) WHAT MAKING ONE ALLELE EVALUABLE BUYS")
    print(f"   {'allele':16s}{'TR freq':>9s}{'new %':>9s}{'gain':>9s}")
    for r in rows:
        print(f"   {r['allele']:16s}{r['freq']:9.4f}{r['carrier_after']*100:9.1f}{r['gain_points']:9.1f}")

    # 3) cumulative
    order = [r["allele"] for r in rows]
    cum = []
    print("\n3) CUMULATIVE (fixing the k most common unmeasurable alleles)")
    for k in range(len(order) + 1):
        c = hw_carrier(order[k:], freq)
        cum.append({"k": k, "remaining": len(order) - k, "carrier": round(c, 4)})
        print(f"   k={k:2d}  unmeasurable left={len(order)-k:2d}  carrier population {c*100:.1f}%")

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
