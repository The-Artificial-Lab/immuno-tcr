#!/usr/bin/env python3
"""What share of a population has no EVALUABLE data in the TCR-epitope
benchmarks?

Usage:
    python lab/scripts/hla_population_coverage.py [--json out.json]

Method
------
1. Population allele frequencies are read from
   `src/core/features/hla.py::TURKEY_HLA_FREQ` (4 primary sources, N~10,700 --
   see the header of that file).
2. For each benchmark, an epitope counts as "evaluable" if it carries
   `>=1 positive AND >=1 negative` (AUROC is undefined for a single-class
   epitope).
3. If an allele carries no evaluable epitope in any benchmark, performance for
   that allele is UNMEASURABLE.
4. The population share follows from the within-locus Hardy-Weinberg carrier frequency:
       P(at least one copy) = 1 - prod_L (1 - u_L)^2,  u_L = sum_{i in L} f_i

IMPORTANT -- the limit of the claim
-----------------------------------
This does NOT say "the model performs badly for X% of the population". It says
"X% of the population carries at least one allele for which performance has
never been measured". Unmeasurability is a DIFFERENT claim from measured poor
performance -- not a weaker one, a different one: the model could be bad or
good, nobody knows.

Prior work: HLAequity (Conev et al., iScience 2023, 10.1016/j.isci.2023.108613
+ 2024) established this method for pan-allele PEPTIDE-HLA predictors. Those
two papers **never mention** TCR/CDR3/VDJdb/McPAS (grep=0). The structural
difference: pan-allele predictors can interpolate to a data-poor allele through
the HLA pseudo-sequence; TCR-epitope models have NO allele generalization
mechanism at all.
"""
from __future__ import annotations
import argparse, collections, csv, json, os, re, sys

BENCHMARKS = {
    "held_out_v1": "data/benchmarks/held_out_v1.csv",
    "immrep23": "data/sources/immrep23_benchmark.csv",
    "annotation_balanced_v2": "data/benchmarks/annotation_balanced_v2.csv",
}
HLA_PY = "src/core/features/hla.py"


def load_population_freq(path: str = HLA_PY) -> dict[str, float]:
    src = open(path, encoding="utf-8").read()
    m = re.search(r"TURKEY_HLA_FREQ\s*[:=].*?\{(.*?)\n\}", src, re.S)
    if not m:
        raise SystemExit(f"TURKEY_HLA_FREQ not found: {path}")
    return {k: float(v) for k, v in re.findall(r'"([^"]+)"\s*:\s*([0-9.]+)', m.group(1))
            if k != "UNKNOWN"}


IMGT_2FIELD = re.compile(r"^(?:HLA-)?([ABC])\*(\d+):(\d+)")


def normalize_allele(value: str) -> str | None:
    """Collapse IMGT field depth to two fields: 'A*02:01:01:01' and
    'HLA-A*02:01' are the SAME allele. Without normalization the same allele is
    counted twice (see X6)."""
    m = IMGT_2FIELD.match((value or "").strip())
    return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}" if m else None


def evaluable_alleles(path: str, strict: bool = True) -> collections.Counter:
    """Allele -> number of evaluable epitopes for that allele.

    strict=True  (DEFAULT, defensible): the allele's OWN rows must carry >=1
                 positive AND >=1 negative within the same epitope.
    strict=False (legacy/loose): if an epitope is two-class globally, EVERY
                 allele that sees it counts as evaluable. That makes an allele
                 look "measurable" thanks to ANOTHER allele's labels;
                 single-row alleles (A*02:14, A*02:15: one positive on
                 GILGFVFTL) got onto the list this way.
    """
    if not os.path.exists(path):
        return collections.Counter()
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")))
    out: collections.Counter = collections.Counter()
    if strict:
        pair: dict = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            try:
                y = int(float(r["label"]))
            except (KeyError, ValueError):
                continue
            a = normalize_allele(r.get("hla") or "")
            if a is None or y not in (0, 1):
                continue
            pair[(r["epitope"], a)][y] += 1
        for (_e, a), (n, p) in pair.items():
            if p >= 1 and n >= 1:
                out[a] += 1
        return out
    ep: dict = collections.defaultdict(lambda: {"pos": 0, "neg": 0, "hla": collections.Counter()})
    for r in rows:
        try:
            y = int(float(r["label"]))
        except (KeyError, ValueError):
            continue
        e = r["epitope"]
        ep[e]["pos" if y == 1 else "neg"] += 1
        a = normalize_allele(r.get("hla") or "")
        if a is not None:
            ep[e]["hla"][a] += 1
    for d in ep.values():
        if d["pos"] >= 1 and d["neg"] >= 1:
            for a in d["hla"]:
                out[a] += 1
    return out


def hw_carrier(alleles, freq: dict[str, float]) -> float:
    """Within-locus Hardy-Weinberg probability of carrying at least one copy.

    Alleles at the same locus are mutually exclusive on a chromosome, so
    u_L = sum_{i in L} f_i and P(at least one) = 1 - prod_L (1 - u_L)^2.
    """
    u: dict[str, float] = collections.defaultdict(float)
    for a in alleles:
        u[a.split("*")[0]] += freq.get(a, 0.0)
    prod = 1.0
    for v in u.values():
        prod *= (1 - v) ** 2
    return 1 - prod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--loose", action="store_true",
                    help="legacy loose method (pre-X6); kept for comparison")
    a = ap.parse_args()

    freq = load_population_freq()
    per_bench = {k: evaluable_alleles(v, strict=not a.loose) for k, v in BENCHMARKS.items()}
    print("METHOD:", "LOOSE (pre-X6)" if a.loose else "STRICT (per-allele, IMGT 2-field)")
    union: collections.Counter = collections.Counter()
    for c in per_bench.values():
        union.update(c)

    hdr = f"{'allele':20s}{'freq':>8s}" + "".join(f"{k[:11]:>12s}" for k in BENCHMARKS)
    print(hdr)
    print("-" * len(hdr))
    for al, f in sorted(freq.items(), key=lambda x: -x[1]):
        line = f"{al:20s}{f:8.4f}" + "".join(f"{per_bench[k].get(al,0):12d}" for k in BENCHMARKS)
        print(line + ("   <-- UNMEASURABLE" if union.get(al, 0) == 0 else ""))

    have = [a for a in freq if union.get(a, 0) > 0]
    lack = [a for a in freq if union.get(a, 0) == 0]
    res = {
        "n_alleles": len(freq),
        "evaluable_alleles": sorted(have),
        "unevaluable_alleles": sorted(lack, key=lambda x: -freq[x]),
        "hw_carrier_evaluable": round(hw_carrier(have, freq), 4),
        "hw_carrier_unevaluable": round(hw_carrier(lack, freq), 4),
        "hw_carrier_a0201_only": round(hw_carrier(["HLA-A*02:01"], freq), 4),
        "hw_carrier_all": round(hw_carrier(list(freq), freq), 4),
        "per_benchmark": {k: dict(v) for k, v in per_bench.items()},
    }
    print(f"\nMEASURABLE alleles   : {len(have)}/{len(freq)}  -> carrier population {100*res['hw_carrier_evaluable']:.1f}%")
    print(f"UNMEASURABLE alleles : {len(lack)}/{len(freq)}  -> carrier population {100*res['hw_carrier_unevaluable']:.1f}%")
    print(f"A*02:01 alone        : {100*res['hw_carrier_a0201_only']:.1f}%")
    print(f"All alleles          : {100*res['hw_carrier_all']:.1f}%")
    loci = collections.Counter(a.split("*")[0] for a in lack)
    print(f"\nLocus breakdown of the unmeasurable alleles: {dict(loci)}")

    if a.json:
        json.dump(res, open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
