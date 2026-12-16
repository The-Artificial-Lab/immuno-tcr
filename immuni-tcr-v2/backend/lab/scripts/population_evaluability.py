#!/usr/bin/env python3
"""Which of the world's populations have no evaluable data in the TCR-epitope
benchmarks?

Usage:
    python lab/scripts/population_evaluability.py \
        --iedb-pickle PATH/population_genotype_map.p \
        --bench data/benchmarks/held_out_v1.csv:hla \
                PATH/epitcr/test01.csv:HLA ... \
        [--json out.json] [--top 30]

Method
------
1. **Evaluable allele set:** an allele is "evaluable" if it appears, in any
   benchmark, on an epitope carrying `>=1 positive AND >=1 negative`. AUROC is
   undefined for a single-class epitope.
2. **Population frequencies:** the official data file of the IEDB Population
   Coverage tool (239 populations, HLA class I). The pickle is opened with a
   **restricted loader** -- only `collections.OrderedDict` is accepted.
3. **Population share:** the within-locus Hardy-Weinberg carrier frequency,
   `P(at least one copy) = 1 - prod_L (1 - u_L)^2`, where `u_L = sum_{i in L} f_i`.

The limit of the claim
----------------------
The output does NOT say "the model performs badly for this population". It says
"X% of this population carries at least one allele for which performance has
never been measured". Unmeasurability is a different claim from measured poor
performance.

Prior work: HLAequity (Conev et al., iScience 2023, 10.1016/j.isci.2023.108613)
established this chain for pan-allele PEPTIDE-HLA predictors; those papers
never mention TCR/CDR3/VDJdb (grep=0). The structural difference: pan-allele
predictors interpolate through the pseudo-sequence, whereas TCR-epitope models
have NO allele generalization mechanism -- the failure is not bias but ABSENCE.
"""
from __future__ import annotations
import argparse, collections, csv, json, os, pickle, re, sys

ALLELE_RE = re.compile(r"^(?:HLA-)?([ABC])\*?(\d{2,3}):(\d{2,3})")


class _SafeUnpickler(pickle.Unpickler):
    """OrderedDict only; every other class is rejected (code execution risk)."""
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"REJECTED: {module}.{name}")


def norm_allele(v) -> str | None:
    """`A*02:01:01:01`, `HLA-A*02:01`, `A0201` -> `HLA-A*02:01` (two fields)."""
    s = str(v or "").strip()
    if not s or s.upper() == "UNKNOWN":
        return None
    m = ALLELE_RE.match(s)
    if not m:
        return None
    return f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"


def evaluable_alleles(spec: str) -> tuple[set[str], str]:
    """`path:hla_column` -> the set of evaluable alleles in that benchmark."""
    path, _, col = spec.rpartition(":")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")))
    lab = next((c for c in ("label", "binder", "Label") if c in rows[0]), None)
    if lab is None or col not in rows[0]:
        return set(), f"{os.path.basename(path)}: no label or '{col}' column"
    ep: dict = collections.defaultdict(lambda: {"p": 0, "n": 0, "al": set()})
    for r in rows:
        y = str(r[lab]).strip()
        e = r.get("epitope") or r.get("Epitope") or r.get("peptide") or ""
        if y in ("1", "1.0"):
            ep[e]["p"] += 1
        elif y in ("0", "0.0"):
            ep[e]["n"] += 1
        else:
            continue
        a = norm_allele(r.get(col))
        if a:
            ep[e]["al"].add(a)
    out: set[str] = set()
    for d in ep.values():
        if d["p"] >= 1 and d["n"] >= 1:
            out |= d["al"]
    return out, f"{os.path.basename(path)}: {len(out)} alleles"


def hw_carrier(alleles, freq: dict[str, float]) -> float:
    """Within-locus Hardy-Weinberg probability of carrying at least one copy."""
    u: dict[str, float] = collections.defaultdict(float)
    for a in alleles:
        u[a.split("*")[0]] += freq.get(a, 0.0)
    prod = 1.0
    for v in u.values():
        prod *= (1 - v) ** 2
    return 1 - prod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iedb-pickle", required=True)
    ap.add_argument("--bench", nargs="+", required=True, help="path:hla_column")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    ok: set[str] = set()
    print("=== Evaluable allele set ===")
    for spec in a.bench:
        s, msg = evaluable_alleles(spec)
        ok |= s
        print("  " + msg)
    print(f"  UNION: {len(ok)} alleles\n")

    with open(a.iedb_pickle, "rb") as fh:
        data = _SafeUnpickler(fh).load()
    pops = data["I"]

    rows = []
    for pop, loci in pops.items():
        freq: dict[str, float] = {}
        for locus, pairs in loci.items():
            for al, f in pairs:
                n = norm_allele(al)
                if n:
                    freq[n] = freq.get(n, 0.0) + float(f)
        if not freq:
            continue
        lack = [x for x in freq if x not in ok]
        have = [x for x in freq if x in ok]
        rows.append({"population": pop, "n_alleles": len(freq),
                     "n_evaluable": len(have), "n_unevaluable": len(lack),
                     "carrier_unevaluable": round(hw_carrier(lack, freq), 4),
                     "carrier_evaluable": round(hw_carrier(have, freq), 4)})
    rows.sort(key=lambda r: -r["carrier_unevaluable"])

    print(f"=== {len(rows)} populations - share carrying an unmeasurable allele ===")
    print(f"{'population':40s}{'alleles':>7s}{'measurable':>11s}{'UNMEASURABLE %':>13s}")
    print("-" * 71)
    for r in rows[:a.top]:
        print(f"{r['population'][:39]:40s}{r['n_alleles']:7d}{r['n_evaluable']:11d}"
              f"{100*r['carrier_unevaluable']:12.1f}%")
    print("-" * 71)
    vals = [r["carrier_unevaluable"] for r in rows]
    import statistics as st
    print(f"mean {100*st.mean(vals):.1f}%  median {100*st.median(vals):.1f}%  "
          f"min {100*min(vals):.1f}%  max {100*max(vals):.1f}%")
    n95 = sum(1 for v in vals if v >= 0.95)
    print(f"populations above 95%: {n95}/{len(rows)}")
    if a.json:
        json.dump({"evaluable_alleles": sorted(ok), "populations": rows},
                  open(a.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
