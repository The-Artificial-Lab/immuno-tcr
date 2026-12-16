#!/usr/bin/env python3
"""Carrier rates of benchmark-unevaluable HLA alleles in 18 AFND populations.

Same arithmetic as the Turkey figure in the paper: the intra-locus Hardy-Weinberg
carrier probability `hw_carrier` of `immuni-tcr-v2/backend/lab/scripts/hla_population_coverage.py`
(P(at least one copy) = 1 - prod_L (1 - u_L)^2, u_L = summed frequency of the listed
alleles at locus L). Imported, not re-implemented.

Reports two views in the output JSON:
  1. Legacy Turkey-fixed panels (`carrier`), for backwards compatibility:
       unevaluable_13, after_fix_top3, after_fix_top6, a0201_only, evaluable_9.
  2. Global population-specific view (`global_unevaluable`), using each population's
     own reported HLA-A/B/C alleles outside the global 13 strictly evaluable alleles
     E_eval from `hla_coverage_strict.json["per_benchmark"]`:
       u_{k,L} = min(1, sum_{a in L, a not in E_eval} f_{k,a})
     together with the LD-independent single-locus Frechet-Hoeffding lower bound
     max_L (1 - (1 - u_{k,L})^2) and an HLA-A+B sensitivity variant (excluding HLA-C,
     where only HLA-C*08:02 is globally evaluable).
Input: a CSV of AFND two-field allele frequencies (kept OUTSIDE the repository).
Output: derived percentages only, plus population ids and the citation.

    python paper/tools/afnd_carrier_rates.py --csv <afnd_hla_frequencies.csv> --json out.json
    python paper/tools/afnd_carrier_rates.py --update-ci
    python paper/tools/afnd_carrier_rates.py --check
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "immuni-tcr-v2", "backend", "lab", "scripts"))
from hla_population_coverage import hw_carrier, load_population_freq  # noqa: E402

LOCI = ("HLA-A", "HLA-B", "HLA-C")
AB_LOCI = ("HLA-A", "HLA-B")
CITATION = ("Gonzalez-Galarza FF et al. Allele frequency net database (AFND) 2020 update. "
            "Nucleic Acids Res 2020;48(D1):D783-D788, https://doi.org/10.1093/nar/gkz1029; "
            "https://www.allelefrequencies.net")
LABELS = {
    "proxy": "Turkish-origin donors in Germany (proxy for Turkey)",
    "diaspora": "(Moscow sample)",
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def binomial_hwe_ci95(locus_freqs: dict[str, float], sample_size: int,
                      n_boot: int = 10000, seed: int = 17, tag: str = "") -> list[float]:
    """95% binomial chromosome-sampling CI for HWE carrier rate 1 - prod_L (1 - f_L)^2."""
    if sample_size <= 0:
        return [0.0, 0.0]
    rng = random.Random(f"{seed}:{tag}")
    has_binom = hasattr(rng, "binomialvariate")
    two_n = 2 * int(sample_size)
    p_clamp = [min(1.0, max(0.0, float(locus_freqs.get(loc, 0.0)))) for loc in LOCI]
    vals: list[float] = []
    for _ in range(n_boot):
        prod_none = 1.0
        for p in p_clamp:
            if p <= 0.0:
                k = 0
            elif p >= 1.0:
                k = two_n
            elif has_binom:
                k = rng.binomialvariate(two_n, p)
            elif two_n <= 4000:
                k = sum(1 for _ in range(two_n) if rng.random() < p)
            else:
                sd = math.sqrt(two_n * p * (1.0 - p))
                k = max(0, min(two_n, int(round(rng.gauss(two_n * p, sd)))))
            prod_none *= (1.0 - k / two_n) ** 2
        vals.append(1.0 - prod_none)
    vals.sort()
    return [round(_quantile(vals, 0.025), 4), round(_quantile(vals, 0.975), 4)]


def global_unevaluable_stats(freq_map: dict[str, float], eval_set: set[str],
                            sample_size: int | None = None, ci_tag: str = "") -> dict:
    """Compute per-population global unevaluable carrier rates and FH lower bounds."""
    n_alleles = {}
    sum_all_raw = {}
    sum_eval_raw = {}
    sum_unev_raw = {}
    u = {}
    e = {}
    single_locus_unev = {}

    for locus in LOCI:
        prefix = f"{locus}*"
        keys = [k for k in freq_map if k.startswith(prefix)]
        n_alleles[locus] = len(keys)
        sum_all_raw[locus] = sum(freq_map[k] for k in keys)
        sum_eval_raw[locus] = sum(freq_map[k] for k in keys if k in eval_set)
        # Direct sum over reported non-eval alleles avoids inflating u_L when rare alleles are omitted.
        sum_unev_raw[locus] = sum(freq_map[k] for k in keys if k not in eval_set)
        u[locus] = min(1.0, max(0.0, sum_unev_raw[locus]))
        e[locus] = min(1.0, max(0.0, sum_eval_raw[locus]))
        single_locus_unev[locus] = 1.0 - (1.0 - u[locus]) ** 2

    abc_hwe = 1.0 - (1.0 - u["HLA-A"]) ** 2 * (1.0 - u["HLA-B"]) ** 2 * (1.0 - u["HLA-C"]) ** 2
    abc_fh_locus = max(LOCI, key=lambda locus: single_locus_unev[locus])
    abc_fh_lower = single_locus_unev[abc_fh_locus]

    ab_hwe = 1.0 - (1.0 - u["HLA-A"]) ** 2 * (1.0 - u["HLA-B"]) ** 2
    ab_fh_locus = max(AB_LOCI, key=lambda locus: single_locus_unev[locus])
    ab_fh_lower = single_locus_unev[ab_fh_locus]

    evaluable_13_hwe = 1.0 - (1.0 - e["HLA-A"]) ** 2 * (1.0 - e["HLA-B"]) ** 2 * (1.0 - e["HLA-C"]) ** 2
    zero_evaluable_13_hwe = 1.0 - evaluable_13_hwe
    eval_rounded = {locus: round(sum_eval_raw[locus], 4) for locus in LOCI}

    out = {
        "locus_allele_counts": n_alleles,
        "locus_freq_sum_all": {locus: round(sum_all_raw[locus], 4) for locus in LOCI},
        "locus_freq_sum_unevaluable": {locus: round(sum_unev_raw[locus], 4) for locus in LOCI},
        "locus_freq_sum_evaluable": eval_rounded,
        "single_locus_unevaluable_carrier": {locus: round(single_locus_unev[locus], 4) for locus in LOCI},
        "abc_hwe": round(abc_hwe, 4),
        "abc_fh_lower": round(abc_fh_lower, 4),
        "abc_fh_locus": abc_fh_locus,
        "ab_hwe": round(ab_hwe, 4),
        "ab_fh_lower": round(ab_fh_lower, 4),
        "ab_fh_locus": ab_fh_locus,
        "evaluable_13_hwe": round(evaluable_13_hwe, 4),
        "zero_evaluable_13_hwe": round(zero_evaluable_13_hwe, 4),
    }
    if sample_size is not None and sample_size > 0:
        out["evaluable_13_hwe_ci95"] = binomial_hwe_ci95(eval_rounded, sample_size, tag=ci_tag)
    return out


def _min_max_entry(pops: list[dict], getter) -> dict:
    lo = min(pops, key=lambda p: getter(p["global_unevaluable"]))
    hi = max(pops, key=lambda p: getter(p["global_unevaluable"]))
    return {
        "min": {"value": getter(lo["global_unevaluable"]), "population": lo["population"]},
        "max": {"value": getter(hi["global_unevaluable"]), "population": hi["population"]},
    }


def _print_ci_summary(pops: list[dict]) -> None:
    print(f"\n10,000-replicate binomial chromosome-sampling 95% CI on >=1 evaluable allele ({len(pops)} populations):")
    print(f"{'population':56s} {'n':>9s} {'eval13':>7s} {'95% CI':>17s}")
    for p in pops:
        g = p["global_unevaluable"]
        ci = g["evaluable_13_hwe_ci95"]
        print(f"{p['population'][:56]:56s} {p['sample_size']:9d} {100*g['evaluable_13_hwe']:6.2f}% "
              f"[{100*ci[0]:5.2f}%, {100*ci[1]:5.2f}%]")


def _update_ci_json(json_path: str) -> int:
    if not os.path.isfile(json_path):
        raise SystemExit(f"ERROR: missing JSON for --update-ci: {json_path}")
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    for p in data["populations"]:
        g = p["global_unevaluable"]
        tag = p.get("afnd_population_id") or p["population"]
        g["evaluable_13_hwe_ci95"] = binomial_hwe_ci95(
            g["locus_freq_sum_evaluable"], int(p["sample_size"]), tag=tag
        )
    data["evaluable_13_ci_note"] = (
        "95% binomial chromosome-sampling CI (2n chromosomes per locus, 10,000 replicates, "
        "seed 17; frequency sampling error only, ignoring LD)"
    )
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    _print_ci_summary(data["populations"])
    print(f"\nupdated CI in: {json_path}")
    return 0


def _check_json(json_path: str) -> int:
    if not os.path.isfile(json_path):
        print(f"ERROR: missing JSON: {json_path}", file=sys.stderr)
        return 1
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    pops = data.get("populations", [])
    if len(pops) != 18:
        print(f"ERROR: expected 18 populations in {json_path}, found {len(pops)}", file=sys.stderr)
        return 1
    luo = None
    for p in pops:
        g = p["global_unevaluable"]
        if "evaluable_13_hwe_ci95" not in g:
            print(f"ERROR: missing evaluable_13_hwe_ci95 for {p['population']}", file=sys.stderr)
            return 1
        tag = p.get("afnd_population_id") or p["population"]
        exp_ci = binomial_hwe_ci95(g["locus_freq_sum_evaluable"], int(p["sample_size"]), tag=tag)
        if g["evaluable_13_hwe_ci95"] != exp_ci:
            print(f"ERROR: CI mismatch for {p['population']}: {g['evaluable_13_hwe_ci95']} != {exp_ci}", file=sys.stderr)
            return 1
        if "Kenya Luo" in p["population"]:
            luo = (g["evaluable_13_hwe"], exp_ci)
    luo_str = (
        f"; Kenya Luo={luo[0]*100:.2f}% [{luo[1][0]*100:.2f}%, {luo[1][1]*100:.2f}%]"
        if luo else ""
    )
    print(f"OK: {json_path} verified (18 populations, 10,000-rep binomial 95% CIs{luo_str}).")
    return 0


def main() -> int:
    default_json = os.path.join(ROOT, "paper", "tools", "data", "afnd_carrier_rates.json")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="AFND allele frequencies CSV (outside repo)")
    ap.add_argument("--json", help="output JSON path when running --csv")
    ap.add_argument("--update-ci", nargs="?", const=default_json,
                    help="recompute 10,000-rep binomial 95% CIs offline on an existing JSON")
    ap.add_argument("--check", nargs="?", const=default_json,
                    help="verify committed 95% CIs in JSON offline")
    a = ap.parse_args()

    if a.csv and a.update_ci:
        raise SystemExit("ERROR: --csv and --update-ci are mutually exclusive")
    if a.check:
        return _check_json(a.check)
    if a.update_ci:
        return _update_ci_json(a.update_ci)
    if not (a.csv and a.json):
        raise SystemExit("ERROR: pass either (--csv AND --json), --update-ci, or --check")

    strict_path = os.path.join(ROOT, "paper", "tools", "data", "hla_coverage_strict.json")
    with open(strict_path, encoding="utf-8") as fh:
        strict = json.load(fh)
    unevaluable = strict["unevaluable_alleles"]
    evaluable = strict["evaluable_alleles"]
    global_evaluable = sorted({allele for bench in strict["per_benchmark"].values() for allele in bench})
    assert len(global_evaluable) == 13, (len(global_evaluable), global_evaluable)
    global_evaluable_set = set(global_evaluable)

    tr = load_population_freq(os.path.join(ROOT, "immuni-tcr-v2", "backend", "src", "core", "features", "hla.py"))
    order = sorted(unevaluable, key=lambda x: -tr[x])  # Turkey ranking, as in hla_coverage_sensitivity.py
    sets = {
        "unevaluable_13": unevaluable,
        "after_fix_top3": order[3:],
        "after_fix_top6": order[6:],
        "a0201_only": ["HLA-A*02:01"],
        "evaluable_9": evaluable,
    }
    # sanity: reproduces the published Turkey figures from the repository frequency table
    check = {k: round(hw_carrier(v, tr), 4) for k, v in sets.items()}
    assert abs(check["unevaluable_13"] - 0.8537) < 5e-4, check
    tr_global = global_unevaluable_stats(tr, global_evaluable_set)
    assert abs(tr_global["abc_hwe"] - 0.8537) < 5e-4, tr_global
    assert abs(tr_global["abc_fh_lower"] - 0.6343) < 5e-4, tr_global
    print("Turkey (repo table):", check)
    print("Turkey (global check):", {
        "abc_hwe": tr_global["abc_hwe"],
        "abc_fh_lower": tr_global["abc_fh_lower"],
        "abc_fh_locus": tr_global["abc_fh_locus"],
        "ab_hwe": tr_global["ab_hwe"],
        "ab_fh_lower": tr_global["ab_fh_lower"],
    })

    freq = defaultdict(dict)
    meta = {}
    with open(a.csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            name = r["population"].replace("\ufffd", "a")
            m = re.match(r"^(?:HLA-)?([ABC])\*(\d+):(\d+)", r["allele"])
            if not m:
                continue
            key = f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}"  # 3/4-field names collapse to two fields, frequencies add
            freq[name][key] = freq[name].get(key, 0.0) + float(r["allele_frequency"])
            pid = re.search(r"population ID (\d+)", r["source_url_or_citation"])
            meta[name] = {"sample_size": int(r["sample_size"]), "afnd_population_id": pid.group(1) if pid else None}

    pops = []
    for name, f in freq.items():
        pid = meta[name]["afnd_population_id"] or name
        entry = {"population": name, **meta[name],
                 "alleles_in_table": len(f),
                 "carrier": {k: round(hw_carrier(v, f), 4) for k, v in sets.items()},
                 "global_unevaluable": global_unevaluable_stats(
                     f, global_evaluable_set, sample_size=meta[name]["sample_size"], ci_tag=pid
                 )}
        low = name.lower()
        if "proxy for turkey" in low:
            entry["label"] = "PROXY: Turkish-origin bone-marrow donors in Germany; AFND has no two-field Turkey study"
        if "moscow sample" in low:
            entry["label"] = "DIASPORA: sample drawn in Moscow, not a sample of the country"
        pops.append(entry)
    pops.sort(key=lambda x: -x["carrier"]["unevaluable_13"])

    global_summary = {
        metric: _min_max_entry(pops, lambda g, m=metric: g[m])
        for metric in ("abc_hwe", "abc_fh_lower", "ab_hwe", "ab_fh_lower", "evaluable_13_hwe")
    }
    min_locus = {}
    for locus in LOCI:
        low_pop = min(pops, key=lambda p, loc=locus: p["global_unevaluable"]["locus_freq_sum_all"][loc])
        min_locus[locus] = {
            "value": low_pop["global_unevaluable"]["locus_freq_sum_all"][locus],
            "population": low_pop["population"],
        }
    global_summary["min_locus_freq_sum_all"] = min_locus

    out = {
        "generated_by": "paper/tools/afnd_carrier_rates.py",
        "formula": "intra-locus Hardy-Weinberg: 1 - prod_L (1 - u_L)^2, hw_carrier() from lab/scripts/hla_population_coverage.py",
        "panels": sets,
        "panels_note": "Allele sets are fixed from the Turkey analysis and its Turkey-based ranking; only frequencies change.",
        "turkey_repo_table_check": check,
        "global_evaluable_13": global_evaluable,
        "global_formula_note": (
            "Direct sum over each population's own reported 2-field alleles outside the global 13 strictly evaluable alleles E_eval: "
            "u_{k,L} = min(1, sum_{a in L, a not in E_eval} f_{k,a}). Intra-locus HWE carrier probability is "
            "1 - prod_L (1 - u_{k,L})^2; LD-independent single-locus Frechet-Hoeffding lower bound is max_L (1 - (1 - u_{k,L})^2). "
            "Because HLA-C contains only one globally evaluable allele (HLA-C*08:02), both ABC metrics and an HLA-A+B sensitivity variant "
            "(ab_hwe, ab_fh_lower) are reported."
        ),
        "evaluable_13_ci_note": (
            "95% binomial chromosome-sampling CI (2n chromosomes per locus, 10,000 replicates, "
            "seed 17; frequency sampling error only, ignoring LD)"
        ),
        "turkey_repo_table_global_check": tr_global,
        "global_summary": global_summary,
        "citation": CITATION,
        "source": "Allele Frequency Net Database via its public API, queried 2026-12-11; raw tables are not redistributed here.",
        "populations": pops,
    }
    with open(a.json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"\n{'population':70s} {'n':>8s}  13-unev  fix3  fix6  A*02:01")
    for p in pops:
        c = p["carrier"]
        print(f"{p['population'][:70]:70s} {p['sample_size']:8d}  {100*c['unevaluable_13']:6.1f} {100*c['after_fix_top3']:6.1f} {100*c['after_fix_top6']:5.1f} {100*c['a0201_only']:6.1f}")

    print(f"\nGlobal non-E_eval stats across {len(pops)} AFND populations:")
    print(f"{'population':52s} {'sumA':>6s} {'sumB':>6s} {'sumC':>6s} {'ABC_HWE':>7s} {'ABC_FH':>7s} {'AB_HWE':>7s} {'AB_FH':>7s} {'eval13':>7s}")
    for p in pops:
        g = p["global_unevaluable"]
        s = g["locus_freq_sum_all"]
        print(
            f"{p['population'][:52]:52s} "
            f"{s['HLA-A']:6.3f} {s['HLA-B']:6.3f} {s['HLA-C']:6.3f} "
            f"{100*g['abc_hwe']:6.1f}% {100*g['abc_fh_lower']:6.1f}% "
            f"{100*g['ab_hwe']:6.1f}% {100*g['ab_fh_lower']:6.1f}% {100*g['evaluable_13_hwe']:6.1f}%"
        )

    print("\nGlobal min-max summary:")
    for metric in ("abc_hwe", "abc_fh_lower", "ab_hwe", "ab_fh_lower", "evaluable_13_hwe"):
        mm = global_summary[metric]
        print(
            f"  {metric:17s}: {100*mm['min']['value']:5.1f}% ({mm['min']['population'][:36]})"
            f"  ..  {100*mm['max']['value']:5.1f}% ({mm['max']['population'][:36]})"
        )
    print("  min locus_freq_sum_all:", {k: (v["value"], v["population"][:32]) for k, v in global_summary["min_locus_freq_sum_all"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
