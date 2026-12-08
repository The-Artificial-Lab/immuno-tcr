"""Question this document answers: is the difference between two scoring runs
statistically distinguishable from zero?

WHY THIS IS A SEPARATE TOOL
    Subtracting two macro-AUROCs and saying "the difference is +0.007" is not
    enough; if that difference cannot be told apart from noise, there is no
    claim. This script runs a paired comparison (same epitopes, same rows) and
    prints three things together:
      - the paired per-epitope difference and its mean
      - a bootstrap 95% confidence interval (resampling epitopes)
      - a permutation p-value (flipping each epitope's run label at random --
        a paired sign test)
    It also reports a label-permutation null band for each run ON ITS OWN:
    "is this macro-AUROC distinguishable from chance at all".

RULE
    Every number is printed together with the definition that produced it. The
    macro-AUROC definition comes from `tcr_metrics.py` by name
    (SPEC_REPORTED / SPEC_STRICT).

Usage:
    python3 lab/scripts/compare_runs.py \
        --a "v4=lab/results/.../v4__annot_balanced_v2.csv" \
        --b "v4_nogene=lab/results/.../v4_nogene__annot_balanced_v2.csv" \
        --baseline-csv data/benchmarks/annotation_balanced_v2.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import statistics
import sys

from tcr_metrics import (SPEC_REPORTED, SPEC_STRICT, auroc, load_rowlevel,
                         macro_auroc)


def per_epitope(groups: dict, min_pos: int, min_neg: int) -> dict[str, float]:
    out = {}
    for ep, rows in groups.items():
        lb = [y for _s, y in rows]
        p, n = sum(lb), len(lb) - sum(lb)
        if p < min_pos or n < min_neg or p == 0 or n == 0:
            continue
        a = auroc([s for s, _y in rows], lb)
        if a is not None:
            out[ep] = a
    return out


def null_band(groups: dict, spec: dict, n_perm: int, seed: int) -> tuple[float, float, float]:
    """Null macro-AUROC distribution from shuffling labels within each epitope."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n_perm):
        shuffled = {}
        for ep, rows in groups.items():
            lb = [y for _s, y in rows]
            rng.shuffle(lb)
            shuffled[ep] = [(s, y) for (s, _o), y in zip(rows, lb)]
        m = macro_auroc(shuffled, **spec)
        if m.value is not None:
            vals.append(m.value)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return statistics.mean(vals), lo, hi


def paired(a: dict[str, float], b: dict[str, float], n_boot: int,
           n_perm: int, seed: int) -> dict:
    shared = sorted(set(a) & set(b))
    d = [a[e] - b[e] for e in shared]
    if len(d) < 4:
        return {"n": len(d)}
    rng = random.Random(seed)
    obs = statistics.mean(d)
    boots = []
    for _ in range(n_boot):
        s = [d[rng.randrange(len(d))] for _ in range(len(d))]
        boots.append(statistics.mean(s))
    boots.sort()
    # paired sign permutation: flip the sign of the difference at each epitope
    cnt = 0
    for _ in range(n_perm):
        s = statistics.mean([x if rng.random() < 0.5 else -x for x in d])
        if abs(s) >= abs(obs):
            cnt += 1
    return {
        "n": len(d), "mean": obs,
        "ci_lo": boots[int(0.025 * n_boot)], "ci_hi": boots[int(0.975 * n_boot)],
        "p": (cnt + 1) / (n_perm + 1),
        "won": sum(1 for x in d if x > 0), "lost": sum(1 for x in d if x < 0),
        "largest": sorted(zip(d, shared), reverse=True)[:5],
        "smallest": sorted(zip(d, shared))[:5],
    }


def baselines(path: str, spec: dict) -> dict[str, float]:
    """Model-free baselines -- the bar the model has to CLEAR."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    byep = collections.defaultdict(list)
    for r in rows:
        byep[r["epitope"]].append(r)
    canon = {e: collections.Counter(r["hla"] for r in rs if r["label"] == "1").most_common(1)[0][0]
             for e, rs in byep.items() if any(r["label"] == "1" for r in rs)}

    def lev(x: str, y: str) -> int:
        if x == y:
            return 0
        if len(x) < len(y):
            x, y = y, x
        prev = list(range(len(y) + 1))
        for i, cx in enumerate(x, 1):
            cur = [i]
            for j, cy in enumerate(y, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
            prev = cur
        return prev[-1]

    out = {}
    for name, fn in (
        ("HLA-canonical-allele rule",
         lambda r, e: 1.0 if r["hla"] == canon.get(e) else 0.0),
        ("len(CDR3b) (no-signal control)",
         lambda r, e: float(len(r["cdr3b"]))),
    ):
        g = {e: [(fn(r, e), int(r["label"])) for r in rs] for e, rs in byep.items()}
        m = macro_auroc(g, **spec)
        out[name] = m.value
    # sequence similarity (leave-one-out nearest binder)
    #
    # CAREFUL -- this baseline needs AT LEAST 2 POSITIVES. For an epitope with a
    # single positive, leave-one-out is UNDEFINED: that positive has no other
    # positive to compare against (its score collapses to 0.0) while the
    # negatives are compared against that single positive and score >0, so the
    # AUROC comes out mechanically at 0.0. In the v2 set 35 of 95 epitopes (37%)
    # have a single positive; including them drops the baseline from 0.59 to
    # 0.35 and invites the WRONG reading "negatives look more like binders".
    # This mistake made it into both this tool and a GPU session once (0.350 was
    # reported).
    g = {}
    skipped_1pos = 0
    for e, rs in byep.items():
        pos = [r["cdr3b"] for r in rs if r["label"] == "1"]
        if len(pos) < 2:
            skipped_1pos += 1
            continue
        g[e] = [(max((1 - lev(r["cdr3b"], p) / max(len(r["cdr3b"]), len(p))
                      for p in pos if p != r["cdr3b"]), default=0.0),
                 int(r["label"])) for r in rs]
    m = macro_auroc(g, **spec)
    out[f"sequence similarity (>=2 pos; {skipped_1pos} single-positive epitopes skipped, n={m.n_epitopes})"] = m.value
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, metavar="LABEL=PATH")
    ap.add_argument("--b", required=True, metavar="LABEL=PATH")
    ap.add_argument("--baseline-csv", default=None,
                    help="benchmark CSV used for the model-free baselines")
    ap.add_argument("--spec", default="reported", choices=("reported", "strict"))
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    spec = SPEC_REPORTED if a.spec == "reported" else SPEC_STRICT
    spec_name = "SPEC_REPORTED" if a.spec == "reported" else "SPEC_STRICT"
    (la, pa), (lb, pb) = (x.split("=", 1) for x in (a.a, a.b))

    ga, _, _ = load_rowlevel(pa)
    gb, _, _ = load_rowlevel(pb)
    ma, mb = macro_auroc(ga, **spec), macro_auroc(gb, **spec)

    print("=" * 74)
    print(f"COMPARISON  ({spec_name}: {ma.spec})")
    print("=" * 74)
    print(f"{la:22s} macro-AUROC = {ma.value:.4f}  (n={ma.n_epitopes})")
    print(f"{lb:22s} macro-AUROC = {mb.value:.4f}  (n={mb.n_epitopes})")

    print(f"\nNULL BAND ({a.n_perm} label permutations, within epitope):")
    above_null: dict[str, bool] = {}
    for lbl, g in ((la, ga), (lb, gb)):
        mu, lo, hi = null_band(g, spec, a.n_perm, a.seed)
        m = macro_auroc(g, **spec).value
        above_null[lbl] = m > hi
        verdict = "DISTINGUISHABLE FROM CHANCE" if m > hi else "INSIDE THE NULL BAND -- no signal"
        print(f"  {lbl:20s} null mean={mu:.4f}  95% band=[{lo:.4f}, {hi:.4f}]  "
              f"observed={m:.4f}  -> {verdict}")
    # Power warning: when the band is wide, "no signal" means "not visible at
    # this set's resolution", NOT "exactly zero".
    _, _lo, _hi = null_band(ga, spec, max(100, a.n_perm // 5), a.seed + 1)
    band_w = _hi - _lo
    if band_w > 0.06:
        print(f"\n  POWER WARNING: the null band is {band_w:.3f} wide. This set CANNOT")
        print(f"  see a true effect smaller than {band_w/2:.3f}. Here 'no signal' means")
        print("  'not distinguishable from chance at this set's resolution', NOT")
        print("  'exactly zero'. The band is mainly this wide because there are too few")
        print("  positives per epitope -- aim for >=5 positives per epitope.")

    pe_a = per_epitope(ga, spec["min_pos"], spec["min_neg"])
    pe_b = per_epitope(gb, spec["min_pos"], spec["min_neg"])
    r = paired(pe_a, pe_b, a.n_boot, a.n_perm, a.seed)
    print(f"\nPAIRED DIFFERENCE ({la} - {lb}), per epitope:")
    if r["n"] < 4:
        print(f"  not enough shared epitopes (n={r['n']})")
    else:
        sig = "NOT DISTINGUISHABLE FROM ZERO" if r["ci_lo"] <= 0 <= r["ci_hi"] else "SIGNIFICANT"
        print(f"  n={r['n']} epitopes   mean difference = {r['mean']:+.4f}")
        print(f"  bootstrap 95% CI = [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]   -> {sig}")
        print(f"  permutation p = {r['p']:.3f}   ({la} ahead on {r['won']} epitopes, "
              f"behind on {r['lost']})")
        print(f"  5 largest differences:")
        for d, e in r["largest"]:
            print(f"     {e:16s} {d:+.4f}")
        print(f"  5 smallest differences:")
        for d, e in r["smallest"]:
            print(f"     {e:16s} {d:+.4f}")

    if a.baseline_csv:
        print(f"\nMODEL-FREE BASELINES ({a.baseline_csv}):")
        bl = baselines(a.baseline_csv, spec)
        for name, v in sorted(bl.items(), key=lambda kv: -(kv[1] or 0)):
            print(f"  {name:38s} {v:.4f}")
        bar = next((v for k, v in bl.items() if k.startswith("sequence similarity")), None)
        if bar is not None:
            print(f"\n  BAR THE MODEL HAS TO CLEAR = {bar:.4f} (sequence similarity)")
            for lbl, m in ((la, ma.value), (lb, mb.value)):
                # A number that sits INSIDE the null band "clearing" another
                # number means NOTHING. This line was printed wrongly once
                # (v4 0.5457 vs bar 0.5417 -> it said "CLEARED", even though
                # 0.5457 was inside the null band [.., 0.5478]). It is now
                # compared against chance first, and against the bar only if it
                # gets past that.
                if not above_null.get(lbl, False):
                    print(f"    {lbl:20s} {m:.4f}  -> NOT COMPARABLE "
                          "(the number is inside the null band; a value that cannot be "
                          "told apart from chance cannot 'clear' the bar)")
                else:
                    print(f"    {lbl:20s} {m:.4f}  -> "
                          f"{'CLEARED' if m > bar else 'NOT CLEARED'}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
