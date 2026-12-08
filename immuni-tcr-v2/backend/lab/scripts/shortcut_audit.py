"""Which question does this document answer: does a TCR-epitope benchmark
contain metadata shortcuts reachable without any model, and is a model
component's gain exploiting such a shortcut or carrying real signal?

A TWO-TEST DIAGNOSTIC PROTOCOL
==============================

TEST 1 -- Trivial baseline audit
    Evaluate the benchmark with no model at all, using scores derived purely
    from metadata: annotation present/absent flags, sequence length, and the
    positive rate of the source database (an oracle).
    Acceptance criterion: the trained model must beat EVERY trivial baseline.
    If it cannot, the benchmark is not fit for evaluating that model.

TEST 2 -- Shortcut-attribution (falsification) test
    Define a per-epitope "shortcut availability": the absolute difference
    between the annotation-completeness rates of the positives and of the
    negatives. Where that difference is large, asking "is it annotated?" gives
    the label away for that epitope, so the shortcut is usable.
    Then correlate that availability with the per-epitope AUROC difference
    between two models.
        r > 0  ->  the component's gain grows with the shortcut: EXPLOITATION SUSPECTED
        r <= 0 ->  the gain concentrates where the shortcut is absent: SHORTCUT-INDEPENDENT

    The shortcut hypothesis predicts r > 0. If the measured r is negative, the
    hypothesis is rejected.

WHY THIS PROTOCOL
    The field knows benchmarks are broken (Lu 2025 Nature Methods; the IMMREP23
    retrospective, 2024 -- a TCR-count baseline that ignores the peptide scored
    AUC_0.1 > 0.7). What has had no constructive answer is the question "given
    that the benchmark is broken, is MY component's gain real?". Test 2 is that
    answer.

LIMITATION -- stated plainly
    Test 2 measures exactly ONE shortcut channel: annotation missingness. Other
    known channels such as epitope frequency, TCR repeat count and
    near-duplicates are NOT in scope. A negative r does not say "there is no
    shortcut"; it says "the shortcut we measured does not explain this gain".

RULE: every number is printed together with the definition that produced it.

Usage:
    python3 shortcut_audit.py --benchmark data/benchmarks/held_out_v1.csv \\
        --model  lab/results/.../categorical_negs_v4_refrozen__held_out_v1.csv \\
        --baseline lab/results/.../combo1__held_out_v1.csv \\
        --compare lab/results/.../categorical_only_v4b__held_out_v1.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import statistics
import sys

from tcr_metrics import (SPEC_REPORTED, SPEC_STRICT, auroc, macro_auroc,
                         pearson, load_rowlevel)

ANNOT_MISSING = {"UNKNOWN", "", "NA", "nan", "None"}


# --- Benchmark loading ---------------------------------------------------------

def load_benchmark(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def group_by_epitope(rows: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        g[r["epitope"]].append(r)
    return dict(g)


# --- TEST 1: trivial baselines ------------------------------------------------

def trivial_scorers(rows: list[dict]) -> list[tuple[str, str, callable]]:
    """(name, definition, scorer). None of these touch a model."""
    pos = collections.Counter()
    tot = collections.Counter()
    for r in rows:
        tot[r["source"]] += 1
        if r["label"] == "1":
            pos[r["source"]] += 1
    src_rate = {s: pos[s] / tot[s] for s in tot}

    out = []
    for col in ("v_gene", "j_gene", "hla"):
        if col in rows[0]:
            out.append((
                f"[{col} annotation MISSING]",
                f"score = 1 if {col} in {{UNKNOWN,...}} else 0  (a single bit)",
                lambda r, c=col: 1.0 if r.get(c, "") in ANNOT_MISSING else 0.0,
            ))
    out.append(("len(CDR3b)", "score = len(cdr3b)  (sequence length, signal-free control)",
                lambda r: float(len(r["cdr3b"]))))
    out.append(("source positive rate (ORACLE)",
                "score = that source's positive rate in the benchmark  (pure metadata)",
                lambda r, m=src_rate: m[r["source"]]))
    return out


def run_test1(bench_rows: list[dict], model_paths: dict[str, str], specs: dict) -> None:
    grp = group_by_epitope(bench_rows)
    print("=" * 78)
    print("TEST 1 -- TRIVIAL BASELINE AUDIT")
    print("=" * 78)
    print("Acceptance criterion: the trained model must beat EVERY trivial baseline.\n")

    rows_out: list[tuple[str, dict, str]] = []
    for name, defn, fn in trivial_scorers(bench_rows):
        vals = {}
        for sname, spec in specs.items():
            g = {ep: [(fn(r), int(r["label"])) for r in rs] for ep, rs in grp.items()}
            vals[sname] = macro_auroc(g, **spec)
        rows_out.append((name, vals, defn))

    for label, path in model_paths.items():
        g, _s, _l = load_rowlevel(path)
        vals = {sn: macro_auroc(g, **sp) for sn, sp in specs.items()}
        rows_out.append((f"MODEL: {label}", vals, path))

    w = max(len(n) for n, _v, _d in rows_out) + 2
    hdr = "".join(f"{sn:>14s}" for sn in specs)
    print(f"{'scorer':{w}s}{hdr}")
    print("-" * (w + 14 * len(specs)))
    for name, vals, _d in rows_out:
        cells = "".join(
            f"{(f'{vals[sn].value:.4f}' if vals[sn].value is not None else '-'):>8s}"
            f"{'/' + str(vals[sn].n_epitopes):>6s}" for sn in specs)
        print(f"{name:{w}s}{cells}")
    print(f"\n  (cell format: macro-AUROC / n_epitopes)")
    for sn, sp in specs.items():
        r = macro_auroc({"x": [(0.0, 0), (1.0, 1)]}, **sp)
        print(f"  {sn:14s} definition: {r.spec}")
    print("\n  definitions:")
    for name, _v, defn in rows_out:
        if not name.startswith("MODEL:"):
            print(f"    {name:34s} {defn}")

    # Evaluate the acceptance criterion
    print("\n  VERDICT:")
    models = [(n, v) for n, v, _d in rows_out if n.startswith("MODEL:")]
    trivs = [(n, v) for n, v, _d in rows_out if not n.startswith("MODEL:")]
    for sn in specs:
        for mn, mv in models:
            if mv[sn].value is None:
                continue
            beaten = [tn for tn, tv in trivs
                      if tv[sn].value is not None and tv[sn].value >= mv[sn].value]
            verdict = "PASS" if not beaten else "FAIL, beaten by: " + ", ".join(beaten)
            print(f"    [{sn}] {mn} -> {verdict}")


# --- TEST 2: shortcut attribution ---------------------------------------------

def shortcut_availability(rows: list[dict], annot_col: str = "v_gene") -> float | None:
    """Per-epitope shortcut availability:
        | (annotated fraction of positives) - (annotated fraction of negatives) |
    0.0 = the shortcut is unusable (both classes in the same annotation state)
    1.0 = the shortcut gives the label away completely
    """
    pos = [r for r in rows if r["label"] == "1"]
    neg = [r for r in rows if r["label"] == "0"]
    if not pos or not neg or annot_col not in rows[0]:
        return None
    fp = sum(1 for r in pos if r.get(annot_col, "") not in ANNOT_MISSING) / len(pos)
    fn = sum(1 for r in neg if r.get(annot_col, "") not in ANNOT_MISSING) / len(neg)
    return abs(fp - fn)


def run_test2(bench_rows: list[dict], path_a: str, path_b: str,
              label_a: str, label_b: str, specs: dict,
              annot_col: str = "v_gene") -> None:
    grp = group_by_epitope(bench_rows)
    ga, _, _ = load_rowlevel(path_a)
    gb, _, _ = load_rowlevel(path_b)
    print("\n" + "=" * 78)
    print(f"TEST 2 -- SHORTCUT ATTRIBUTION: {label_a} vs {label_b}")
    print("=" * 78)
    print(f"shortcut channel : missingness of the '{annot_col}' annotation")
    print(f"availability def : |annotated_pos_rate - annotated_neg_rate|")
    print(f"gain definition  : AUROC({label_a}) - AUROC({label_b}), per epitope")
    print(f"hypothesis       : if the shortcut is exploited, expect r > 0\n")

    for sname, spec in specs.items():
        pts: list[tuple[float, float, str, int, int]] = []
        for ep, rs in grp.items():
            labels = [1 if r["label"] == "1" else 0 for r in rs]
            n_pos, n_neg = sum(labels), len(labels) - sum(labels)
            if n_pos < spec["min_pos"] or n_neg < spec["min_neg"] or n_pos == 0 or n_neg == 0:
                continue
            if ep not in ga or ep not in gb:
                continue
            aa = auroc([s for s, _ in ga[ep]], [y for _, y in ga[ep]])
            ab = auroc([s for s, _ in gb[ep]], [y for _, y in gb[ep]])
            av = shortcut_availability(rs, annot_col)
            if None in (aa, ab, av):
                continue
            pts.append((av, aa - ab, ep, n_pos, n_neg))
        if len(pts) < 4:
            print(f"[{sname}] not enough epitopes (n={len(pts)})")
            continue
        r = pearson([p[0] for p in pts], [p[1] for p in pts])
        pts.sort(key=lambda t: t[0])
        h = len(pts) // 2
        lo = statistics.mean([p[1] for p in pts[:h]])
        hi = statistics.mean([p[1] for p in pts[-h:]])
        verdict = ("SHORTCUT-INDEPENDENT (hypothesis rejected)" if r is not None and r <= 0
                   else "EXPLOITATION SUSPECTED (hypothesis not rejected)")
        print(f"[{sname}]  n={len(pts)} epitopes")
        print(f"  r(shortcut availability, gain) = {r:+.3f}   -> {verdict}")
        print(f"  shortcut-ABSENT half  (availability <= {pts[h-1][0]:.2f}): mean gain {lo:+.4f}")
        print(f"  shortcut-PRESENT half (availability >= {pts[-h][0]:.2f}): mean gain {hi:+.4f}")
        top = sorted(pts, key=lambda t: -t[1])[:5]
        print(f"  top 5 gains (epitope, gain, availability, pos/neg):")
        for av, d, ep, np_, nn in top:
            print(f"     {ep:14s} {d:+.3f}  availability={av:.2f}  {np_}/{nn}")
        print()


# --- Benchmark structure audit ---------------------------------------------------

def run_structure(bench_rows: list[dict]) -> None:
    print("=" * 78)
    print("BENCHMARK STRUCTURE AUDIT")
    print("=" * 78)
    pos = collections.Counter(); tot = collections.Counter(); ann = collections.Counter()
    has_gene = "v_gene" in bench_rows[0]
    for r in bench_rows:
        s = r["source"]; tot[s] += 1
        if r["label"] == "1":
            pos[s] += 1
        if has_gene and r.get("v_gene", "") not in ANNOT_MISSING:
            ann[s] += 1
    print(f"{'source':20s}{'positive':>9s}{'negative':>9s}{'pos_rate':>11s}"
          f"{'annotated':>10s}")
    print("-" * 59)
    single = []
    for s in sorted(tot):
        p, n = pos[s], tot[s] - pos[s]
        if n == 0 or p == 0:
            single.append(s)
        print(f"{s:20s}{p:9d}{n:9d}{p/tot[s]:11.3f}"
              f"{(ann[s]/tot[s] if has_gene else float('nan')):10.3f}")
    print(f"\n  {len(single)}/{len(tot)} sources are SINGLE-CLASS: {', '.join(single)}")
    print("  -> if source identity correlates with the label, every feature that")
    print("     carries a source trace carries label information. Test 1 measures that.")
    if has_gene:
        # THREE-WAY breakdown. The distinction is critical: in this project,
        # counting the empty string and 'UNKNOWN' as the same thing FLIPPED the
        # sign of test 2 (r=-0.655 -> r=+0.764). An empty string is the ABSENCE
        # of annotation and is reported as its own category.
        def cat(v: str) -> str:
            if v == "":
                return "EMPTY"
            return "UNKNOWN" if v == "UNKNOWN" else "REAL_GENE"
        c = collections.Counter((cat(r.get("v_gene", "")), r["label"]) for r in bench_rows)
        print(f"\n  v_gene annotation state (THREE-WAY -- empty string is its own category):")
        print(f"    {'state':12s}{'positive':>9s}{'negative':>9s}{'pos_rate':>11s}")
        for k in ("REAL_GENE", "UNKNOWN", "EMPTY"):
            p, n = c[(k, "1")], c[(k, "0")]
            if p + n:
                flag = ""
                if p and not n:
                    flag = "   <- POSITIVE ONLY: the presence of annotation gives the label away"
                elif n and not p:
                    flag = "   <- NEGATIVE ONLY"
                print(f"    {k:12s}{p:9d}{n:9d}{p/(p+n):11.3f}{flag}")
        if c[("REAL_GENE", "0")] == 0 and c[("REAL_GENE", "1")] > 0:
            print("\n    WARNING: there is NO negative row carrying a real gene annotation.")
            print("    On this benchmark the genuine binding signal of the V/J gene")
            print("    CANNOT BE MEASURED: no annotation-complete subset can be built.")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True,
                    help="benchmark CSV with labels and metadata (v_gene/hla/source)")
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                    help="trained-model predictions to feed into test 1")
    ap.add_argument("--compare", nargs=2, action="append", default=[],
                    metavar=("LABEL_A=PATH", "LABEL_B=PATH"),
                    help="test 2: attribute the gain from A to B against the shortcut")
    ap.add_argument("--annot-col", default="v_gene",
                    help="the annotation column to use as the shortcut channel")
    ap.add_argument("--spec", default="both", choices=("reported", "strict", "both"),
                    help="macro-AUROC definition (see tcr_metrics.py)")
    a = ap.parse_args(argv)

    specs = {}
    if a.spec in ("reported", "both"):
        specs[">=1poz"] = SPEC_REPORTED
    if a.spec in ("strict", "both"):
        specs[">=5poz"] = SPEC_STRICT

    bench = load_benchmark(a.benchmark)
    print(f"benchmark: {a.benchmark}  ({len(bench)} rows)\n")
    run_structure(bench)

    def split(kv: str) -> tuple[str, str]:
        if "=" not in kv:
            raise SystemExit(f"--model/--compare must have the form 'LABEL=PATH': {kv}")
        k, v = kv.split("=", 1)
        return k, v

    models = dict(split(m) for m in a.model)
    if models:
        run_test1(bench, models, specs)
    for pair in a.compare:
        (la, pa), (lb, pb) = split(pair[0]), split(pair[1])
        run_test2(bench, pa, pb, la, lb, specs, a.annot_col)

    print("=" * 78)
    print("LIMITATION: test 2 measures the annotation-missingness channel only.")
    print("The epitope-frequency, TCR-repeat-count and near-duplicate channels are")
    print("OUT OF SCOPE. A negative r does not say 'there is no shortcut'; it says")
    print("'the measured shortcut does not explain this gain'.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
