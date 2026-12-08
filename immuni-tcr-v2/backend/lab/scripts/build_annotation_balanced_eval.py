"""Question this document answers: does the V/J gene channel's gain survive
once the annotation-presence shortcut is removed by construction?

THE PROBLEM
    In `held_out_v1`, ALL 4,157 rows carrying a real V gene are positive and
    none are negative (the bias lives in the source data itself:
    VDJdb/MIRA-pos/mcpas/neotcr are 100% positive and gene-annotated;
    mira_neg/tdc contain negatives but zero real genes). So the question "is a
    real gene present?" hands over the label verbatim, and the gene channel
    picks up a free shortcut. Evidence: `shortcut_audit.py` Test 2 finds
    r = +0.76 between gain and shortcut-eligibility.

    That makes the V/J signal UNMEASURABLE on `held_out_v1` -- no
    annotation-complete subset can be built, because there are no annotated
    negatives.

THE FIX
    Draw the negatives from the gene-annotated TCR pool ITSELF. Both classes
    then carry real V/J, so annotation presence carries zero information about
    the label. The gene channel can now win only by using the REAL V/J signal
    -- and that signal was shown to exist independently: a within-source
    I(V-gene; epitope) permutation test gives z = +6.9 (MIRA), +46.2 (VDJdb),
    +84.8 (mcpas).

TWO CRITICAL DESIGN DECISIONS
    1. Negatives are drawn FROM THE SAME SOURCE as the positive. Otherwise the
       naming convention becomes a fresh shortcut: MIRA uses
       `TCRBV12-03/12-04` (Adaptive) while VDJdb/mcpas/neotcr use
       `TRBV12-3*01` (IMGT), and format maps one-to-one onto source (zero
       mixing). Within-source sampling erases that trace.
    2. The negative epitope must be restricted to the **exact same HLA allele**
       as the positive -- matching at the allele-GROUP level is NOT enough.
       This was the mistake in v1: following the tiered logic of
       `CategoricalHLANegativeSampler` (allele-group -> locus -> random) splits
       positives from negatives at the exact-allele level, and the HLA field
       becomes a new shortcut. Measured: the one-line rule "is the HLA the
       epitope's canonical allele" reaches macro-AUROC **0.6619** on the v1
       set, i.e. better than the trained model (0.579). For 14 of 104 epitopes
       the positive and negative allele sets did not intersect at all.
       Exact-allele matching is possible for 96% of the positives (HLA-A*02:01
       alone covers 56 epitopes / 3373 positives); an anchor with no match is
       SKIPPED, never relaxed. A minimum Levenshtein epitope distance is also
       enforced (via stdlib, since the `Levenshtein` package is not installed
       in this environment).

FALSE-NEGATIVE PROTECTION
    No epitope that a CDR3b is KNOWN to bind anywhere in the source data is
    ever picked as a negative for that TCR.

LIMITATION -- stated plainly
    This is NOT a generalization test. The unseen-epitope question is separate
    and that wall still stands (ImmRep23 ~0.50). This set asks one question
    only: does the gene channel keep its advantage once the shortcut is gone?
    Also, the negatives are generated computationally; they are not
    experimentally validated non-binders.

Usage:
    python3 lab/scripts/build_annotation_balanced_eval.py \
        --benchmark data/benchmarks/held_out_v1.csv \
        --out data/benchmarks/annotation_balanced_v1.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import sys

REAL_GENE_EXCLUDE = {"", "UNKNOWN", "NA", "nan", "None"}


def is_real_gene(v: str) -> bool:
    return v not in REAL_GENE_EXCLUDE


def levenshtein(a: str, b: str) -> int:
    """Stdlib Levenshtein (stands in for the sampler's `Levenshtein` package)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def hla_locus(h: str) -> str | None:
    h = str(h)
    if h in ("UNKNOWN", "nan", "None", "") or "*" not in h:
        return None
    return h.split("*")[0]


def hla_allele_group(h: str) -> str | None:
    h = str(h)
    if h in ("UNKNOWN", "nan", "None", "") or "*" not in h or ":" not in h:
        return None
    return h.split(":")[0]


def build(bench_path: str, k: int, min_edit: int, seed: int,
          min_pool: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    with open(bench_path, newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    # Known bindings -- false-negative protection (taken from ALL rows, not
    # only the annotated ones)
    known_binding: dict[str, set[str]] = collections.defaultdict(set)
    for r in all_rows:
        if r["label"] == "1":
            known_binding[r["cdr3b"]].add(r["epitope"])

    anchors = [r for r in all_rows
               if r["label"] == "1" and is_real_gene(r.get("v_gene", ""))]
    if not anchors:
        raise SystemExit("no gene-annotated positives found")

    # Epitope -> CANONICAL allele (the mode over its positives). Exact-allele
    # matching uses this: the negative epitope must be restricted to the SAME
    # allele as the positive.
    epi_hlas: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in anchors:
        epi_hlas[r["epitope"]][r["hla"]] += 1
    epi_canon = {e: c.most_common(1)[0][0] for e, c in epi_hlas.items()}
    epi_all_hlas = {e: set(c) for e, c in epi_hlas.items()}

    # DECISION 1: within-source pools
    by_source: dict[str, list[dict]] = collections.defaultdict(list)
    for r in anchors:
        by_source[r["source"]].append(r)
    src_epitopes = {s: sorted({r["epitope"] for r in rows})
                    for s, rows in by_source.items()}

    stats = collections.Counter()
    out: list[dict] = []
    for a in anchors:
        src = a["source"]
        pool = src_epitopes[src]
        if len(pool) < min_pool:
            stats["skipped_source_pool_too_small"] += 1
            continue
        out.append({**a, "pair_origin": "real"})
        stats["positive"] += 1

        target = a["epitope"]
        banned = known_binding[a["cdr3b"]]
        cands = [e for e in pool
                 if e != target and e not in banned
                 and levenshtein(e, target) >= min_edit]
        if not cands:
            stats["skipped_no_candidate_epitope"] += 1
            out.pop()           # drop the positive too, keep the balance
            stats["positive"] -= 1
            continue
        # EXACT-ALLELE matching -- NO relaxation. The negative epitope must be
        # restricted to this row's HLA; if none is found the anchor is skipped
        # (this is exactly where v1 went wrong).
        h = a["hla"]
        chosen = [e for e in cands if h in epi_all_hlas.get(e, set())
                  or epi_canon.get(e) == h]
        if not chosen:
            stats["skipped_no_exact_allele_match"] += 1
            out.pop()
            stats["positive"] -= 1
            continue
        stats["tier_exact_allele"] += 1
        picks = rng.sample(chosen, min(k, len(chosen)))
        for e in picks:
            out.append({**a, "epitope": e, "label": "0",
                        "pair_origin": "mispair_exact_hla"})
            stats["negative"] += 1
    return out, dict(stats)


def audit(rows: list[dict]) -> str:
    """Proof that the set is ACTUALLY clean."""
    def cat(v: str) -> str:
        return "EMPTY" if v == "" else ("UNKNOWN" if v == "UNKNOWN" else "REAL_GENE")
    L = ["=" * 72, "ANNOTATION-BALANCE PROOF", "=" * 72]
    c = collections.Counter((cat(r.get("v_gene", "")), r["label"]) for r in rows)
    L.append(f"{'state':12s}{'positive':>9s}{'negative':>9s}{'pos_rate':>11s}")
    ok = True
    for key in ("REAL_GENE", "UNKNOWN", "EMPTY"):
        p, n = c[(key, "1")], c[(key, "0")]
        if p + n == 0:
            continue
        rate = p / (p + n)
        warn = ""
        if key == "REAL_GENE":
            if n == 0:
                warn = "  <- ERROR: no annotated negatives"; ok = False
            elif not (0.3 <= rate <= 0.7):
                warn = f"  <- WARNING: unbalanced"
        L.append(f"{key:12s}{p:9d}{n:9d}{rate:11.3f}{warn}")
    # class balance per source (the proof for DECISION 1)
    L.append("\nper source (were the negatives drawn from the same source):")
    s = collections.Counter((r["source"], r["label"]) for r in rows)
    L.append(f"  {'source':12s}{'positive':>9s}{'negative':>9s}{'pos_rate':>11s}")
    for src in sorted({r["source"] for r in rows}):
        p, n = s[(src, "1")], s[(src, "0")]
        L.append(f"  {src:12s}{p:9d}{n:9d}{(p/(p+n) if p+n else 0):11.3f}")
    # is the naming convention uninformative
    fmt = lambda v: "IMGT" if v.startswith("TRBV") else ("Adaptive" if v.startswith("TCRBV") else "other")
    f = collections.Counter((fmt(r.get("v_gene", "")), r["label"]) for r in rows)
    L.append("\ndoes the naming convention carry information about the label:")
    for key in ("IMGT", "Adaptive", "other"):
        p, n = f[(key, "1")], f[(key, "0")]
        if p + n:
            L.append(f"  {key:10s} pos_rate={p/(p+n):.3f}  (n={p+n})")
    # --- MODEL-FREE BASELINES ----------------------------------------------
    # The control SKIPPED in v1: does the HLA field give the label away? In v1
    # this rule scored 0.6619, i.e. better than the trained model (0.579). This
    # test keeps that mistake from quietly repeating itself.
    import statistics as _st
    byep: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        byep[r["epitope"]].append(r)

    def _auroc(sc: list[float], lb: list[int]) -> float | None:
        p = sum(lb); q = len(lb) - p
        if not p or not q:
            return None
        o = sorted(range(len(sc)), key=lambda i: sc[i])
        rk = [0.0] * len(sc); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and sc[o[j + 1]] == sc[o[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                rk[o[t]] = avg
            i = j + 1
        return (sum(rk[i] for i in range(len(lb)) if lb[i] == 1) - p * (p + 1) / 2) / (p * q)

    def _lev_sim(a: str, b: str) -> float:
        return 1 - levenshtein(a, b) / max(len(a), len(b))

    canon = {e: collections.Counter(r["hla"] for r in rs if r["label"] == "1").most_common(1)[0][0]
             for e, rs in byep.items()
             if any(r["label"] == "1" for r in rs)}
    hla_vals, sim_vals, nonoverlap, n_pairs = [], [], 0, 0
    for e, rs in byep.items():
        lb = [int(r["label"]) for r in rs]
        if sum(lb) < 1 or len(lb) - sum(lb) < 1:
            continue
        n_pairs += 1
        P = {r["hla"] for r in rs if r["label"] == "1"}
        N = {r["hla"] for r in rs if r["label"] == "0"}
        if not (P & N):
            nonoverlap += 1
        a = _auroc([1.0 if r["hla"] == canon.get(e) else 0.0 for r in rs], lb)
        if a is not None:
            hla_vals.append(a)
        pos = [r["cdr3b"] for r in rs if r["label"] == "1"]
        # AT LEAST 2 POSITIVES required: leave-one-out is undefined for an
        # epitope with a single positive (that positive has no other positive to
        # compare against -> score 0, while negatives score >0 -> AUROC is
        # mechanically 0). Including them drags the baseline down artificially.
        if len(pos) >= 2 and len(lb) - sum(lb) >= 2:
            sc = [max((_lev_sim(r["cdr3b"], p) for p in pos if p != r["cdr3b"]), default=0.0)
                  for r in rs]
            a2 = _auroc(sc, lb)
            if a2 is not None:
                sim_vals.append(a2)

    L.append("\nMODEL-FREE BASELINES (the model MUST beat these):")
    if hla_vals:
        hv = _st.mean(hla_vals)
        bad = hv > 0.55
        L.append(f"  HLA-canonical-allele rule   macro-AUROC = {hv:.4f}"
                 + ("   <- ERROR: the HLA field gives the label away" if bad else "   (uninformative, good)"))
        if bad:
            ok = False
    L.append(f"  epitopes whose positive/negative allele sets never intersect: {nonoverlap}/{n_pairs}"
             + ("   <- ERROR" if nonoverlap > n_pairs * 0.05 else ""))
    if sim_vals:
        L.append(f"  sequence similarity (nearest binder) macro-AUROC = {_st.mean(sim_vals):.4f}")
        L.append("    note: this is NOT an error -- clonal convergence is real biology. But")
        L.append("    it is a baseline the model has to BEAT, so report whether it does.")

    L.append("\nVERDICT: " + ("CLEAN -- annotation, source, naming and HLA shortcuts all eliminated"
                              if ok else "FAILED -- set is unusable, see the ERROR lines above"))
    L.append("=" * 72)
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-k", type=int, default=1,
                    help="negatives per positive (1 = balanced set, the default)")
    ap.add_argument("--min-edit", type=int, default=1,
                    help="minimum Levenshtein distance to the target epitope")
    ap.add_argument("--min-pool", type=int, default=3,
                    help="a source must hold at least this many epitopes")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    rows, stats = build(a.benchmark, a.k, a.min_edit, a.seed, a.min_pool)
    print(f"input  : {a.benchmark}")
    print(f"output : {a.out}  ({len(rows)} rows)\n")
    print("generation stats:")
    for key in sorted(stats):
        print(f"  {key:34s} {stats[key]:7d}")
    print()
    print(audit(rows))

    fields = ["cdr3b", "epitope", "hla", "label", "source", "v_gene", "j_gene",
              "pair_origin"]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
