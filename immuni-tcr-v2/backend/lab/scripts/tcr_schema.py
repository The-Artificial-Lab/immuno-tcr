#!/usr/bin/env python3
"""Maps TCR-epitope tables from different sources onto one schema.

Why this is needed
------------------
Every published dataset uses its own column names:

    ours       NetTCR-2.0   Drost 2025    others
    cdr3b      CDR3b        CDR3_beta     cdr3, CDR3B, trb_cdr3...
    epitope    peptide      Epitope       antigen, antigen.epitope...
    label      binder       Label         y, binding...
    v_gene     (none)       V_beta        TRBV, v_call...

Without a mapper there is no multi-dataset leakage table. `H1-08`.

Design rule
-----------
The mapping is **never silent**: `map_columns()` returns what was mapped to
what, and the caller prints it. A wrong mapping -- for instance a
single-letter `V` column taken for the V gene -- is only ever caught if it
is visible.
"""
from __future__ import annotations

# Canonical name -> candidate column names, IN PRIORITY ORDER.
# Single-letter or ambiguous candidates go last: they carry a high risk of
# being mapped wrongly.
CANDIDATES: dict[str, tuple[str, ...]] = {
    "cdr3b": ("cdr3b", "CDR3b", "CDR3B", "cdr3_b", "CDR3_beta", "cdr3_beta",
              "CDR3b_aa", "trb_cdr3", "TRB_CDR3", "cdr3.beta", "CDR3", "cdr3",
              "B3"),   # NetTCR notation: B1/B2/B3 = CDR1/2/3 beta -- last, ambiguous
    "epitope": ("epitope", "Epitope", "EPITOPE", "peptide", "Peptide",
                "antigen.epitope", "antigen", "Antigen", "epi", "pep"),
    "label": ("label", "Label", "LABEL", "binder", "Binder", "binding",
              "is_binder", "y", "Y", "class"),
    "v_gene": ("v_gene", "V_beta", "v_beta", "vgene", "V_gene", "TRBV", "trbv",
               "v_call", "V_CALL", "v.segm", "vb", "V"),
    "j_gene": ("j_gene", "J_beta", "j_beta", "jgene", "J_gene", "TRBJ", "trbj",
               "j_call", "J_CALL", "j.segm", "jb", "J"),
    "hla": ("hla", "HLA", "hla_std", "MHC", "mhc", "mhc.a", "MHC_A",
            "allele", "Allele", "hla_allele"),
    "source": ("source", "Source", "dataset", "Dataset", "origin", "db",
               "database"),
}

# Missingness tokens, INCLUDING the empty string. Counting an empty string
# as "annotated" was a real measurement error once (see
# EVAL_GENE_CHANNEL_ARTIFACT.md).
MISSING_TOKENS = frozenset({
    "", "unknown", "na", "n/a", "nan", "none", "null", ".", "-", "?",
    "unresolved", "nonproductive", "not determined", "nd",
})

POSITIVE_TOKENS = frozenset({"1", "1.0", "true", "yes", "pos", "positive", "binder"})
NEGATIVE_TOKENS = frozenset({"0", "0.0", "false", "no", "neg", "negative",
                             "non-binder", "nonbinder"})


def map_columns(fieldnames) -> tuple[dict[str, str], list[str]]:
    """(canonical_name -> actual_column_name, unmapped_canonical_names).

    Matching is by full name: exact first, then case-insensitive. There is
    NO fuzzy matching -- leaving a field unmapped is better than silently
    grabbing the wrong column.
    """
    present = list(fieldnames or [])
    lower = {c.lower(): c for c in present}
    mapping: dict[str, str] = {}
    for canon, cands in CANDIDATES.items():
        for c in cands:
            if c in present:
                mapping[canon] = c
                break
            if c.lower() in lower:
                mapping[canon] = lower[c.lower()]
                break
    missing = [c for c in CANDIDATES if c not in mapping]
    return mapping, missing


def is_real(value) -> bool:
    """Is the field REALLY populated? An empty string or a missingness token is NOT."""
    s = str(value or "").strip()
    return s != "" and s.lower() not in MISSING_TOKENS


def annotation_class(value) -> str:
    """A three-way split: a binary `is_real` is not enough, and that is where the error came from."""
    s = str(value or "").strip()
    if s == "":
        return "EMPTY"
    if s.lower() in MISSING_TOKENS:
        return "AMBIGUOUS"
    return "REAL"


def parse_label(value) -> int | None:
    """1 / 0 / None (not understood)."""
    s = str(value or "").strip().lower()
    if s in POSITIVE_TOKENS:
        return 1
    if s in NEGATIVE_TOKENS:
        return 0
    return None


def naming_format(gene_value) -> str | None:
    """The naming-format trace: IMGT `TRBV` vs Adaptive `TCRBV`.

    This is a hidden copy of the source identity, and it leaks as a batch
    trace.
    """
    s = str(gene_value or "").strip().upper()
    if not is_real(s):
        return None
    if s.startswith("TCRB"):
        return "ADAPTIVE"
    if s.startswith("TRB"):
        return "IMGT"
    return "OTHER"


def describe_mapping(path: str, mapping: dict[str, str], missing: list[str]) -> str:
    got = ", ".join(f"{k}<-{v}" for k, v in sorted(mapping.items()))
    miss = ", ".join(sorted(missing)) or "none"
    return f"{path}\n    mapped  : {got}\n    missing : {miss}"
