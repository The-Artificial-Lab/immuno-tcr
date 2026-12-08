"""
SCEPTR_FEATURES.PY -- SCEPTR tokenisation helpers (opportunity #3, LIT_06)
================================================================
PURPOSE:
Converts a (CDR3b, V gene, J gene) triple into the fixed-size `(L,4)` token
tensor that SCEPTR expects (the `sceptr` package, running `libtcrlm`'s
BERT) and pads it to `MAX_SCEPTR_LEN`. This is the SCEPTR counterpart of
what `esm_backbone` does with `EsmTokenizer`.

SCEPTR encodes the TCR only, not the epitope, so this module takes
cdr3b/v_gene/j_gene and never touches the epitope column. When the V/J
genes are missing (about 46% of rows across our sources, see
DATA_SOURCES_LOG.md), SCEPTR's own tokeniser falls back to CDR3-only mode
automatically, which we verified empirically. No separate fallback is
written here; we rely on the upstream library.

GENE NORMALISATION: through `tidytcells.tr.standardize(...,
enforce_functional=True)`, the same approach already validated in
`scripts/evaluation/sceptr_knn_baseline.py` (see that script's note on gene
normalisation). We deliberately do NOT reuse
`src.core.features.gene.normalize_gene()`: that is a light unification for
this project's own one-hot vocabulary, whereas what is needed here is
conformance to tidytcells' own strict IMGT schema. On roughly 1-2% of real
data (rare or pseudogene alleles, or legacy naming) standardisation fails.
That is EXPECTED: the value falls through to None and SCEPTR's CDR3-only
fallback takes over, and the row is NOT dropped.

JUNCTION (CDR3B) NORMALISATION: through `tidytcells.junction.standardize(...,
on_fail="keep", log_failures=False)`, applying the same discipline as gene
normalisation to CDR3b as well. `on_fail="keep"` means the original
sequence is PRESERVED on failure: unlike a gene, CDR3b cannot be dropped to
None, since it is SCEPTR's only required input. `log_failures=False` is
`tidytcells`' own per-call silencing parameter, used instead of
`warnings.simplefilter` -- which we tried, and which does NOT work, because
the mechanism is `logging`, not the `warnings` module.

MAX_SCEPTR_LEN=40: in a real VDJdb sample (n=3,000, V/J genes included) the
token length was p99=31 and max=33. It was rounded up to 40 on the same
"generous margin" logic as CDR3_MAX_LEN=32 (see the methodology page and
its CDR3_MAX_LEN rationale).

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Features
- Uses: sceptr, libtcrlm, tidytcells, torch
- Used by: src.core.data.tokenizer (builds sceptr_tokens)
================================================================
"""
import logging

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

logger = logging.getLogger(__name__)

# While validating each CDR3B junction against IMGT,
# libtcrlm.schema.generate_tcr_series() emits one INFO log PER ROW through
# tidytcells.junction._standardize ("Unclear residue at position 118...,
# accepting either F or W"), which floods the terminal on 300K+ rows of real
# training data. `warnings.simplefilter` does NOT silence it, because the
# mechanism is `logging`, not the `warnings` module. The real fix is here:
# raise the logger's level.
logging.getLogger("tidytcells").setLevel(logging.WARNING)

MAX_SCEPTR_LEN = 40
SCEPTR_TOKEN_DIM = 4  # (amino_acid_idx, position, cdr_length, compartment_idx) -- libtcrlm.tokeniser output schema

_gene_cache: dict[str, str | None] = {}
_junction_cache: dict[str, str] = {}
_sceptr_model = None
_tokeniser = None


def _get_tokeniser():
    """Load and cache the tokeniser of SCEPTR's default variant (alpha+beta,
    all CDRs) once at module level. This is the SAME variant that
    `sceptr_knn_baseline.py` already validated (`sceptr.variant.default()`),
    kept for continuity."""
    global _sceptr_model, _tokeniser
    if _tokeniser is None:
        import sceptr.variant as sceptr_variant

        _sceptr_model = sceptr_variant.default()
        _tokeniser = _sceptr_model._tokeniser
        logger.info("SCEPTR tokeniser loaded (variant=default).")
    return _tokeniser


def _std_gene(raw) -> str | None:
    """Normalise to an IMGT gene symbol with tidytcells; return None when the
    value is missing or standardisation fails (SCEPTR tolerates this by
    falling back to CDR3-only mode)."""
    from tidytcells import tr as tt_tr

    if raw is None or (isinstance(raw, float)):
        return None
    raw = str(raw)
    if raw in ("UNKNOWN", "nan", "None", ""):
        return None
    if raw in _gene_cache:
        return _gene_cache[raw]
    result = tt_tr.standardize(
        raw, species="homosapiens", precision="gene", enforce_functional=True, log_failures=False
    )
    _gene_cache[raw] = result
    return result


def _std_junction(raw: str) -> str:
    """Normalise a CDR3b sequence to the IMGT junction convention with
    tidytcells (starts with C, ends with F/W/C). With `on_fail="keep"`,
    CDR3b is never dropped to None as a gene would be, because it is
    SCEPTR's only required input: on failure the original sequence is kept
    as is."""
    from tidytcells import junction as tt_junction

    if raw in _junction_cache:
        return _junction_cache[raw]
    result = tt_junction.standardize(raw, species="homosapiens", on_fail="keep", log_failures=False)
    _junction_cache[raw] = result
    return result


def tokenise_sceptr_batch(cdr3b: list[str], v_gene: list, j_gene: list) -> torch.Tensor:
    """Convert `(cdr3b, v_gene, j_gene)` triples into an `(N, MAX_SCEPTR_LEN, 4)` LongTensor.

    The padding value is 0 (`libtcrlm`'s `DefaultTokenIndex.NULL`). BERT's
    own `_get_padding_mask` derives the mask from it, so no separate
    attention_mask tensor is NEEDED -- a deliberately different contract
    from esm_backbone.
    """
    from libtcrlm import schema

    tokeniser = _get_tokeniser()

    df = pd.DataFrame({
        "TRAV": None, "CDR3A": None, "TRAJ": None,
        "TRBV": [_std_gene(v) for v in v_gene],
        "CDR3B": [_std_junction(str(c)) for c in cdr3b],
        "TRBJ": [_std_gene(j) for j in j_gene],
    })
    tcrs = schema.generate_tcr_series(df)

    tokens = [
        tokeniser.tokenise(tcr)
        for tcr in tqdm(tcrs, desc="SCEPTR tokenisation", unit="row", disable=len(tcrs) < 1000)
    ]
    padded = pad_sequence(tokens, batch_first=True, padding_value=0)

    n, length = padded.shape[0], padded.shape[1]
    if length > MAX_SCEPTR_LEN:
        logger.warning(
            "SCEPTR token length exceeded MAX_SCEPTR_LEN=%d (actual=%d) -- truncating. "
            "This means a source mix above the empirically measured p99=31/max=33; "
            "raising MAX_SCEPTR_LEN should be considered.",
            MAX_SCEPTR_LEN, length,
        )
        padded = padded[:, :MAX_SCEPTR_LEN, :]
    elif length < MAX_SCEPTR_LEN:
        pad_amount = MAX_SCEPTR_LEN - length
        padding = torch.zeros(n, pad_amount, SCEPTR_TOKEN_DIM, dtype=padded.dtype)
        padded = torch.cat([padded, padding], dim=1)

    return padded
