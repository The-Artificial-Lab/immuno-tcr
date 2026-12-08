"""
PHYSICOCHEMICAL.PY -- Sequence-Level Physicochemical Feature Encoding (Opportunity #33, LIT_15)
================================================================
PURPOSE:
Converts aggregate physicochemical properties computed over the WHOLE CDR3b and
epitope sequences (molecular weight, hydrophobic moment, Boman index,
Kidera/Z-scale/FASGAI/BLOSUM indices, etc.) into a fixed-size vector.
Same pattern as `hla.py::encode_hla_flat` / `gene.py::encode_gene_flat` --
a vector fed directly into an mlp_block.

The SHAP analysis of TCR-H (LIT_15) showed that this feature family carries a
strong, independent signal for unseen-epitope prediction -- the
`peptides.Peptide.descriptors()` call (102 features/sequence) already used in
Opportunity #32's SVM baseline (`scripts/evaluation/svm_physicochemical_baseline.py`)
is reused here as an in-model input channel.

Difference from the existing `atchley.py`: Atchley is PER-RESIDUE (a separate
vector per amino acid along the sequence), whereas this module is SEQUENCE-LEVEL
(a SINGLE summary vector for the whole sequence) -- per TCR-H's finding, a
complementary and independent signal.

ARCHITECTURAL POSITION & DEPENDENCIES:
Layer: Core Features
Uses: peptides (Kidera/Z-scale/FASGAI/BLOSUM/Boman/MW etc.)
Used by: src.core.data.tokenizer (produces physico_encoded)
================================================================
"""
import torch
import peptides

PHYSICO_DIM = 102  # output size of peptides.Peptide(seq).descriptors()


def encode_physico_flat(sequence: str) -> torch.Tensor:
    """One sequence -> (PHYSICO_DIM,) physicochemical summary vector.
    Returns a zero vector for invalid/empty sequences (UNKNOWN-like fallback)."""
    try:
        values = list(peptides.Peptide(str(sequence)).descriptors().values())
        vec = torch.tensor(values, dtype=torch.float32)
        return torch.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return torch.zeros(PHYSICO_DIM, dtype=torch.float32)
