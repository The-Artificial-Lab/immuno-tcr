"""
CROSS_ATTENTION.PY -- bidirectional cross-attention component
================================================================
PURPOSE:
Lets the CDR3b and epitope sequences enrich each other:

    cdr3b   <- enriched with information from epitope
    epitope <- enriched with information from cdr3b

The earlier `components.py::_BidirectionalCrossAttn` and
`model_e.py::_BidirCrossAttn` were structurally identical, and this
component merges the two. An N-layer stack is now N separate nodes in the
graph, each taking the previous node's output as input.

`AsymmetricBidirCrossAttn` (phase 2, 2026-07-06) is the variant weighted by
`tcr_weight`/`epi_weight`, which makes the TCR->epitope direction dominant.
The biological argument: the TCR actively recognises the epitope, not the
other way round.

Masks are passed in **1=valid** form (as they come in the batch); the
component computes `pad = (mask == 0)` internally.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class BidirCrossAttn(nn.Module):
    """Bidirectional cross-attention: cdr3b <-> epitope."""

    INPUT_SPEC = {
        "cdr3b": "(B,L,D)",
        "epitope": "(B,L,D)",
        "cdr3b_mask": "(B,L)?",
        "epitope_mask": "(B,L)?",
    }
    OUTPUT_SPEC = {"cdr3b": "(B,L,D)", "epitope": "(B,L,D)"}

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cdr3b_to_epi = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.epi_to_cdr3b = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cdr3b = nn.LayerNorm(hidden_dim)
        self.norm_epi = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        cdr3b: torch.Tensor,
        epitope: torch.Tensor,
        cdr3b_mask: torch.Tensor | None = None,
        epitope_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        epitope_pad = (epitope_mask == 0) if epitope_mask is not None else None
        cdr3b_pad = (cdr3b_mask == 0) if cdr3b_mask is not None else None

        cdr3b_attn, _ = self.cdr3b_to_epi(query=cdr3b, key=epitope, value=epitope, key_padding_mask=epitope_pad)
        cdr3b_ctx = self.norm_cdr3b(cdr3b + cdr3b_attn)

        epi_attn, _ = self.epi_to_cdr3b(query=epitope, key=cdr3b, value=cdr3b, key_padding_mask=cdr3b_pad)
        epitope_ctx = self.norm_epi(epitope + epi_attn)

        return {"cdr3b": cdr3b_ctx, "epitope": epitope_ctx}


class AsymmetricBidirCrossAttn(nn.Module):
    """Asymmetric bidirectional cross-attention: cdr3b <-> epitope.

    Biological argument: the TCR "actively recognises" the epitope (the
    dominant direction), while the epitope does not recognise the TCR (the
    passive direction). Unlike `BidirCrossAttn`, the two attention outputs
    are not added to the residual with equal weight but scaled by
    `tcr_weight`/`epi_weight`.
    """

    INPUT_SPEC = {
        "cdr3b": "(B,L,D)",
        "epitope": "(B,L,D)",
        "cdr3b_mask": "(B,L)?",
        "epitope_mask": "(B,L)?",
    }
    OUTPUT_SPEC = {"cdr3b": "(B,L,D)", "epitope": "(B,L,D)"}

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        tcr_weight: float = 0.7,
        epi_weight: float = 0.3,
    ):
        super().__init__()
        self.tcr_weight = tcr_weight
        self.epi_weight = epi_weight
        self.cdr3b_to_epi = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.epi_to_cdr3b = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cdr3b = nn.LayerNorm(hidden_dim)
        self.norm_epi = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        cdr3b: torch.Tensor,
        epitope: torch.Tensor,
        cdr3b_mask: torch.Tensor | None = None,
        epitope_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        epitope_pad = (epitope_mask == 0) if epitope_mask is not None else None
        cdr3b_pad = (cdr3b_mask == 0) if cdr3b_mask is not None else None

        # TCR -> epitope (dominant direction)
        cdr3b_attn, _ = self.cdr3b_to_epi(query=cdr3b, key=epitope, value=epitope, key_padding_mask=epitope_pad)
        cdr3b_ctx = self.norm_cdr3b(cdr3b + self.tcr_weight * cdr3b_attn)

        # epitope -> TCR (weak direction)
        epi_attn, _ = self.epi_to_cdr3b(query=epitope, key=cdr3b, value=cdr3b, key_padding_mask=cdr3b_pad)
        epitope_ctx = self.norm_epi(epitope + self.epi_weight * epi_attn)

        return {"cdr3b": cdr3b_ctx, "epitope": epitope_ctx}
