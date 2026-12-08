"""
CROSS_ATTENTION_ATCHLEY_BIAS.PY -- cross-attention with a bilinear Atchley bias
================================================================
PURPOSE:
The version of `AsymmetricBidirCrossAttn` (cross_attention.py) corrected
according to the TCR-ECHO finding (Ravi & Ong, 2025; see
docs/literature/LIT_13_TCR-ECHO.md).

MOTIVATION (LIT_13, Table 1, "Component contribution through ablation"):
TCR-ECHO's own ablation shows that adding Atchley factors additively or by
concatenation before attention -- what our current `AtchleyFusion` does,
`fused = hidden + alpha*proj(atchley)` -- is worse than dropping Atchley
altogether (unseen AUROC: additive 0.61, no Atchley 0.65, bilinear bias
0.69). The right approach is to inject the Atchley information into the
SCORING mechanism of cross-attention itself, as a learnable bilinear
compatibility term:

    Score_atchley[i,j] = A_tcr[i] . U . A_epi[j]^T     (U: learnable 5x5)
    attn_logits = (Q K^T)/sqrt(d) + rho * Score_atchley
    attn_weights = softmax(attn_logits)

`rho` is a learnable scalar (the counterpart of TCR-ECHO's mixing
parameter rho). It starts near 0 so that it does not disturb sequence
attention early in training; the model learns how much to trust it.

If given a float tensor, `nn.MultiheadAttention`'s `attn_mask` argument is
applied additively to the logits BEFORE the softmax. So U/rho can be
computed in a separate module and injected through attn_mask, without
rewriting the attention module itself.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
- Related: cross_attention.py::AsymmetricBidirCrossAttn (same interface
  plus the atchley inputs; that class was left UNCHANGED, so combo1 stays
  reproducible)
================================================================
"""
import torch
import torch.nn as nn


class AtchleyBilinearBias(nn.Module):
    """A_tcr . U . A_epi^T bilinear compatibility score -- learnable U (5x5) + rho."""

    def __init__(self, rho_init: float = 0.0):
        super().__init__()
        # Near-identity init: it should not disturb sequence attention at the
        # start of training, but must not be exactly zero either (gradient flow).
        self.U = nn.Parameter(torch.eye(5) * 0.1 + torch.randn(5, 5) * 0.01)
        self.rho = nn.Parameter(torch.tensor(float(rho_init)))

    def forward(self, atchley_a: torch.Tensor, atchley_b: torch.Tensor) -> torch.Tensor:
        """atchley_a: (B,La,5), atchley_b: (B,Lb,5) -> bias: (B,La,Lb)"""
        # (B,La,5) @ (5,5) -> (B,La,5); then (B,La,5) @ (B,5,Lb) -> (B,La,Lb)
        proj = atchley_a @ self.U
        bias = torch.bmm(proj, atchley_b.transpose(-1, -2))
        return self.rho * bias


def _expand_bias_for_heads(bias: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(B,L,S) -> (B*num_heads,L,S) -- the float attn_mask format nn.MultiheadAttention expects."""
    return bias.repeat_interleave(num_heads, dim=0)


def _build_float_attn_mask(bias: torch.Tensor, key_pad: torch.Tensor | None, num_heads: int) -> torch.Tensor:
    """Merges the bilinear Atchley bias (float) and key_padding_mask (bool)
    into a SINGLE float attn_mask. Rather than handing nn.MultiheadAttention
    two masks of different types (which it deprecates), this adds -inf at
    padded key positions and returns one additive float mask."""
    if key_pad is not None:
        bias = bias.masked_fill(key_pad.unsqueeze(1), float("-inf"))
    return _expand_bias_for_heads(bias, num_heads)


class AsymmetricBidirCrossAttnAtchleyBias(nn.Module):
    """`AsymmetricBidirCrossAttn` plus a TCR-ECHO style bilinear Atchley
    attention bias.

    The input/output interface is the same as `AsymmetricBidirCrossAttn`,
    with `cdr3b_atchley`/`epitope_atchley` added. A separate
    `atchley_fusion` node is no longer needed: the Atchley information
    enters the attention scoring directly, exactly as TCR-ECHO designed it.
    """

    INPUT_SPEC = {
        "cdr3b": "(B,L,D)",
        "epitope": "(B,L,D)",
        "cdr3b_mask": "(B,L)?",
        "epitope_mask": "(B,L)?",
        "cdr3b_atchley": "(B,L,5)",
        "epitope_atchley": "(B,L,5)",
    }
    OUTPUT_SPEC = {"cdr3b": "(B,L,D)", "epitope": "(B,L,D)"}

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        tcr_weight: float = 0.7,
        epi_weight: float = 0.3,
        rho_init: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.tcr_weight = tcr_weight
        self.epi_weight = epi_weight
        self.cdr3b_to_epi = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.epi_to_cdr3b = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cdr3b = nn.LayerNorm(hidden_dim)
        self.norm_epi = nn.LayerNorm(hidden_dim)
        # Separate U/rho per direction: TCR->epitope and epitope->TCR may
        # learn different components (the biology is asymmetric anyway).
        self.atchley_bias_tcr_to_epi = AtchleyBilinearBias(rho_init=rho_init)
        self.atchley_bias_epi_to_tcr = AtchleyBilinearBias(rho_init=rho_init)

    def forward(
        self,
        cdr3b: torch.Tensor,
        epitope: torch.Tensor,
        cdr3b_atchley: torch.Tensor,
        epitope_atchley: torch.Tensor,
        cdr3b_mask: torch.Tensor | None = None,
        epitope_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        epitope_pad = (epitope_mask == 0) if epitope_mask is not None else None
        cdr3b_pad = (cdr3b_mask == 0) if cdr3b_mask is not None else None

        # TCR -> epitope (dominant direction) + bilinear Atchley bias
        bias_tcr_to_epi = self.atchley_bias_tcr_to_epi(cdr3b_atchley, epitope_atchley)  # (B, Lcdr3, Lepi)
        attn_mask_tcr_to_epi = _build_float_attn_mask(bias_tcr_to_epi, epitope_pad, self.num_heads)
        cdr3b_attn, _ = self.cdr3b_to_epi(
            query=cdr3b, key=epitope, value=epitope, attn_mask=attn_mask_tcr_to_epi,
        )
        cdr3b_ctx = self.norm_cdr3b(cdr3b + self.tcr_weight * cdr3b_attn)

        # epitope -> TCR (weak direction) + bilinear Atchley bias (reversed)
        bias_epi_to_tcr = self.atchley_bias_epi_to_tcr(epitope_atchley, cdr3b_atchley)  # (B, Lepi, Lcdr3)
        attn_mask_epi_to_tcr = _build_float_attn_mask(bias_epi_to_tcr, cdr3b_pad, self.num_heads)
        epi_attn, _ = self.epi_to_cdr3b(
            query=epitope, key=cdr3b, value=cdr3b, attn_mask=attn_mask_epi_to_tcr,
        )
        epitope_ctx = self.norm_epi(epitope + self.epi_weight * epi_attn)

        return {"cdr3b": cdr3b_ctx, "epitope": epitope_ctx}
