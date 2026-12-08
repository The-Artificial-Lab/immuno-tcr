"""
CROSS_ATTENTION.PY — Bidirektif Cross-Attention Bileşeni
================================================================
AMAÇ:
CDR3b ve epitop dizilerini birbirleriyle karşılıklı zenginleştirir:

    cdr3b   ← epitope bilgisiyle zenginleşir
    epitope ← cdr3b   bilgisiyle zenginleşir

Eski `components.py::_BidirectionalCrossAttn` ve `model_e.py::_BidirCrossAttn`
yapısal olarak birebir aynıydı — bu bileşen ikisini birleştirir. N katmanlı
yığın artık graph'ta N ayrı node (her biri öncekinin çıktısını girdi alır).

`AsymmetricBidirCrossAttn` (FAZ 2, 2026-07-06): `BidirCrossAttn`'in
`tcr_weight`/`epi_weight` ile ağırlıklandırılmış varyantı — TCR->Epitop
yönünü baskın kılar (biyolojik gerekçe: TCR epitopu aktif tanır, epitop
TCR'ı tanımaz).

Maskeler **1=valid** formatında verilir (batch'teki gibi); bileşen içeride
`pad = (mask == 0)` hesaplar.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class BidirCrossAttn(nn.Module):
    """Çift yönlü cross-attention: cdr3b <-> epitope."""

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
    """Asimetrik çift yönlü cross-attention: cdr3b <-> epitope.

    Biyolojik gerekçe: TCR epitopu "aktif tanır" (baskın yön), epitop TCR'ı
    "tanımaz" (pasif yön). `BidirCrossAttn`'in aksine, iki attention
    çıktısı residual'a eşit ağırlıkla değil, `tcr_weight`/`epi_weight` ile
    ölçeklenerek eklenir.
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

        # TCR -> Epitop (baskın yön)
        cdr3b_attn, _ = self.cdr3b_to_epi(query=cdr3b, key=epitope, value=epitope, key_padding_mask=epitope_pad)
        cdr3b_ctx = self.norm_cdr3b(cdr3b + self.tcr_weight * cdr3b_attn)

        # Epitop -> TCR (zayıf yön)
        epi_attn, _ = self.epi_to_cdr3b(query=epitope, key=cdr3b, value=cdr3b, key_padding_mask=cdr3b_pad)
        epitope_ctx = self.norm_epi(epitope + self.epi_weight * epi_attn)

        return {"cdr3b": cdr3b_ctx, "epitope": epitope_ctx}
