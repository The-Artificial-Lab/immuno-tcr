"""
POOLING.PY — Sekans Pooling Bileşenleri
================================================================
AMAÇ:
(B,L,D) token-level hidden state'leri (B,D) tek bir vektöre indirger.
İki strateji, ortak arayüz `forward(hidden, mask) -> Tensor[B,D]`:

- `AF2AttentionPool`: AlphaFold2 literatürüne dayalı pozisyonel prior'lı
  öğrenilebilir attention pooling (eski `components.py::AF2ProxyAttentionPool`,
  Model D'de CDR3b apex: 5-12, Epitop MHC: 2-8).
- `MaskedMeanPool`: Parametresiz maskeli ortalama (eski
  `model_e.py::_masked_mean`).

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn, torch.nn.functional
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AF2AttentionPool(nn.Module):
    """AlphaFold2 pozisyonel prior'lı öğrenilebilir attention pooling."""

    INPUT_SPEC = {"hidden": "(B,L,D)", "mask": "(B,L)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self, hidden_dim: int, dropout: float = 0.1, af2_lambda: float = 0.5,
                 apex_start: int = 5, apex_end: int = 12):
        super().__init__()
        self.query = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.af2_lambda = af2_lambda
        self.apex_start = apex_start
        self.apex_end = apex_end

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = hidden.shape

        learned = self.query(hidden).squeeze(-1)  # (B, L)

        af2_prior = torch.zeros(L, device=hidden.device)
        af2_prior[self.apex_start:min(self.apex_end, L)] = 1.0
        af2_prior = af2_prior.unsqueeze(0).expand(B, -1)  # (B, L)

        combined = learned + self.af2_lambda * af2_prior
        combined = combined.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(combined, dim=-1)
        weights = self.dropout(weights)
        return torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)  # (B, D)


class MaskedMeanPool(nn.Module):
    """Parametresiz maskeli ortalama pooling."""

    INPUT_SPEC = {"hidden": "(B,L,D)", "mask": "(B,L)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self):
        super().__init__()

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float().unsqueeze(-1)
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
