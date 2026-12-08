"""
POOLING.PY -- sequence pooling components
================================================================
PURPOSE:
Reduces (B,L,D) token-level hidden states to a single (B,D) vector. Two
strategies behind one interface, `forward(hidden, mask) -> Tensor[B,D]`:

- `AF2AttentionPool`: learnable attention pooling with a positional prior
  taken from the AlphaFold2 literature (formerly
  `components.py::AF2ProxyAttentionPool`; in Model D the CDR3b apex is
  5-12 and the epitope MHC window 2-8).
- `MaskedMeanPool`: parameter-free masked mean (formerly
  `model_e.py::_masked_mean`).

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn, torch.nn.functional
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AF2AttentionPool(nn.Module):
    """Learnable attention pooling with an AlphaFold2 positional prior."""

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
    """Parameter-free masked mean pooling."""

    INPUT_SPEC = {"hidden": "(B,L,D)", "mask": "(B,L)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self):
        super().__init__()

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float().unsqueeze(-1)
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
