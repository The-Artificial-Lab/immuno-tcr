"""
MLP_BLOCK.PY — Genel Concat+Projeksiyon Bileşeni
================================================================
AMAÇ:
Bir veya daha fazla (B,*) tensörü `dim=-1`'de birleştirir (concat) ve
Linear -> [activation] -> [LayerNorm] -> Dropout uygular:

    x = concat(parts, dim=-1)
    out = Dropout([LayerNorm](activation(Linear(x))))

Eski HLA encoder (`Linear(714,D)->GELU->LayerNorm->Dropout`, tek input) ve
fusion_proj (`Linear(D*2 veya D*3, D)->GELU->LayerNorm->Dropout`, 2-3 input
concat) — ikisi de orijinalde birebir bu yapı, bu bileşen her ikisini kapsar.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class MLPBlock(nn.Module):
    """Concat + Linear -> [activation] -> [LayerNorm] -> Dropout."""

    INPUT_SPEC = {"parts": "list[(B,*)]"}
    OUTPUT_SPEC = {"out": "(B,out_dim)"}

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1,
                 activation: str | None = "gelu", norm: bool = True):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, out_dim)]
        if activation == "gelu":
            layers.append(nn.GELU())
        elif activation == "relu":
            layers.append(nn.ReLU())
        elif activation not in (None, "none"):
            raise ValueError(f"Bilinmeyen activation: '{activation}'")
        if norm:
            layers.append(nn.LayerNorm(out_dim))
        layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, parts: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return self.block(x)
