"""
MLP_BLOCK.PY -- generic concat + projection component
================================================================
PURPOSE:
Concatenates one or more (B,*) tensors along `dim=-1` and applies
Linear -> [activation] -> [LayerNorm] -> Dropout:

    x = concat(parts, dim=-1)
    out = Dropout([LayerNorm](activation(Linear(x))))

Both the earlier HLA encoder (`Linear(714,D)->GELU->LayerNorm->Dropout`,
single input) and fusion_proj (`Linear(D*2 or D*3, D)->GELU->LayerNorm->
Dropout`, 2-3 concatenated inputs) had exactly this shape, so this one
component covers both.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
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
            raise ValueError(f"Unknown activation: '{activation}'")
        if norm:
            layers.append(nn.LayerNorm(out_dim))
        layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, parts: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return self.block(x)
