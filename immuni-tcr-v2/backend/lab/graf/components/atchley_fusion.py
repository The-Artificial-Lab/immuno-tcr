"""
ATCHLEY_FUSION.PY -- generic Atchley fusion component
================================================================
PURPOSE:
Enriches ESM-2 hidden states with Atchley physicochemical factors
("gated additive fusion"):

    fused = hidden + alpha * proj(atchley)
    [optional] fused = dropout(fused)
    [optional] fused = LayerNorm(fused)

The earlier `model_d.py::AtchleyFusion` and `model_e.py::_AtchleyFusion`
are two parameterisations of the same family, and this component covers
both:

- Model D behaviour: alpha_init=0.1, proj_bias=true, proj_activation=gelu,
  proj_dropout=true, post_norm=false, post_dropout=false
- Model E behaviour: alpha_init=0.3, proj_bias=false, proj_activation=none,
  proj_dropout=false, post_norm=true, post_dropout=true

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class AtchleyFusion(nn.Module):
    """Additive (gated) fusion of ESM hidden states and an Atchley projection."""

    INPUT_SPEC = {"hidden": "(B,L,D)", "atchley": "(B,L,5)"}
    OUTPUT_SPEC = {"out": "(B,L,D)"}

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
        alpha_init: float = 0.1,
        proj_bias: bool = True,
        proj_activation: str | None = "gelu",
        proj_dropout: bool = True,
        post_norm: bool = False,
        post_dropout: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(5, hidden_dim, bias=proj_bias)]
        if proj_activation == "gelu":
            layers.append(nn.GELU())
        elif proj_activation not in (None, "none"):
            raise ValueError(f"Unknown proj_activation: '{proj_activation}'")
        if proj_dropout:
            layers.append(nn.Dropout(dropout))
        self.proj = nn.Sequential(*layers)

        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.post_dropout = nn.Dropout(dropout) if post_dropout else None
        self.post_norm = nn.LayerNorm(hidden_dim) if post_norm else None

    def forward(self, hidden: torch.Tensor, atchley: torch.Tensor) -> torch.Tensor:
        fused = hidden + self.alpha * self.proj(atchley)
        if self.post_dropout is not None:
            fused = self.post_dropout(fused)
        if self.post_norm is not None:
            fused = self.post_norm(fused)
        return fused
