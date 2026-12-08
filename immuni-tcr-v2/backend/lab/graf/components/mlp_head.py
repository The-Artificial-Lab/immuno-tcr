"""
MLP_HEAD.PY -- generic scoring head component
================================================================
PURPOSE:
Turns a (B,D) interaction vector into a single scalar logit. Dropout is
applied after the first hidden layer only; the final layer is linear, with
no activation:

    x -> Linear -> GELU -> [Dropout (first layer only)] -> ... -> Linear(1)

This pattern covers both heads of the earlier `DualHead` (components.py)
and ModelE's `binding_head`:
- ModelD binding: hidden_dims=[D//2]
- ModelD safety:  hidden_dims=[D//2, D//4]
- ModelE binding: hidden_dims=[D//2, D//4]

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class MLPHead(nn.Module):
    """Multi-layer scoring head -> (B,) logit."""

    INPUT_SPEC = {"x": "(B,D)"}
    OUTPUT_SPEC = {"out": "(B,)"}

    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for i, h in enumerate(hidden_dims):
            layers.append(nn.Linear(prev, h))
            layers.append(nn.GELU())
            if i == 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
