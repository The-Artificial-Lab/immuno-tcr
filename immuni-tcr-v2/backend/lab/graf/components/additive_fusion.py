"""
ADDITIVE_FUSION.PY - Parameter-free Additive Fusion
================================================================
PURPOSE:
Sums two or more `(B,D)` tensors element-wise:

    out = parts[0] + parts[1] + ...

This is the general counterpart of the `query = tcr_emb + hla_emb`
expression in the old `model_c_v2/transformer.py::TCREpitopeTransformer.forward`:
`tcr_emb` and `hla_emb` are now separate node outputs, and this component
adds them together.

ARCHITECTURAL PLACEMENT & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class AdditiveFusion(nn.Module):
    """Element-wise sum: `(B,D)` parts -> `(B,D)`."""

    INPUT_SPEC = {"parts": "list[(B,D)]"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self):
        super().__init__()

    def forward(self, parts: list[torch.Tensor]) -> torch.Tensor:
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out
