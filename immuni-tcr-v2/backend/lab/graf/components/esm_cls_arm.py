"""
ESM_CLS_ARM.PY -- ESM-2 CLS-pooling arm with its own projection
================================================================
PURPOSE:
Encodes one sequence (CDR3b or epitope) with ESM-2, takes the CLS token
(`last_hidden_state[:,0,:]`) and projects it onto the graph's global
`hidden_dim` (D) with `Linear(esm_hidden,hidden_dim) -> LayerNorm`:

    out = LayerNorm(Linear(esm(input_ids,attention_mask).last_hidden_state[:,0,:]))

This is the exact equivalent of the earlier `model_c_v2/encoder.py::_ESMArm`
(`DualArmEncoder`, two independent -- not shared -- instances: `tcr_arm`
and `epitope_arm`).

How it differs from `esm_backbone`: the output is not token-level `(B,L,D)`
but `(B,D)` directly, because the CLS pool and the projection happen INSIDE
the component. That way the ESM model's real `hidden_size` (e.g. 480 for
the 35M model) may differ from the graph's global `hidden_dim` (e.g. 320);
the mismatch never leaks into the graph's symbolic environment -- only this
node's own `proj` layer knows about it.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn, transformers
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import logging

import torch
import torch.nn as nn
from transformers import EsmModel

logger = logging.getLogger(__name__)


class ESMClsArm(nn.Module):
    """ESM-2 -> CLS token -> Linear+LayerNorm projection -> (B,D)."""

    INPUT_SPEC = {"input_ids": "(B,L)", "attention_mask": "(B,L)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self, esm_model: str = "facebook/esm2_t6_8M_UR50D", hidden_dim: int = 320,
                 frozen_layers: int = 0):
        super().__init__()
        self.esm = EsmModel.from_pretrained(esm_model, add_pooling_layer=False)
        self._freeze(frozen_layers)
        esm_hidden = self.esm.config.hidden_size
        self.proj = nn.Sequential(nn.Linear(esm_hidden, hidden_dim), nn.LayerNorm(hidden_dim))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = out[:, 0, :]
        return self.proj(cls)

    def _freeze(self, n: int) -> None:
        if n <= 0:
            return
        for layer in self.esm.encoder.layer[:n]:
            for p in layer.parameters():
                p.requires_grad = False
        logger.info("ESM-2 (CLS arm): first %d layers frozen.", n)
