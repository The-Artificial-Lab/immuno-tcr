"""
ESM_BACKBONE.PY -- shared ESM-2 token-level encoder component
================================================================
PURPOSE:
Encodes CDR3b and epitope sequences into token-level hidden states with
ESM-2. In the graph, `weight_share` lets several nodes share one instance
(one encoder, two calls -- the original ModelD/ModelE behaviour).

RESPONSIBILITIES:
- Load the ESM-2 model and freeze its first N layers.
- forward(input_ids, attention_mask) -> last_hidden_state (B,L,D).

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, transformers
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import logging

import torch
import torch.nn as nn
from transformers import EsmModel

logger = logging.getLogger(__name__)


class ESMBackbone(nn.Module):
    """Shared ESM-2 -> full token-level hidden states."""

    INPUT_SPEC = {"input_ids": "(B,L)", "attention_mask": "(B,L)"}
    OUTPUT_SPEC = {"out": "(B,L,D)"}

    def __init__(self, esm_model: str = "facebook/esm2_t6_8M_UR50D", frozen_layers: int = 0):
        super().__init__()
        self.esm = EsmModel.from_pretrained(esm_model, add_pooling_layer=False)
        self.hidden_size = self.esm.config.hidden_size
        self._freeze(frozen_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.esm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def _freeze(self, n: int) -> None:
        if n <= 0:
            return
        for layer in self.esm.encoder.layer[:n]:
            for p in layer.parameters():
                p.requires_grad = False
        logger.info("ESM-2: first %d layers frozen.", n)
