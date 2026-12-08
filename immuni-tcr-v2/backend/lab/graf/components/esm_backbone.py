"""
ESM_BACKBONE.PY — Paylaşımlı ESM-2 Token-Level Encoder Bileşeni
================================================================
AMAÇ:
CDR3b ve epitop dizilerini ESM-2 ile token-level hidden state'lere çevirir.
Graph'ta `weight_share` ile birden fazla node aynı örneği paylaşabilir
(tek encoder, iki çağrı — orijinal ModelD/ModelE davranışı).

TEMEL SORUMLULUKLAR:
- ESM-2 modelini yükler ve ilk N katmanı dondurur.
- forward(input_ids, attention_mask) -> last_hidden_state (B,L,D).

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, transformers
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import logging

import torch
import torch.nn as nn
from transformers import EsmModel

logger = logging.getLogger(__name__)


class ESMBackbone(nn.Module):
    """Paylaşımlı ESM-2 → tam token-level hidden states."""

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
        logger.info("ESM-2: ilk %d katman donduruldu.", n)
