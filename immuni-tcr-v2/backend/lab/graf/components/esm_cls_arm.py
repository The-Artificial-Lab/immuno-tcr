"""
ESM_CLS_ARM.PY — Kendi İçinde Projeksiyonlu ESM-2 CLS-Pooling Kolu
================================================================
AMAÇ:
Bir diziyi (CDR3b veya epitop) ESM-2 ile encode eder, CLS token'ını
(`last_hidden_state[:,0,:]`) alır ve `Linear(esm_hidden,hidden_dim)
-> LayerNorm` ile graph'ın global `hidden_dim`'ine (D) projekte eder:

    out = LayerNorm(Linear(esm(input_ids,attention_mask).last_hidden_state[:,0,:]))

Eski `model_c_v2/encoder.py::_ESMArm`'ın birebir karşılığıdır
(`DualArmEncoder`, iki bağımsız — paylaşılmayan — örnek: `tcr_arm`,
`epitope_arm`).

`esm_backbone`'dan farkı: çıktısı `(B,L,D)` token-level değil, doğrudan
`(B,D)` — CLS-pool + projeksiyon bileşenin İÇİNDE yapılır. Bu sayede ESM
modelinin gerçek `hidden_size`'ı (örn. 35M -> 480) graph'ın global
`hidden_dim`'inden (örn. 320) farklı olabilir; uyumsuzluk asla graph'ın
sembolik ortamına sızmaz — sadece bu node'un kendi `proj` katmanı bilir.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn, transformers
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import logging

import torch
import torch.nn as nn
from transformers import EsmModel

logger = logging.getLogger(__name__)


class ESMClsArm(nn.Module):
    """ESM-2 -> CLS token -> Linear+LayerNorm projeksiyonu -> (B,D)."""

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
        logger.info("ESM-2 (CLS-arm): ilk %d katman donduruldu.", n)
