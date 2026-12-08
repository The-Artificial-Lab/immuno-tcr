"""
SCEPTR_BACKBONE.PY — TCR-Özel Kontrastif Ön-Eğitimli Backbone (Fırsat #3, LIT_06)
================================================================
AMAÇ:
`esm_cls_arm` ile AYNI desen — bir backbone'u alır, kendi içinde havuzlar
(pooling) ve graph'ın global `hidden_dim`'ine projekte eder, `(B,D)`
döndürür. Farkı: ESM yerine SCEPTR (Nagano et al. 2024) — TCR-özel
kontrastif ön-eğitimle üretilmiş, çok daha küçük (~153K parametre, 3
katmanlı transformer, 64-boyutlu çıktı) bir backbone.

KRİTİK MİMARİ KISIT (bilinçli, LIT_06 araştırmasıyla doğrulandı):
SCEPTR yalnızca TCR'ı kodluyor — epitopu HİÇ kodlamıyor, ve çıktısı
token-seviyesi değil doğrudan havuzlanmış `(B,64)`. Bu yüzden bu node:
  1. Yalnızca CDR3b kolu için kullanılabilir, epitope kolu için DEĞİL
     (epitope kolu `esm_backbone`'da kalmaya devam eder).
  2. `cross_attention` bileşenlerine BAĞLANAMAZ (onlar token-seviyesi
     `(B,L,D)` girdi bekler) — sadece `mlp_block`'un `parts` listesi gibi
     `(B,D)`-girişli füzyon noktalarına bağlanabilir (bkz.
     `configs/experiments/model_v3_generalist_combo_v10_sceptr_backbone.yaml`).

GRADYAN AKIŞI: `sceptr` paketinin kendi genel-amaçlı fonksiyonu
(`sceptr.calc_vector_representations`) `@torch.no_grad()` ile sarılı —
sadece dondurulmuş çıkarım için tasarlanmış. Bu bileşen o sarmalayıcıyı
BİLİNÇLİ OLARAK ATLAYIP, alttaki gerçek `nn.Module`'u (`libtcrlm.bert.Bert`)
doğrudan çağırıyor (`get_vector_representations_of`) — böylece SCEPTR'in
ağırlıkları da (isteğe bağlı olarak) `unfreeze8` gibi ince-ayar edilebiliyor.
Gerçek veri üzerinde uçtan uca doğrulandı (forward+backward, gradyan ilk
transformer katmanına kadar aktı).

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, sceptr, libtcrlm
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

SCEPTR_OUTPUT_DIM = 64  # tüm public sceptr.variant.* varyantları 64-boyutlu çıktı üretiyor


class SCEPTRBackbone(nn.Module):
    """SCEPTR (LIT_06) -> (B,64) havuzlanmış TCR temsili -> Linear+LayerNorm projeksiyonu -> (B,D)."""

    INPUT_SPEC = {"sceptr_tokens": "(B,L,4)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self, hidden_dim: int, variant: str = "default", frozen_blocks: int = 0):
        super().__init__()
        import sceptr.variant as sceptr_variant

        sceptr_model = getattr(sceptr_variant, variant)()
        # `Sceptr` sarmalayıcısı sadece pandas/numpy taşıyıcı -- gerçek nn.Module
        # olan `_bert`'i buraya, bu GraphModel'in parametre ağacına taşıyoruz.
        self.bert = sceptr_model._bert
        self.proj = nn.Sequential(nn.Linear(SCEPTR_OUTPUT_DIM, hidden_dim), nn.LayerNorm(hidden_dim))
        self._freeze(frozen_blocks)

    def forward(self, sceptr_tokens: torch.Tensor) -> torch.Tensor:
        vec = self.bert.get_vector_representations_of(sceptr_tokens)
        return self.proj(vec)

    def _freeze(self, n: int) -> None:
        if n <= 0:
            return
        layers = self.bert._self_attention_stack._standard_stack._self_attention_stack.layers
        for layer in layers[:n]:
            for p in layer.parameters():
                p.requires_grad = False
        logger.info("SCEPTR: ilk %d transformer bloğu donduruldu (toplam %d).", n, len(layers))
