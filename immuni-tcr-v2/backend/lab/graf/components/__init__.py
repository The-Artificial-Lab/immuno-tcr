"""
COMPONENTS/__INIT__.PY — Bileşen Kayıt Defteri (Component Registry)
================================================================
AMAÇ:
`src/core/models/components/` paketindeki tüm SRP `nn.Module` bileşenlerini
`COMPONENT_REGISTRY` üzerinden tek bir yerden erişilebilir kılar.
`graph_compiler.compile_graph()`, config'teki her node `type`'ını bu
sözlükten çözer.

Yeni bir bileşen eklemek için:
  1. `components/<yeni_bileşen>.py` dosyasını yaz — `nn.Module` alt sınıfı,
     class-level `INPUT_SPEC`/`OUTPUT_SPEC` dict'leri tanımla.
  2. Aşağıdaki `COMPONENT_REGISTRY`'e ekle.
  3. Config'de `type: "<yeni_bileşen_anahtarı>"` kullan.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanılır by: lab.graf.graph_compiler, lab.graf.graph
================================================================
"""
import torch.nn as nn

from lab.graf.components.additive_fusion import AdditiveFusion
from lab.graf.components.atchley_fusion import AtchleyFusion
from lab.graf.components.cross_attention import AsymmetricBidirCrossAttn, BidirCrossAttn
from lab.graf.components.cross_attention_atchley_bias import AsymmetricBidirCrossAttnAtchleyBias
from lab.graf.components.esm_backbone import ESMBackbone
from lab.graf.components.esm_cls_arm import ESMClsArm
from lab.graf.components.mlp_block import MLPBlock
from lab.graf.components.mlp_head import MLPHead
from lab.graf.components.pooling import AF2AttentionPool, MaskedMeanPool
from lab.graf.components.sceptr_backbone import SCEPTRBackbone
from lab.graf.components.transformer_cross_encoder import TransformerCrossEncoder

COMPONENT_REGISTRY: dict[str, type[nn.Module]] = {
    "esm_backbone": ESMBackbone,
    "esm_cls_arm": ESMClsArm,
    "sceptr_backbone": SCEPTRBackbone,
    "atchley_fusion": AtchleyFusion,
    "bidir_cross_attn": BidirCrossAttn,
    "asymmetric_bidir_cross_attn": AsymmetricBidirCrossAttn,
    "asymmetric_bidir_cross_attn_atchley_bias": AsymmetricBidirCrossAttnAtchleyBias,
    "af2_attention_pool": AF2AttentionPool,
    "masked_mean_pool": MaskedMeanPool,
    "mlp_block": MLPBlock,
    "mlp_head": MLPHead,
    "additive_fusion": AdditiveFusion,
    "transformer_cross_encoder": TransformerCrossEncoder,
}

__all__ = [
    "COMPONENT_REGISTRY",
    "ESMBackbone",
    "ESMClsArm",
    "SCEPTRBackbone",
    "AtchleyFusion",
    "BidirCrossAttn",
    "AsymmetricBidirCrossAttn",
    "AsymmetricBidirCrossAttnAtchleyBias",
    "AF2AttentionPool",
    "MaskedMeanPool",
    "MLPBlock",
    "MLPHead",
    "AdditiveFusion",
    "TransformerCrossEncoder",
]
