"""
FACTORY.PY — Model Mimarisi Fabrikası
================================================================
AMAÇ:
Config'in `model:` bloğunu `GraphModel`'e devreder. Mimariler artık ayrı
Python sınıfları değil, config'teki `nodes` graph tanımlarıdır — yeni bir
mimari/ablasyon eklemek için:
  1. Config'de `model.nodes` graph'ını (ve `output`/`lr_groups`) yaz —
     bkz. `src/core/models/graph_compiler.py` şema dokümantasyonu.
  2. Gerekirse `src/core/models/components/` altına yeni bir SRP bileşen
     dosyası ekle ve `COMPONENT_REGISTRY`'e kaydet.
  3. Yeni Python sınıfı/factory değişikliği gerekmez.

`lab.pipelines.train` / `lab.pipelines.evaluate` bu fabrika dışında hiçbir
mimariye özel kod içermez.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models
- Kullanır: lab.graf.graph.GraphModel
- Kullanılır by: lab.pipelines.train, lab.pipelines.evaluate
================================================================
"""
import torch.nn as nn

from lab.graf.graph import GraphModel


def build_model(model_cfg: dict) -> nn.Module:
    """`model_cfg`'den `GraphModel` örnekler (`model.architecture` "graph" olmalı)."""
    architecture = model_cfg.get("architecture", "graph")
    if architecture != "graph":
        raise ValueError(
            f"Bilinmeyen mimari: '{architecture}'. Tek geçerli seçenek: 'graph' "
            f"(model.nodes graph tanımı — bkz. graph_compiler.py)."
        )
    return GraphModel(model_cfg)
