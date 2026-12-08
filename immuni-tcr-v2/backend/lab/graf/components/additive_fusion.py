"""
ADDITIVE_FUSION.PY — Parametresiz Toplamsal Füzyon
================================================================
AMAÇ:
İki veya daha fazla `(B,D)` tensörünü eleman-bazlı toplar:

    out = parts[0] + parts[1] + ...

Eski `model_c_v2/transformer.py::TCREpitopeTransformer.forward`'daki
`query = tcr_emb + hla_emb` ifadesinin genel karşılığıdır — `tcr_emb` ve
`hla_emb` artık ayrı node çıktıları, bu bileşen onları toplar.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class AdditiveFusion(nn.Module):
    """Eleman-bazlı toplam: `(B,D)` parçaları -> `(B,D)`."""

    INPUT_SPEC = {"parts": "list[(B,D)]"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self):
        super().__init__()

    def forward(self, parts: list[torch.Tensor]) -> torch.Tensor:
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out
