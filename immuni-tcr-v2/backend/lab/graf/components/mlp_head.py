"""
MLP_HEAD.PY — Genel Skorlama Başlığı Bileşeni
================================================================
AMAÇ:
(B,D) etkileşim vektöründen tek bir skaler logit üretir. İlk hidden
katmandan sonra Dropout vardır, sonrakilerde yoktur, son katman lineerdir
(aktivasyonsuz):

    x -> Linear -> GELU -> [Dropout (sadece ilk katman)] -> ... -> Linear(1)

Bu örüntü eski `DualHead`'in (components.py) iki başlığını ve ModelE'nin
`binding_head`'ini birebir kapsar:
- ModelD binding: hidden_dims=[D//2]
- ModelD safety:  hidden_dims=[D//2, D//4]
- ModelE binding: hidden_dims=[D//2, D//4]

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class MLPHead(nn.Module):
    """Çok katmanlı skorlama başlığı -> (B,) logit."""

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
