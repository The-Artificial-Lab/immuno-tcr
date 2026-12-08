"""
TRANSFORMER_CROSS_ENCODER.PY — Tek-Token TransformerDecoder Cross-Encoder
================================================================
AMAÇ:
Bir "query" vektörünü ("memory" vektörüne göre) `nn.TransformerDecoder`
üzerinden zenginleştirir:

    q = query.unsqueeze(1)      # (B,1,D)
    m = memory.unsqueeze(1)     # (B,1,D)
    out = decoder(tgt=q, memory=m).squeeze(1)   # (B,D)

Eski `model_c_v2/transformer.py::TCREpitopeTransformer`'ın birebir
karşılığıdır (`query = tcr_emb + hla_emb`, `memory = epitope_emb` —
toplama artık ayrı bir `additive_fusion` node'unda yapılır).

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models / Components
- Kullanır: torch, torch.nn
- Kullanılır by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class TransformerCrossEncoder(nn.Module):
    """`(B,D)` query/memory çifti -> `nn.TransformerDecoder` -> `(B,D)`."""

    INPUT_SPEC = {"query": "(B,D)", "memory": "(B,D)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self, hidden_dim: int = 320, num_layers: int = 6, num_heads: int = 8,
                 dropout: float = 0.1, feedforward_dim: int | None = None):
        super().__init__()
        if feedforward_dim is None:
            feedforward_dim = hidden_dim * 4
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=feedforward_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = query.unsqueeze(1)
        m = memory.unsqueeze(1)
        return self.decoder(tgt=q, memory=m).squeeze(1)
