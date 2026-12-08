"""
TRANSFORMER_CROSS_ENCODER.PY -- single-token TransformerDecoder cross-encoder
================================================================
PURPOSE:
Enriches a "query" vector against a "memory" vector through
`nn.TransformerDecoder`:

    q = query.unsqueeze(1)      # (B,1,D)
    m = memory.unsqueeze(1)     # (B,1,D)
    out = decoder(tgt=q, memory=m).squeeze(1)   # (B,D)

This is the exact equivalent of the earlier
`model_c_v2/transformer.py::TCREpitopeTransformer` (`query = tcr_emb +
hla_emb`, `memory = epitope_emb`; the addition now happens in a separate
`additive_fusion` node).

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, torch.nn
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import torch
import torch.nn as nn


class TransformerCrossEncoder(nn.Module):
    """A `(B,D)` query/memory pair -> `nn.TransformerDecoder` -> `(B,D)`."""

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
