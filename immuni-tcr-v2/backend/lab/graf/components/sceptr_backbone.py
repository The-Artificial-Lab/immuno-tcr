"""
SCEPTR_BACKBONE.PY -- TCR-specific contrastively pre-trained backbone (opportunity #3, LIT_06)
================================================================
PURPOSE:
Same pattern as `esm_cls_arm`: take a backbone, pool inside the component,
project onto the graph's global `hidden_dim` and return `(B,D)`. The
difference is the backbone: SCEPTR (Nagano et al. 2024) instead of ESM --
contrastively pre-trained on TCRs and far smaller (~153K parameters, a
3-layer transformer, 64-dimensional output).

CRITICAL ARCHITECTURAL CONSTRAINT (deliberate, confirmed by the LIT_06
review): SCEPTR encodes the TCR only -- it does not encode the epitope at
all -- and its output is not token-level but already pooled `(B,64)`. So
this node:
  1. can be used for the CDR3b arm only, NOT for the epitope arm (which
     stays on `esm_backbone`);
  2. CANNOT be wired into the `cross_attention` components, which expect
     token-level `(B,L,D)` input. It only fits fusion points that take
     `(B,D)`, such as `mlp_block`'s `parts` list (see
     `configs/experiments/model_v3_generalist_combo_v10_sceptr_backbone.yaml`).

GRADIENT FLOW: the `sceptr` package's own convenience function
(`sceptr.calc_vector_representations`) is wrapped in `@torch.no_grad()`,
designed for frozen inference only. This component DELIBERATELY bypasses
that wrapper and calls the real underlying `nn.Module`
(`libtcrlm.bert.Bert`) directly through `get_vector_representations_of`, so
that SCEPTR's weights can optionally be fine-tuned too (e.g. `unfreeze8`).
Verified end to end on real data: forward plus backward, with gradients
reaching the first transformer layer.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models / Components
- Uses: torch, sceptr, libtcrlm
- Used by: lab.graf.graph (GraphModel, COMPONENT_REGISTRY)
================================================================
"""
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

SCEPTR_OUTPUT_DIM = 64  # every public sceptr.variant.* produces a 64-dimensional output


class SCEPTRBackbone(nn.Module):
    """SCEPTR (LIT_06) -> pooled (B,64) TCR representation -> Linear+LayerNorm projection -> (B,D)."""

    INPUT_SPEC = {"sceptr_tokens": "(B,L,4)"}
    OUTPUT_SPEC = {"out": "(B,D)"}

    def __init__(self, hidden_dim: int, variant: str = "default", frozen_blocks: int = 0):
        super().__init__()
        import sceptr.variant as sceptr_variant

        sceptr_model = getattr(sceptr_variant, variant)()
        # The `Sceptr` wrapper is only a pandas/numpy carrier; we move the real
        # nn.Module, `_bert`, into this GraphModel's parameter tree.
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
        logger.info("SCEPTR: first %d of %d transformer blocks frozen.", n, len(layers))
