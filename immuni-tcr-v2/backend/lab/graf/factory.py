"""
FACTORY.PY - Model Architecture Factory
================================================================
PURPOSE:
Delegates the config's `model:` block to `GraphModel`. Architectures are no
longer separate Python classes; they are the `nodes` graph definitions in the
config. To add a new architecture/ablation:
  1. Write the `model.nodes` graph (plus `output`/`lr_groups`) in the config -
     see the schema documentation in `src/core/models/graph_compiler.py`.
  2. If needed, add a new SRP component file under
     `src/core/models/components/` and register it in `COMPONENT_REGISTRY`.
  3. No new Python class or factory change is required.

`lab.pipelines.train` / `lab.pipelines.evaluate` contain no architecture
specific code outside this factory.

ARCHITECTURAL PLACEMENT & DEPENDENCIES:
- Layer: Core Models
- Uses: lab.graf.graph.GraphModel
- Used by: lab.pipelines.train, lab.pipelines.evaluate
================================================================
"""
import torch.nn as nn

from lab.graf.graph import GraphModel


def build_model(model_cfg: dict) -> nn.Module:
    """Instantiates a `GraphModel` from `model_cfg` (`model.architecture` must be "graph")."""
    architecture = model_cfg.get("architecture", "graph")
    if architecture != "graph":
        raise ValueError(
            f"Unknown architecture: '{architecture}'. The only valid option is 'graph' "
            f"(a model.nodes graph definition - see graph_compiler.py)."
        )
    return GraphModel(model_cfg)
