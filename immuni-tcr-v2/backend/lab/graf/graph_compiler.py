"""
GRAPH_COMPILER.PY -- graph compiler and static validator
================================================================
PURPOSE:
Compiles the raw `model:` block of a config (`nodes`/`output`/`lr_groups`)
into a **validated** `GraphIR` that is ready to run:

    YAML (model_cfg dict) -> compile_graph() -> GraphIR -> GraphModel

RESPONSIBILITIES:
1. Parse the raw `nodes` list into `NodeSpec`s and check that every `type`
   exists in `COMPONENT_REGISTRY`.
2. Build the dependency graph with `src/orchestrator/dag.py`
   (DAGGraph/DAGNode), inheriting its cycle detection and missing-
   dependency check, and fix the execution order with `topological_sort()`.
3. Node contract validation: does each node's `inputs` match the required
   and optional keys in its type's `INPUT_SPEC`? A missing, surplus or
   misspelled key is an error.
4. Lightweight symbolic shape inference: starting from an environment
   seeded with `BATCH_SPEC`, compute each node's input and output shapes
   in topological order according to `OUTPUT_SPEC`, and verify the `in_dim`
   sums for `mlp_block`/`mlp_head`. This is not full tensor execution,
   only `(B, L, D-int)` symbolic bookkeeping.
5. Check that the `output` and `lr_groups` references point at valid nodes
   and fields.

Every error is raised as a `GraphValidationError` carrying the node id and
the reason, so a config mistake is caught **while the model is being
built** rather than as a cryptic tensor error on the first `forward()`.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models
- Uses: lab.orchestrator.dag (DAGGraph, DAGNode), lab.graf.components
- Used by: lab.graf.graph (GraphModel), lab.graf.graph_diff
================================================================
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from lab.graf.components import COMPONENT_REGISTRY
from lab.orchestrator.dag import DAGGraph, DAGNode

logger = logging.getLogger(__name__)

# Valid compilation modes:
#   "strict" (the default, used by CI and at the start of training): shape
#       and in_dim mismatches raise GraphValidationError.
#   "flex"   (research): the same mismatches are reported through
#       logger.warning and compilation/forward continues. Structural errors
#       -- unknown type, cycle, missing or surplus input, unknown
#       output/lr_group reference -- are hard errors in BOTH modes: they
#       signal a typo or a bug, not research flexibility.
VALID_MODES = ("strict", "flex")


class GraphValidationError(Exception):
    """Structural or config errors detected during `compile_graph()`."""


# Symbolic shapes of the batch fields, following the tokenizer's output.
# "B" is the batch dimension; "L_cdr3b"/"L_epitope" are sequence-length
# symbols (they map to the config's max_cdr3_len/max_epi_len, but at compile
# time they are only compared for symbol equality).
DEFAULT_BATCH_SPEC: dict[str, tuple] = {
    "cdr3b_ids": ("B", "L_cdr3b"),
    "cdr3b_mask": ("B", "L_cdr3b"),
    "epitope_ids": ("B", "L_epitope"),
    "epitope_mask": ("B", "L_epitope"),
    "cdr3b_atchley": ("B", "L_cdr3b", 5),
    "epitope_atchley": ("B", "L_epitope", 5),
    "hla_encoded": ("B", 714),
    "labels": ("B",),
    "off_target_labels": ("B",),
    "epitope_idx": ("B",),
    "vj_gene_encoded": ("B", 130),  # opportunity #2: categorical V/J gene encoding (gene.GENE_ENCODED_DIM)
    "physico_encoded": ("B", 204),  # opportunity #33: whole-sequence physicochemical features (physicochemical.PHYSICO_DIM * 2)
    "sceptr_tokens": ("B", "L_sceptr", 4),  # opportunity #3: SCEPTR backbone swap (sceptr_features.MAX_SCEPTR_LEN)
}


@dataclass
class NodeSpec:
    """The compiled definition of a single graph node."""

    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)  # arg -> ref(str) | list[ref]
    outputs: list[str] = field(default_factory=lambda: ["out"])
    weight_share: str | None = None
    lr_group: str | None = None
    deps: list[str] = field(default_factory=list)
    # Optional. node.lr_group assigns ALL parameters of a module to one
    # group; to give SPECIFIC parameters inside a module a different
    # lr_group (matched by name substring), pass
    # {"<name_substring>": "<lr_group_name>"}. Parameters that match
    # nothing fall back to node.lr_group as usual.
    lr_group_overrides: dict[str, str] | None = None


@dataclass
class GraphIR:
    """The compiled, topologically ordered, validated graph."""

    nodes: list[NodeSpec]
    node_map: dict[str, NodeSpec]
    output: dict[str, str | None]
    lr_groups: dict[str, dict]
    hidden_dim: int
    mode: str = "strict"
    # The symbolic shape-inference environment: "batch.<field>" and
    # "<node_id>"/"<node_id>.<output>" -> the inferred shape tuple. Used by
    # the shape-inspector table in graph_debug_ui.py.
    shapes: dict[str, tuple] = field(default_factory=dict)


def compile_graph(model_cfg: dict, mode: str | None = None) -> GraphIR:
    """`model_cfg` (the config's `model:` block) -> a validated `GraphIR`.

    `mode`: "strict" (default) | "flex". If not given, `model_cfg["mode"]`
    is used, which itself defaults to "strict". See the VALID_MODES note at
    the top of this module.
    """
    if mode is None:
        mode = model_cfg.get("mode", "strict")
    if mode not in VALID_MODES:
        raise GraphValidationError(f"Invalid mode='{mode}'. Valid values: {VALID_MODES}.")

    hidden_dim = model_cfg.get("hidden_dim")
    if hidden_dim is None:
        raise GraphValidationError("model.hidden_dim is required (for shape inference).")

    raw_nodes = model_cfg.get("nodes")
    if not raw_nodes:
        raise GraphValidationError("model.nodes is empty or undefined.")

    nodes, node_map = _parse_nodes(raw_nodes)

    order = _topological_order(nodes, node_map)

    for n in order:
        comp_cls = COMPONENT_REGISTRY[n.type]
        _validate_node_contract(n, comp_cls)
        _validate_outputs(n, comp_cls)

    _validate_weight_share(order)

    env = _build_batch_env(model_cfg)
    for n in order:
        comp_cls = COMPONENT_REGISTRY[n.type]
        if "hidden_dim" in n.params and n.params["hidden_dim"] != hidden_dim:
            raise GraphValidationError(
                f"Node '{n.id}': params.hidden_dim={n.params['hidden_dim']} "
                f"!= model.hidden_dim={hidden_dim}."
            )
        input_shapes = _resolve_input_shapes(n, env)
        _validate_in_dim(n, input_shapes, mode)
        out_shapes = _compute_output_shapes(n, comp_cls, input_shapes, hidden_dim)
        for out_field, shape in out_shapes.items():
            env[f"{n.id}.{out_field}"] = shape
        if "out" in out_shapes:
            env[n.id] = out_shapes["out"]

    output = _validate_output_map(model_cfg, env)
    lr_groups = _validate_lr_groups(model_cfg, order)

    return GraphIR(
        nodes=order, node_map=node_map, output=output, lr_groups=lr_groups,
        hidden_dim=hidden_dim, mode=mode, shapes=env,
    )


# --------------------------------------------------------------------------
# 1. Node parsing
# --------------------------------------------------------------------------

def _iter_refs(value: Any) -> list[str]:
    return value if isinstance(value, list) else [value]


def _node_id_of(ref: str) -> str | None:
    """Return the node id a `ref` points at, or None for `batch.*`."""
    if ref.startswith("batch."):
        return None
    return ref.split(".", 1)[0]


def _parse_nodes(raw_nodes: list[dict]) -> tuple[list[NodeSpec], dict[str, NodeSpec]]:
    nodes: list[NodeSpec] = []
    node_map: dict[str, NodeSpec] = {}

    for raw in raw_nodes:
        node_id = raw.get("id")
        if not node_id:
            raise GraphValidationError("A node is missing its 'id' field, or the field is empty.")
        if node_id in node_map:
            raise GraphValidationError(f"Duplicate node id: '{node_id}'.")

        node_type = raw.get("type")
        if node_type not in COMPONENT_REGISTRY:
            raise GraphValidationError(
                f"Node '{node_id}': unknown type '{node_type}'. "
                f"Valid types: {sorted(COMPONENT_REGISTRY)}."
            )

        inputs = raw.get("inputs", {}) or {}
        deps = sorted({
            dep
            for ref_val in inputs.values()
            for ref in _iter_refs(ref_val)
            if (dep := _node_id_of(ref)) is not None
        })

        spec = NodeSpec(
            id=node_id,
            type=node_type,
            params=raw.get("params", {}) or {},
            inputs=inputs,
            outputs=raw.get("outputs") or ["out"],
            weight_share=raw.get("weight_share"),
            lr_group=raw.get("lr_group"),
            lr_group_overrides=raw.get("lr_group_overrides"),
            deps=deps,
        )
        nodes.append(spec)
        node_map[node_id] = spec

    return nodes, node_map


# --------------------------------------------------------------------------
# 2. DAG construction + cycle / missing-dependency checks (src/orchestrator/dag.py)
# --------------------------------------------------------------------------

def _topological_order(nodes: list[NodeSpec], node_map: dict[str, NodeSpec]) -> list[NodeSpec]:
    dag = DAGGraph()
    for n in nodes:
        dag.add_node(DAGNode(name=n.id, task_fn=lambda: None, deps=n.deps))

    try:
        dag.validate()
    except ValueError as exc:
        raise GraphValidationError(f"Graph DAG error: {exc}") from exc

    return [node_map[dag_node.name] for dag_node in dag.topological_sort()]


# --------------------------------------------------------------------------
# 3. Node contract validation
# --------------------------------------------------------------------------

def _validate_node_contract(n: NodeSpec, comp_cls: type) -> None:
    input_spec: dict[str, str] = comp_cls.INPUT_SPEC
    required = {k for k, v in input_spec.items() if not v.endswith("?")}
    provided = set(n.inputs.keys())

    missing = required - provided
    if missing:
        raise GraphValidationError(
            f"Node '{n.id}' ({n.type}): required input(s) missing: {sorted(missing)}."
        )

    extra = provided - set(input_spec.keys())
    if extra:
        raise GraphValidationError(
            f"Node '{n.id}' ({n.type}): undefined or misspelled input(s): {sorted(extra)}. "
            f"Valid inputs: {sorted(input_spec.keys())}."
        )


def _validate_outputs(n: NodeSpec, comp_cls: type) -> None:
    expected = set(comp_cls.OUTPUT_SPEC.keys())
    actual = set(n.outputs)
    if actual != expected:
        raise GraphValidationError(
            f"Node '{n.id}' ({n.type}): 'outputs'={sorted(actual)} but the component's "
            f"OUTPUT_SPEC expects {sorted(expected)}."
        )


def _validate_weight_share(order: list[NodeSpec]) -> None:
    seen: dict[str, NodeSpec] = {}
    for n in order:
        if not n.weight_share:
            continue
        other = seen.get(n.weight_share)
        if other is None:
            seen[n.weight_share] = n
            continue
        if other.type != n.type or other.params != n.params:
            raise GraphValidationError(
                f"weight_share '{n.weight_share}': nodes '{other.id}' and '{n.id}' cannot "
                f"share one module instance with different type/params."
            )


# --------------------------------------------------------------------------
# 4. Lightweight symbolic shape inference
# --------------------------------------------------------------------------

def _build_batch_env(model_cfg: dict) -> dict[str, tuple]:
    spec = dict(DEFAULT_BATCH_SPEC)
    spec.update(model_cfg.get("batch_spec", {}))
    return {f"batch.{k}": tuple(v) for k, v in spec.items()}


def _resolve_shape(ref: str, env: dict[str, tuple], n: NodeSpec) -> tuple:
    if ref not in env:
        raise GraphValidationError(f"Node '{n.id}': could not resolve input reference '{ref}'.")
    return env[ref]


def _resolve_input_shapes(n: NodeSpec, env: dict[str, tuple]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for arg, ref_val in n.inputs.items():
        if isinstance(ref_val, list):
            result[arg] = [_resolve_shape(r, env, n) for r in ref_val]
        else:
            result[arg] = _resolve_shape(ref_val, env, n)
    return result


def _parse_shape_spec(spec: str) -> list[str]:
    spec = spec.strip().rstrip("?")
    inner = spec[1:-1]
    return [tok.strip() for tok in inner.split(",") if tok.strip()]


def _infer_seq_len(out_field: str, comp_cls: type, input_shapes: dict[str, Any], n: NodeSpec) -> str:
    """Infer the 'L' symbol for an output field, from the matching input or the first suitable one."""
    candidates: list[str] = []
    if out_field in comp_cls.INPUT_SPEC:
        candidates.append(out_field)
    candidates.extend(f for f in comp_cls.INPUT_SPEC if f not in candidates)

    for in_field in candidates:
        shp = input_shapes.get(in_field)
        if not isinstance(shp, tuple):
            continue
        for v in shp:
            if isinstance(v, str) and v.startswith("L"):
                return v

    raise GraphValidationError(
        f"Node '{n.id}' ({n.type}): could not infer the sequence length (L) for output '{out_field}'."
    )


def _compute_output_shapes(
    n: NodeSpec, comp_cls: type, input_shapes: dict[str, Any], hidden_dim: int
) -> dict[str, tuple]:
    out_shapes: dict[str, tuple] = {}
    for out_field, spec in comp_cls.OUTPUT_SPEC.items():
        tokens = _parse_shape_spec(spec)
        shape: list[Any] = []
        for tok in tokens:
            if tok == "B":
                shape.append("B")
            elif tok == "D":
                shape.append(hidden_dim)
            elif tok == "L":
                shape.append(_infer_seq_len(out_field, comp_cls, input_shapes, n))
            elif tok == "out_dim":
                if "out_dim" not in n.params:
                    raise GraphValidationError(f"Node '{n.id}' ({n.type}): params.out_dim zorunlu.")
                shape.append(int(n.params["out_dim"]))
            elif tok.isdigit():
                shape.append(int(tok))
            else:
                raise GraphValidationError(
                    f"Node '{n.id}' ({n.type}): OUTPUT_SPEC'te bilinmeyen sembol '{tok}'."
                )
        out_shapes[out_field] = tuple(shape)
    return out_shapes


def _report(mode: str, message: str) -> None:
    """Raise GraphValidationError in strict mode; log a warning in flex mode."""
    if mode == "strict":
        raise GraphValidationError(message)
    logger.warning("[flex mode] %s", message)


def _validate_in_dim(n: NodeSpec, input_shapes: dict[str, Any], mode: str = "strict") -> None:
    if n.type == "mlp_block":
        parts = input_shapes.get("parts")
        if not isinstance(parts, list) or not parts:
            raise GraphValidationError(f"Node '{n.id}' (mlp_block): the 'parts' input must be a non-empty list.")
        dims: list[Any] = [shp[-1] for shp in parts]
        if not all(isinstance(d, int) for d in dims):
            raise GraphValidationError(
                f"Node '{n.id}' (mlp_block): the last dimension of each input in 'parts' must be "
                f"an integer, got: {dims}."
            )
        total = sum(dims)
        in_dim = n.params.get("in_dim")
        if in_dim is None:
            raise GraphValidationError(f"Node '{n.id}' (mlp_block): params.in_dim is required.")
        if total != in_dim:
            _report(
                mode,
                f"Node '{n.id}' (mlp_block): params.in_dim={in_dim} but the input dimensions "
                f"sum to {total} (last dims of parts: {dims}).",
            )

    elif n.type == "mlp_head":
        x_shape = input_shapes.get("x")
        if not isinstance(x_shape, tuple):
            raise GraphValidationError(f"Node '{n.id}' (mlp_head): could not resolve the 'x' input.")
        last = x_shape[-1]
        in_dim = n.params.get("in_dim")
        if in_dim is None:
            raise GraphValidationError(f"Node '{n.id}' (mlp_head): params.in_dim is required.")
        if isinstance(last, int) and last != in_dim:
            _report(
                mode,
                f"Node '{n.id}' (mlp_head): params.in_dim={in_dim} but the input dimension is {last}.",
            )


# --------------------------------------------------------------------------
# 5. output / lr_groups validation
# --------------------------------------------------------------------------

def _validate_output_map(model_cfg: dict, env: dict[str, tuple]) -> dict[str, str | None]:
    output = model_cfg.get("output", {}) or {}
    # NOTE: a hardcoded "binding_logit" key used to be mandatory here, which
    # locked the graph into the supervised binding-prediction output contract
    # (see docs/architecture/PIPELINE_STAGE_MAP.md section 10). It was relaxed
    # for graphs that need a different contract, such as contrastive
    # pre-training with a "projection" output. The only real constraint left
    # is that output cannot be empty. Every existing config already defines
    # binding_logit, so this change does not affect them.
    if not any(output.values()):
        raise GraphValidationError("model.output cannot be empty -- at least one output key must be defined.")

    for key, ref in output.items():
        if ref is None:
            continue
        if ref not in env:
            raise GraphValidationError(f"model.output.{key}: the reference '{ref}' points at an unknown node or field.")

    return output


def _validate_lr_groups(model_cfg: dict, order: list[NodeSpec]) -> dict[str, dict]:
    lr_groups = model_cfg.get("lr_groups", {}) or {}
    for n in order:
        if n.lr_group and n.lr_group not in lr_groups:
            raise GraphValidationError(
                f"Node '{n.id}': lr_group '{n.lr_group}' is not defined in model.lr_groups."
            )
    for name, cfg in lr_groups.items():
        if "lr" not in cfg:
            raise GraphValidationError(f"lr_groups.{name}: the 'lr' field is required.")
    return lr_groups
