"""
GRAPH_DIFF.PY -- structural graph hash and diff tool
================================================================
PURPOSE:
The principle is "model versioning is a graph diff, not a code diff".
Because an architecture is the node graph in the config, seeing what
changed between two versions does not mean diffing Python files: the
`GraphIR` objects that `compile_graph()` returns are compared directly.

WHAT THIS PROVIDES:
- `graph_stable_hash(model_cfg) -> str`: a deterministic sha256 signature
  of the `GraphIR`, independent of node order and of YAML key order. Same
  approach as `src/orchestrator/dag.py::DAGGraph.stable_hash()`, applied to
  the model graph.
- `diff_graphs(cfg_a, cfg_b) -> list[str]`: the node / params / inputs /
  lr_group / weight_share / output / lr_groups differences between two
  `model:` blocks, as human-readable lines.
- `trace_signature(trace) -> str`: a sha256 signature over the (node_id,
  input_hash, output_shape) triples of `GraphModel.get_trace()`, excluding
  `runtime_ms` because that is non-deterministic. Used in "golden trace"
  regression tests: same graph + same seed + same batch -> same signature.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models
- Uses: lab.graf.graph_compiler.compile_graph
- Used by: scripts/graph_diff.py
================================================================
"""
from __future__ import annotations

import hashlib
import json

from lab.graf.graph_compiler import GraphIR, NodeSpec, compile_graph


def _node_signature(n: NodeSpec) -> tuple:
    return (
        n.id,
        n.type,
        tuple(sorted(n.deps)),
        json.dumps(n.params, sort_keys=True, default=str),
        json.dumps(n.inputs, sort_keys=True, default=str),
        tuple(sorted(n.outputs)),
        n.weight_share,
        n.lr_group,
    )


def graph_stable_hash(model_cfg: dict) -> str:
    """Deterministic signature, independent of node order and YAML key order."""
    ir = compile_graph(model_cfg)

    node_sigs = sorted(_node_signature(n) for n in ir.nodes)
    output_sig = json.dumps(ir.output, sort_keys=True, default=str)
    lr_groups_sig = json.dumps(ir.lr_groups, sort_keys=True, default=str)
    hidden_dim_sig = ir.hidden_dim

    serialised = str((node_sigs, output_sig, lr_groups_sig, hidden_dim_sig))
    return hashlib.sha256(serialised.encode()).hexdigest()


def trace_signature(trace: list[dict]) -> str:
    """Deterministic signature of `GraphModel.get_trace()`, for golden-trace tests.

    `runtime_ms` is excluded (wall clock, non-deterministic). Same graph +
    same weights (seed) + same batch -> same signature.
    """
    sig = [(rec["node_id"], rec["input_hash"], rec["output_shape"]) for rec in trace]
    serialised = json.dumps(sig, sort_keys=True, default=str)
    return hashlib.sha256(serialised.encode()).hexdigest()


def diff_graphs(cfg_a: dict, cfg_b: dict) -> list[str]:
    """Return the differences between two `model:` blocks' `GraphIR`s as readable lines."""
    ir_a = compile_graph(cfg_a)
    ir_b = compile_graph(cfg_b)

    lines: list[str] = []

    ids_a = set(ir_a.node_map)
    ids_b = set(ir_b.node_map)

    for node_id in sorted(ids_b - ids_a):
        n = ir_b.node_map[node_id]
        lines.append(f"+ node added: {node_id} (type={n.type})")

    for node_id in sorted(ids_a - ids_b):
        n = ir_a.node_map[node_id]
        lines.append(f"- node removed: {node_id} (type={n.type})")

    for node_id in sorted(ids_a & ids_b):
        na, nb = ir_a.node_map[node_id], ir_b.node_map[node_id]

        if na.type != nb.type:
            lines.append(f"~ node type changed: {node_id}: {na.type} -> {nb.type}")
            continue

        for key in sorted(set(na.params) | set(nb.params)):
            va, vb = na.params.get(key), nb.params.get(key)
            if va != vb:
                lines.append(f"~ {node_id}.params.{key}: {va} -> {vb}")

        for arg in sorted(set(na.inputs) | set(nb.inputs)):
            ra, rb = na.inputs.get(arg), nb.inputs.get(arg)
            if ra != rb:
                lines.append(f"~ {node_id}.inputs.{arg}: {ra} -> {rb}")

        if na.lr_group != nb.lr_group:
            lines.append(f"~ {node_id}.lr_group: {na.lr_group} -> {nb.lr_group}")

        if na.weight_share != nb.weight_share:
            lines.append(f"~ {node_id}.weight_share: {na.weight_share} -> {nb.weight_share}")

    for key in sorted(set(ir_a.output) | set(ir_b.output)):
        va, vb = ir_a.output.get(key), ir_b.output.get(key)
        if va != vb:
            lines.append(f"~ output.{key}: {va} -> {vb}")

    for group in sorted(set(ir_a.lr_groups) | set(ir_b.lr_groups)):
        ga, gb = ir_a.lr_groups.get(group), ir_b.lr_groups.get(group)
        if ga is None:
            lines.append(f"+ lr_groups added: {group}")
            continue
        if gb is None:
            lines.append(f"- lr_groups removed: {group}")
            continue
        for field in ("lr", "weight_decay"):
            va, vb = ga.get(field), gb.get(field)
            if va != vb:
                lines.append(f"~ lr_groups.{group}.{field}: {va} -> {vb}")

    if ir_a.hidden_dim != ir_b.hidden_dim:
        lines.append(f"~ hidden_dim: {ir_a.hidden_dim} -> {ir_b.hidden_dim}")

    if not lines:
        return ["The graphs are structurally identical (graph_hash matches)."]

    return lines
