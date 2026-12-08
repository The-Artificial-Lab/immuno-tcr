"""
GRAPH_DIFF.PY — Graph Yapısal Hash ve Diff Aracı
================================================================
AMAÇ:
"Model versioning artık code diff değil graph diff" ilkesi: mimariler
config'teki node graph'ı olduğu için, iki sürüm arasındaki mimari farkı
görmek için Python dosyalarını diff'lemeye gerek yoktur — `compile_graph()`
çıktısı olan `GraphIR`'lar doğrudan karşılaştırılır.

SAĞLANANLAR:
- `graph_stable_hash(model_cfg) -> str`: `GraphIR`'ın node sırasından ve
  YAML anahtar sıralamasından bağımsız, deterministik sha256 imzası.
  `src/orchestrator/dag.py::DAGGraph.stable_hash()` ile aynı yaklaşım, model
  graph'ına uygulanmış hali.
- `diff_graphs(cfg_a, cfg_b) -> list[str]`: iki `model:` bloğu arasındaki
  node/params/inputs/lr_group/weight_share/output/lr_groups farklarını
  Türkçe insan-okunur satırlar olarak döner.
- `trace_signature(trace) -> str`: `GraphModel.get_trace()` çıktısının
  (node_id, input_hash, output_shape) üçlülerinden — `runtime_ms` hariç,
  zira o non-deterministik — sha256 imzası. "Golden trace" regresyon
  testlerinde kullanılır: aynı graph + aynı seed + aynı batch -> aynı imza.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models
- Kullanır: lab.graf.graph_compiler.compile_graph
- Kullanılır by: scripts/graph_diff.py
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
    """Node sırasından/YAML anahtar sıralamasından bağımsız deterministik imza."""
    ir = compile_graph(model_cfg)

    node_sigs = sorted(_node_signature(n) for n in ir.nodes)
    output_sig = json.dumps(ir.output, sort_keys=True, default=str)
    lr_groups_sig = json.dumps(ir.lr_groups, sort_keys=True, default=str)
    hidden_dim_sig = ir.hidden_dim

    serialised = str((node_sigs, output_sig, lr_groups_sig, hidden_dim_sig))
    return hashlib.sha256(serialised.encode()).hexdigest()


def trace_signature(trace: list[dict]) -> str:
    """`GraphModel.get_trace()` çıktısının deterministik imzası (golden trace testleri için).

    `runtime_ms` hariç tutulur (wall-clock, non-deterministik). Aynı graph +
    aynı ağırlıklar (seed) + aynı batch -> aynı imza.
    """
    sig = [(rec["node_id"], rec["input_hash"], rec["output_shape"]) for rec in trace]
    serialised = json.dumps(sig, sort_keys=True, default=str)
    return hashlib.sha256(serialised.encode()).hexdigest()


def diff_graphs(cfg_a: dict, cfg_b: dict) -> list[str]:
    """İki `model:` bloğunun `GraphIR`'ları arasındaki farkları Türkçe satırlar olarak döner."""
    ir_a = compile_graph(cfg_a)
    ir_b = compile_graph(cfg_b)

    lines: list[str] = []

    ids_a = set(ir_a.node_map)
    ids_b = set(ir_b.node_map)

    for node_id in sorted(ids_b - ids_a):
        n = ir_b.node_map[node_id]
        lines.append(f"+ node eklendi: {node_id} (type={n.type})")

    for node_id in sorted(ids_a - ids_b):
        n = ir_a.node_map[node_id]
        lines.append(f"- node silindi: {node_id} (type={n.type})")

    for node_id in sorted(ids_a & ids_b):
        na, nb = ir_a.node_map[node_id], ir_b.node_map[node_id]

        if na.type != nb.type:
            lines.append(f"~ node tipi değişti: {node_id}: {na.type} -> {nb.type}")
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
            lines.append(f"+ lr_groups eklendi: {group}")
            continue
        if gb is None:
            lines.append(f"- lr_groups silindi: {group}")
            continue
        for field in ("lr", "weight_decay"):
            va, vb = ga.get(field), gb.get(field)
            if va != vb:
                lines.append(f"~ lr_groups.{group}.{field}: {va} -> {vb}")

    if ir_a.hidden_dim != ir_b.hidden_dim:
        lines.append(f"~ hidden_dim: {ir_a.hidden_dim} -> {ir_b.hidden_dim}")

    if not lines:
        return ["Graphlar yapısal olarak özdeş (graph_hash eşleşiyor)."]

    return lines
