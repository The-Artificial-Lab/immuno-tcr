"""
GRAPH_COMPILER.PY — Graph Derleyici ve Statik Doğrulayıcı
================================================================
AMAÇ:
Config'teki ham `model:` bloğunu (`nodes`/`output`/`lr_groups`), çalıştırılmaya
hazır, **doğrulanmış** bir `GraphIR`'a derler:

    YAML (model_cfg dict) -> compile_graph() -> GraphIR -> GraphModel

TEMEL SORUMLULUKLAR:
1. Ham `nodes` listesini `NodeSpec`'lere ayrıştırır, her `type`'ın
   `COMPONENT_REGISTRY`'de var olduğunu doğrular.
2. `src/orchestrator/dag.py` (DAGGraph/DAGNode) ile bağımlılık grafiğini
   kurar — döngü tespiti ve eksik-bağımlılık kontrolü oradan miras alınır;
   `topological_sort()` ile çalıştırma sırasını belirler.
3. Node contract validation: her node'un `inputs`'ı, `type`'ın
   `INPUT_SPEC`'indeki zorunlu/opsiyonel anahtarlarla eşleşiyor mu
   (eksik veya fazladan/typo'lu anahtar -> hata).
4. Lightweight sembolik shape inference: `BATCH_SPEC` ile başlayan bir
   ortamda, topolojik sırada her node'un girdi/çıktı şekillerini
   `OUTPUT_SPEC`'e göre hesaplar; `mlp_block`/`mlp_head` için `in_dim`
   toplamlarını doğrular. Tam tensor execution değildir — sadece
   `(B, L, D-int)` sembolik bookkeeping.
5. `output`/`lr_groups` referanslarının geçerli node/alanlara işaret
   ettiğini doğrular.

Tüm hatalar, node id + sebep içeren Türkçe `GraphValidationError` ile
fırlatılır — config hatası, ilk `forward()` çağrısındaki kriptik tensor
hatası yerine **model kurulurken** yakalanır.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models
- Kullanır: lab.orchestrator.dag (DAGGraph, DAGNode), lab.graf.components
- Kullanılır by: lab.graf.graph (GraphModel), lab.graf.graph_diff
================================================================
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from lab.graf.components import COMPONENT_REGISTRY
from lab.orchestrator.dag import DAGGraph, DAGNode

logger = logging.getLogger(__name__)

# Geçerli derleme modları:
#   "strict" (varsayılan, CI/training start) — shape/in_dim uyumsuzlukları
#       GraphValidationError fırlatır.
#   "flex"   (research) — aynı uyumsuzluklar logger.warning ile bildirilir,
#       derleme/forward devam eder. Yapısal hatalar (bilinmeyen tip, döngü,
#       eksik/fazla input, bilinmeyen output/lr_group referansı) HER İKİ
#       modda da hard error'dır — bunlar typo/bug işaretidir, "araştırma
#       esnekliği" kapsamına girmez.
VALID_MODES = ("strict", "flex")


class GraphValidationError(Exception):
    """`compile_graph()` sırasında tespit edilen yapısal/config hataları."""


# Tokenizer çıktısına göre batch alanlarının sembolik şekilleri.
# "B" = batch boyutu, "L_cdr3b"/"L_epitope" = sekans uzunluğu sembolleri
# (config'in max_cdr3_len/max_epi_len'ine eşlenir, ama derleme zamanında
# sadece "aynı sembol mü" karşılaştırması için kullanılır).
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
    "vj_gene_encoded": ("B", 130),  # Fırsat #2: V/J gen kategorik kodlama (gene.GENE_ENCODED_DIM)
    "physico_encoded": ("B", 204),  # Fırsat #33: dizi-geneli fizikokimyasal özellikler (physicochemical.PHYSICO_DIM * 2)
    "sceptr_tokens": ("B", "L_sceptr", 4),  # Fırsat #3: SCEPTR backbone-swap (sceptr_features.MAX_SCEPTR_LEN)
}


@dataclass
class NodeSpec:
    """Tek bir graph node'unun derlenmiş tanımı."""

    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)  # arg -> ref(str) | list[ref]
    outputs: list[str] = field(default_factory=lambda: ["out"])
    weight_share: str | None = None
    lr_group: str | None = None
    deps: list[str] = field(default_factory=list)
    # Opsiyonel: node.lr_group tek bir modülün TÜM parametrelerini aynı gruba
    # atar; bir modül içindeki BELLİ parametrelere (isim alt-dizgisi eşleşmesiyle)
    # farklı bir lr_group vermek için {"<isim_alt_dizgisi>": "<lr_group_adi>"}.
    # Eşleşmeyen parametreler her zamanki gibi node.lr_group'a düşer.
    lr_group_overrides: dict[str, str] | None = None


@dataclass
class GraphIR:
    """Derlenmiş, topolojik sırada, doğrulanmış graph."""

    nodes: list[NodeSpec]
    node_map: dict[str, NodeSpec]
    output: dict[str, str | None]
    lr_groups: dict[str, dict]
    hidden_dim: int
    mode: str = "strict"
    # Sembolik shape-inference ortamı: "batch.<alan>" ve "<node_id>"/"<node_id>.<çıktı>"
    # -> çıkarılan shape tuple'ı. graph_debug_ui.py shape-inspector tablosu için kullanır.
    shapes: dict[str, tuple] = field(default_factory=dict)


def compile_graph(model_cfg: dict, mode: str | None = None) -> GraphIR:
    """`model_cfg` (config'in `model:` bloğu) -> doğrulanmış `GraphIR`.

    `mode`: "strict" (varsayılan) | "flex". Verilmezse `model_cfg["mode"]`
    (varsayılan "strict") kullanılır. Bkz. modül başı VALID_MODES notu.
    """
    if mode is None:
        mode = model_cfg.get("mode", "strict")
    if mode not in VALID_MODES:
        raise GraphValidationError(f"Geçersiz mode='{mode}'. Geçerli değerler: {VALID_MODES}.")

    hidden_dim = model_cfg.get("hidden_dim")
    if hidden_dim is None:
        raise GraphValidationError("model.hidden_dim alanı zorunlu (shape inference için).")

    raw_nodes = model_cfg.get("nodes")
    if not raw_nodes:
        raise GraphValidationError("model.nodes boş veya tanımsız.")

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
    """`ref`'in işaret ettiği node id'sini döner; `batch.*` ise None."""
    if ref.startswith("batch."):
        return None
    return ref.split(".", 1)[0]


def _parse_nodes(raw_nodes: list[dict]) -> tuple[list[NodeSpec], dict[str, NodeSpec]]:
    nodes: list[NodeSpec] = []
    node_map: dict[str, NodeSpec] = {}

    for raw in raw_nodes:
        node_id = raw.get("id")
        if not node_id:
            raise GraphValidationError("Bir node'un 'id' alanı eksik veya boş.")
        if node_id in node_map:
            raise GraphValidationError(f"Tekrarlı node id: '{node_id}'.")

        node_type = raw.get("type")
        if node_type not in COMPONENT_REGISTRY:
            raise GraphValidationError(
                f"Node '{node_id}': bilinmeyen tip '{node_type}'. "
                f"Geçerli tipler: {sorted(COMPONENT_REGISTRY)}."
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
# 2. DAG kurma + döngü/eksik-bağımlılık kontrolü (src/orchestrator/dag.py)
# --------------------------------------------------------------------------

def _topological_order(nodes: list[NodeSpec], node_map: dict[str, NodeSpec]) -> list[NodeSpec]:
    dag = DAGGraph()
    for n in nodes:
        dag.add_node(DAGNode(name=n.id, task_fn=lambda: None, deps=n.deps))

    try:
        dag.validate()
    except ValueError as exc:
        raise GraphValidationError(f"Graph DAG hatası: {exc}") from exc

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
            f"Node '{n.id}' ({n.type}): zorunlu girdi(ler) eksik: {sorted(missing)}."
        )

    extra = provided - set(input_spec.keys())
    if extra:
        raise GraphValidationError(
            f"Node '{n.id}' ({n.type}): tanımsız/typo girdi(ler): {sorted(extra)}. "
            f"Geçerli girdiler: {sorted(input_spec.keys())}."
        )


def _validate_outputs(n: NodeSpec, comp_cls: type) -> None:
    expected = set(comp_cls.OUTPUT_SPEC.keys())
    actual = set(n.outputs)
    if actual != expected:
        raise GraphValidationError(
            f"Node '{n.id}' ({n.type}): 'outputs'={sorted(actual)} fakat bileşenin "
            f"OUTPUT_SPEC'i {sorted(expected)} bekliyor."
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
                f"weight_share '{n.weight_share}': '{other.id}' ve '{n.id}' node'ları "
                f"farklı type/params ile aynı modül örneğini paylaşamaz."
            )


# --------------------------------------------------------------------------
# 4. Lightweight sembolik shape inference
# --------------------------------------------------------------------------

def _build_batch_env(model_cfg: dict) -> dict[str, tuple]:
    spec = dict(DEFAULT_BATCH_SPEC)
    spec.update(model_cfg.get("batch_spec", {}))
    return {f"batch.{k}": tuple(v) for k, v in spec.items()}


def _resolve_shape(ref: str, env: dict[str, tuple], n: NodeSpec) -> tuple:
    if ref not in env:
        raise GraphValidationError(f"Node '{n.id}': girdi referansı çözülemedi: '{ref}'.")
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
    """Çıktı alanı için 'L' sembolünü, eşleşen veya ilk uygun girdiden çıkarır."""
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
        f"Node '{n.id}' ({n.type}): '{out_field}' çıktısı için sekans uzunluğu (L) çıkarılamadı."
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
    """strict modda GraphValidationError fırlatır, flex modda uyarı loglar."""
    if mode == "strict":
        raise GraphValidationError(message)
    logger.warning("[flex mode] %s", message)


def _validate_in_dim(n: NodeSpec, input_shapes: dict[str, Any], mode: str = "strict") -> None:
    if n.type == "mlp_block":
        parts = input_shapes.get("parts")
        if not isinstance(parts, list) or not parts:
            raise GraphValidationError(f"Node '{n.id}' (mlp_block): 'parts' girdisi boş olmayan bir liste olmalı.")
        dims: list[Any] = [shp[-1] for shp in parts]
        if not all(isinstance(d, int) for d in dims):
            raise GraphValidationError(
                f"Node '{n.id}' (mlp_block): 'parts' içindeki girdilerin son boyutu sayısal olmalı, "
                f"alındı: {dims}."
            )
        total = sum(dims)
        in_dim = n.params.get("in_dim")
        if in_dim is None:
            raise GraphValidationError(f"Node '{n.id}' (mlp_block): params.in_dim zorunlu.")
        if total != in_dim:
            _report(
                mode,
                f"Node '{n.id}' (mlp_block): params.in_dim={in_dim} ama girdi boyutları "
                f"toplamı={total} (parts son boyutları: {dims}).",
            )

    elif n.type == "mlp_head":
        x_shape = input_shapes.get("x")
        if not isinstance(x_shape, tuple):
            raise GraphValidationError(f"Node '{n.id}' (mlp_head): 'x' girdisi çözülemedi.")
        last = x_shape[-1]
        in_dim = n.params.get("in_dim")
        if in_dim is None:
            raise GraphValidationError(f"Node '{n.id}' (mlp_head): params.in_dim zorunlu.")
        if isinstance(last, int) and last != in_dim:
            _report(
                mode,
                f"Node '{n.id}' (mlp_head): params.in_dim={in_dim} ama girdi boyutu={last}.",
            )


# --------------------------------------------------------------------------
# 5. output / lr_groups doğrulama
# --------------------------------------------------------------------------

def _validate_output_map(model_cfg: dict, env: dict[str, tuple]) -> dict[str, str | None]:
    output = model_cfg.get("output", {}) or {}
    # NOT: Önceden "binding_logit" anahtarı hardcode zorunluydu -- bu, graph'ı
    # supervised binding-prediction çıktı sözleşmesine kilitliyordu (bkz.
    # docs/architecture/PIPELINE_STAGE_MAP.md §10). Contrastive ön-eğitim gibi
    # farklı bir çıktı sözleşmesine (örn. "projection") ihtiyaç duyan graph'lar
    # için gevşetildi -- tek gerçek kısıt: output boş olamaz. Mevcut TÜM
    # config'ler zaten binding_logit tanımlıyor, bu değişiklik onları etkilemez.
    if not any(output.values()):
        raise GraphValidationError("model.output boş olamaz -- en az bir çıktı anahtarı tanımlanmalı.")

    for key, ref in output.items():
        if ref is None:
            continue
        if ref not in env:
            raise GraphValidationError(f"model.output.{key}: '{ref}' referansı bilinmeyen bir node/alana işaret ediyor.")

    return output


def _validate_lr_groups(model_cfg: dict, order: list[NodeSpec]) -> dict[str, dict]:
    lr_groups = model_cfg.get("lr_groups", {}) or {}
    for n in order:
        if n.lr_group and n.lr_group not in lr_groups:
            raise GraphValidationError(
                f"Node '{n.id}': lr_group '{n.lr_group}' model.lr_groups içinde tanımlı değil."
            )
    for name, cfg in lr_groups.items():
        if "lr" not in cfg:
            raise GraphValidationError(f"lr_groups.{name}: 'lr' alanı zorunlu.")
    return lr_groups
