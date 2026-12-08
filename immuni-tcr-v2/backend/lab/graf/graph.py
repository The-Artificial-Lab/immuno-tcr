"""
GRAPH.PY — Config-Driven Model Graph Çalıştırıcısı (GraphModel)
================================================================
AMAÇ:
`graph_compiler.compile_graph()`'dan gelen doğrulanmış `GraphIR`'ı, gerçek
`nn.Module` bileşenlerinden kurar ve `forward(batch)` çağrısında topolojik
sırada çalıştırır. Çıkış sözleşmesi sabittir:

    forward(batch) -> {"binding_logit": Tensor, "safety_logit": Tensor | None}

TEMEL SORUMLULUKLAR:
- `weight_share` anahtarına göre tekil modül örnekleri kurar (örn. paylaşımlı
  ESM-2 encoder — `esm_cdr3b`/`esm_epitope` aynı örneği paylaşır).
- `inputs` referanslarını (`"batch.<alan>"` / `"<node_id>"` /
  `"<node_id>.<çıktı>"` veya bunların listesi) `_resolve()` ile çözer.
- **Execution log standardı**: `forward(batch, trace=True)` her node için
  `{"node_id", "input_hash", "output_shape", "runtime_ms"}` kayıtlarını
  `self.last_trace`'e yazar (`get_trace()` ile okunur).
- **Runtime fallback validator**: `forward(batch, validate_runtime=True)`
  her node çıktısı için NaN/Inf, shape-sanity (OUTPUT_SPEC'e göre) ve
  attention-mask tutarlılık kontrolleri yapar. Her iki bayrak da varsayılan
  `False` — eğitim yolunda ek maliyet sıfırdır.
- **Strict/Flex mode** (`mode="strict"|"flex"`, `__init__`'te veya
  `model_cfg["mode"]` ile): `strict` (varsayılan, CI/training start) modda
  hem `compile_graph` hem de runtime validator ihlallerde
  `GraphValidationError`/`GraphRuntimeError` fırlatır. `flex` (research)
  modda aynı ihlaller `logger.warning` ile bildirilir, çalışma durmaz —
  henüz boyutları netleşmemiş yeni node kombinasyonlarını denerken
  kullanılır. Yapısal hatalar (bilinmeyen tip, döngü, eksik/fazla input)
  her iki modda da hard error'dır.
- `get_param_groups()`: `lr_groups` config'i + per-node `lr_group`
  etiketlerinden, `get_discriminative_optimizer`'ın beklediği
  `{"params","lr","weight_decay","name"}` listesini üretir.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Core Models
- Kullanır: lab.graf.graph_compiler, lab.graf.components, torch
- Kullanılır by: lab.graf.factory (build_model), lab.pipelines.train/evaluate
================================================================
"""
from __future__ import annotations

import hashlib
import logging
import time

import torch
import torch.nn as nn

from lab.graf.components import COMPONENT_REGISTRY
from lab.graf.graph_compiler import NodeSpec, _parse_shape_spec, compile_graph

logger = logging.getLogger(__name__)

# Attention-mask girdisi -> karşılık geldiği hidden-state girdisi (L boyutu
# tutarlılık kontrolü için).
_MASK_HIDDEN_PAIR = {
    "mask": "hidden",
    "cdr3b_mask": "cdr3b",
    "epitope_mask": "epitope",
}


class GraphRuntimeError(Exception):
    """`forward(..., validate_runtime=True)` sırasında tespit edilen hatalar."""


class GraphModel(nn.Module):
    """Config-driven, puzzle-gibi birleştirilmiş graph modeli."""

    def __init__(self, model_cfg: dict, mode: str | None = None):
        super().__init__()
        self.ir = compile_graph(model_cfg, mode=mode)
        self.mode = self.ir.mode

        modules: dict[str, nn.Module] = {}
        for node in self.ir.nodes:
            key = node.weight_share or node.id
            if key in modules:
                continue
            comp_cls = COMPONENT_REGISTRY[node.type]
            modules[key] = comp_cls(**node.params)
        self.modules_by_key = nn.ModuleDict(modules)

        self.last_trace: list[dict] = []

        n_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "GraphModel hazır: %d node, %d benzersiz modül, hidden_dim=%d, mode=%s, params=%s",
            len(self.ir.nodes), len(modules), self.ir.hidden_dim, self.mode, f"{n_params:,}",
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _run_nodes(self, batch: dict, trace_log: list[dict] | None = None,
                    validate_runtime: bool = False) -> dict[str, dict[str, torch.Tensor]]:
        """Tüm node'ları topolojik sırada çalıştırıp `ctx` (node_id -> çıktı dict)
        döndürür. `forward()` ve `get_intermediate_embeddings()` tarafından ortak
        kullanılır — node-çalıştırma mantığı tek yerde."""
        ctx: dict[str, dict[str, torch.Tensor]] = {}

        for node in self.ir.nodes:
            kwargs = {arg: self._resolve(ref, batch, ctx) for arg, ref in node.inputs.items()}
            module = self.modules_by_key[node.weight_share or node.id]

            if trace_log is not None:
                t0 = time.perf_counter()
                raw_out = module(**kwargs)
                runtime_ms = (time.perf_counter() - t0) * 1000.0
            else:
                raw_out = module(**kwargs)
                runtime_ms = None

            out_dict = self._normalize_output(node, raw_out)
            ctx[node.id] = out_dict

            if trace_log is not None:
                trace_log.append(self._trace_record(node, kwargs, out_dict, runtime_ms))

            if validate_runtime:
                self._validate_runtime_node(node, kwargs, out_dict)

        return ctx

    def forward(self, batch: dict, trace: bool = False, validate_runtime: bool = False) -> dict:
        trace_log: list[dict] | None = [] if (trace or validate_runtime) else None
        ctx = self._run_nodes(batch, trace_log=trace_log, validate_runtime=validate_runtime)

        if trace_log is not None:
            self.last_trace = trace_log

        return {
            key: (self._resolve(ref, batch, ctx) if ref is not None else None)
            for key, ref in self.ir.output.items()
        }

    def get_intermediate_embeddings(self, batch: dict, node_ids: list[str] | None = None) -> dict[str, torch.Tensor]:
        """Ara katman (node) çıktılarını (embedding'leri) döndürür — t-SNE/UMAP
        gibi teşhis/görselleştirme analizleri için. `forward()`'dan farklı olarak
        sadece `ir.output` haritasındaki nihai çıktıları değil, İSTENEN herhangi
        bir node'un çıktısını verir.

        Args:
            batch: forward() ile aynı formatta girdi batch'i.
            node_ids: Döndürülecek node id'lerinin listesi. None ise TÜM node'ların
                çıktıları döndürülür.

        Returns:
            {node_id: Tensor} — çok-çıktılı node'lar için (birden fazla `outputs`
            alanı varsa) `node_id` yerine `node_id.output_field` anahtarı kullanılır.
        """
        with torch.no_grad():
            ctx = self._run_nodes(batch)

        result: dict[str, torch.Tensor] = {}
        for node_id, out_dict in ctx.items():
            if node_ids is not None and node_id not in node_ids:
                continue
            if len(out_dict) == 1:
                result[node_id] = next(iter(out_dict.values()))
            else:
                for field, tensor in out_dict.items():
                    result[f"{node_id}.{field}"] = tensor
        return result

    @staticmethod
    def _normalize_output(node: NodeSpec, raw_out) -> dict[str, torch.Tensor]:
        if isinstance(raw_out, dict):
            return raw_out
        if isinstance(raw_out, tuple):
            return dict(zip(node.outputs, raw_out))
        return {node.outputs[0]: raw_out}

    @staticmethod
    def _resolve(ref, batch: dict, ctx: dict):
        if ref is None:
            return None
        if isinstance(ref, list):
            return [GraphModel._resolve(r, batch, ctx) for r in ref]
        if ref.startswith("batch."):
            return batch[ref[len("batch."):]]
        if "." in ref:
            node_id, out_field = ref.split(".", 1)
            return ctx[node_id][out_field]
        return ctx[ref]["out"]

    # ------------------------------------------------------------------
    # Execution log (trace)
    # ------------------------------------------------------------------

    @staticmethod
    def _input_hash(value):
        """Düşük maliyetli içerik imzası — reprodüksiyon/regresyon karşılaştırması için."""
        if value is None:
            return None
        if isinstance(value, list):
            return [GraphModel._input_hash(v) for v in value]
        if not torch.is_tensor(value):
            return None
        t = value.detach()
        total = t.float().sum().item()
        return hashlib.sha1(f"{tuple(t.shape)}|{t.dtype}|{total:.6f}".encode()).hexdigest()[:12]

    @classmethod
    def _trace_record(cls, node: NodeSpec, kwargs: dict, out_dict: dict, runtime_ms: float) -> dict:
        input_hash = {arg: cls._input_hash(v) for arg, v in kwargs.items()}
        if len(input_hash) == 1:
            input_hash = next(iter(input_hash.values()))

        if len(out_dict) == 1:
            output_shape = tuple(next(iter(out_dict.values())).shape)
        else:
            output_shape = {k: tuple(v.shape) for k, v in out_dict.items()}

        return {
            "node_id": node.id,
            "input_hash": input_hash,
            "output_shape": output_shape,
            "runtime_ms": runtime_ms,
        }

    def get_trace(self) -> list[dict]:
        """Son `forward(..., trace=True veya validate_runtime=True)` çağrısının kaydı."""
        return self.last_trace

    # ------------------------------------------------------------------
    # Runtime fallback validator
    # ------------------------------------------------------------------

    def _report_runtime(self, message: str) -> None:
        """strict modda GraphRuntimeError fırlatır, flex modda uyarı loglar."""
        if self.mode == "strict":
            raise GraphRuntimeError(message)
        logger.warning("[flex mode] %s", message)

    def _validate_runtime_node(self, node: NodeSpec, kwargs: dict, out_dict: dict) -> None:
        comp_cls = COMPONENT_REGISTRY[node.type]
        hidden_dim = self.ir.hidden_dim

        for out_field, tensor in out_dict.items():
            if not torch.is_tensor(tensor):
                continue
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                self._report_runtime(f"Node '{node.id}' ({node.type}): çıktı '{out_field}' NaN/Inf üretti.")
                continue

            spec = comp_cls.OUTPUT_SPEC.get(out_field)
            if spec is None:
                continue
            tokens = _parse_shape_spec(spec)
            if tensor.dim() != len(tokens):
                self._report_runtime(
                    f"Node '{node.id}' ({node.type}): çıktı '{out_field}' beklenen boyut sayısı="
                    f"{len(tokens)}, gerçek={tensor.dim()} (shape={tuple(tensor.shape)})."
                )
                continue
            for axis, tok in enumerate(tokens):
                if tok == "D" and tensor.shape[axis] != hidden_dim:
                    self._report_runtime(
                        f"Node '{node.id}' ({node.type}): çıktı '{out_field}' boyutu[{axis}]="
                        f"{tensor.shape[axis]} != hidden_dim={hidden_dim}."
                    )
                if tok.isdigit() and tensor.shape[axis] != int(tok):
                    self._report_runtime(
                        f"Node '{node.id}' ({node.type}): çıktı '{out_field}' boyutu[{axis}]="
                        f"{tensor.shape[axis]} != beklenen {tok}."
                    )

        for arg, value in kwargs.items():
            if not arg.endswith("mask") or value is None or not torch.is_tensor(value):
                continue
            unique_vals = torch.unique(value)
            if not torch.all((unique_vals == 0) | (unique_vals == 1)):
                self._report_runtime(f"Node '{node.id}' ({node.type}): girdi '{arg}' {{0,1}} dışında değer içeriyor.")

            hidden_arg = _MASK_HIDDEN_PAIR.get(arg)
            hidden = kwargs.get(hidden_arg) if hidden_arg else None
            if hidden is not None and torch.is_tensor(hidden) and value.shape[1] != hidden.shape[1]:
                self._report_runtime(
                    f"Node '{node.id}' ({node.type}): '{arg}' L boyutu ({value.shape[1]}) "
                    f"'{hidden_arg}' L boyutu ({hidden.shape[1]}) ile uyuşmuyor."
                )

    # ------------------------------------------------------------------
    # Discriminative LR
    # ------------------------------------------------------------------

    def get_param_groups(self) -> list[dict]:
        """`lr_groups` config'i + per-node `lr_group` etiketlerinden parametre grupları üretir.

        `node.lr_group_overrides` verilmişse (isim alt-dizgisi -> lr_group adı),
        bir modülün İÇİNDEKİ belli parametreler ana `node.lr_group`'tan farklı
        bir gruba yönlendirilebilir (örn. yeni eklenen küçük bir alt-modülün
        çok daha yüksek/düşük bir LR ile öğrenmesi gerektiğinde)."""
        groups: dict[str, list[torch.nn.Parameter]] = {}
        seen_keys: set[str] = set()

        for node in self.ir.nodes:
            if not node.lr_group:
                continue
            key = node.weight_share or node.id
            if key in seen_keys:
                continue
            seen_keys.add(key)

            overrides = node.lr_group_overrides or {}
            if not overrides:
                groups.setdefault(node.lr_group, []).extend(self.modules_by_key[key].parameters())
                continue

            for pname, p in self.modules_by_key[key].named_parameters():
                target_group = node.lr_group
                for substring, override_group in overrides.items():
                    if substring in pname:
                        target_group = override_group
                        break
                groups.setdefault(target_group, []).append(p)

        result = []
        for name, params in groups.items():
            cfg = self.ir.lr_groups[name]
            result.append({
                "params": params,
                "lr": cfg["lr"],
                "weight_decay": cfg.get("weight_decay", 0.0),
                "name": name,
            })
        return result
