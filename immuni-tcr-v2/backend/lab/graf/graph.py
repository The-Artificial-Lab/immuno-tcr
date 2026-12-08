"""
GRAPH.PY -- config-driven model graph runner (GraphModel)
================================================================
PURPOSE:
Builds the validated `GraphIR` coming from
`graph_compiler.compile_graph()` out of real `nn.Module` components and
runs it in topological order on every `forward(batch)` call. The output
contract is fixed:

    forward(batch) -> {"binding_logit": Tensor, "safety_logit": Tensor | None}

RESPONSIBILITIES:
- Instantiate modules once per `weight_share` key (e.g. a shared ESM-2
  encoder, where `esm_cdr3b`/`esm_epitope` share one instance).
- Resolve `inputs` references through `_resolve()`: `"batch.<field>"`,
  `"<node_id>"`, `"<node_id>.<output>"`, or a list of these.
- **Execution log standard**: `forward(batch, trace=True)` writes a
  `{"node_id", "input_hash", "output_shape", "runtime_ms"}` record per node
  into `self.last_trace`, readable through `get_trace()`.
- **Runtime fallback validator**: `forward(batch, validate_runtime=True)`
  checks every node output for NaN/Inf, shape sanity (against OUTPUT_SPEC)
  and attention-mask consistency. Both flags default to `False`, so the
  training path pays nothing extra.
- **Strict/flex mode** (`mode="strict"|"flex"`, set in `__init__` or via
  `model_cfg["mode"]`): in `strict` mode (the default, used by CI and at
  the start of training) both `compile_graph` and the runtime validator
  raise `GraphValidationError`/`GraphRuntimeError` on a violation. In
  `flex` (research) mode the same violations are reported through
  `logger.warning` and execution continues, which is useful when trying
  new node combinations whose shapes are not settled yet. Structural
  errors -- unknown type, cycle, missing or surplus input -- are hard
  errors in both modes.
- `get_param_groups()`: builds the `{"params","lr","weight_decay","name"}`
  list that `get_discriminative_optimizer` expects, from the `lr_groups`
  config plus the per-node `lr_group` labels.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Core Models
- Uses: lab.graf.graph_compiler, lab.graf.components, torch
- Used by: lab.graf.factory (build_model), lab.pipelines.train/evaluate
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

# Attention-mask input -> the hidden-state input it belongs to (used for the
# L-dimension consistency check).
_MASK_HIDDEN_PAIR = {
    "mask": "hidden",
    "cdr3b_mask": "cdr3b",
    "epitope_mask": "epitope",
}


class GraphRuntimeError(Exception):
    """Errors detected during `forward(..., validate_runtime=True)`."""


class GraphModel(nn.Module):
    """Config-driven graph model, assembled from components like a puzzle."""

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
            "GraphModel ready: %d nodes, %d unique modules, hidden_dim=%d, mode=%s, params=%s",
            len(self.ir.nodes), len(modules), self.ir.hidden_dim, self.mode, f"{n_params:,}",
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _run_nodes(self, batch: dict, trace_log: list[dict] | None = None,
                    validate_runtime: bool = False) -> dict[str, dict[str, torch.Tensor]]:
        """Run every node in topological order and return `ctx`
        (node_id -> output dict). Shared by `forward()` and
        `get_intermediate_embeddings()`, so node execution lives in one place."""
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
        """Return intermediate node outputs (embeddings), for diagnostics and
        visualisation such as t-SNE or UMAP. Unlike `forward()`, this returns
        the output of ANY requested node, not just the final outputs in the
        `ir.output` map.

        Args:
            batch: an input batch in the same format as forward().
            node_ids: the node ids to return. If None, every node's output is
                returned.

        Returns:
            {node_id: Tensor}. For multi-output nodes (more than one `outputs`
            field) the key is `node_id.output_field` instead of `node_id`.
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
        """Cheap content signature, for reproduction and regression comparisons."""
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
        """The record of the last `forward(..., trace=True or validate_runtime=True)` call."""
        return self.last_trace

    # ------------------------------------------------------------------
    # Runtime fallback validator
    # ------------------------------------------------------------------

    def _report_runtime(self, message: str) -> None:
        """Raise GraphRuntimeError in strict mode; log a warning in flex mode."""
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
                self._report_runtime(f"Node '{node.id}' ({node.type}): output '{out_field}' produced NaN/Inf.")
                continue

            spec = comp_cls.OUTPUT_SPEC.get(out_field)
            if spec is None:
                continue
            tokens = _parse_shape_spec(spec)
            if tensor.dim() != len(tokens):
                self._report_runtime(
                    f"Node '{node.id}' ({node.type}): output '{out_field}' expected "
                    f"{len(tokens)} dimensions, got {tensor.dim()} (shape={tuple(tensor.shape)})."
                )
                continue
            for axis, tok in enumerate(tokens):
                if tok == "D" and tensor.shape[axis] != hidden_dim:
                    self._report_runtime(
                        f"Node '{node.id}' ({node.type}): output '{out_field}' dim[{axis}]="
                        f"{tensor.shape[axis]} != hidden_dim={hidden_dim}."
                    )
                if tok.isdigit() and tensor.shape[axis] != int(tok):
                    self._report_runtime(
                        f"Node '{node.id}' ({node.type}): output '{out_field}' dim[{axis}]="
                        f"{tensor.shape[axis]} != expected {tok}."
                    )

        for arg, value in kwargs.items():
            if not arg.endswith("mask") or value is None or not torch.is_tensor(value):
                continue
            unique_vals = torch.unique(value)
            if not torch.all((unique_vals == 0) | (unique_vals == 1)):
                self._report_runtime(f"Node '{node.id}' ({node.type}): input '{arg}' contains values outside {{0,1}}.")

            hidden_arg = _MASK_HIDDEN_PAIR.get(arg)
            hidden = kwargs.get(hidden_arg) if hidden_arg else None
            if hidden is not None and torch.is_tensor(hidden) and value.shape[1] != hidden.shape[1]:
                self._report_runtime(
                    f"Node '{node.id}' ({node.type}): '{arg}' L dimension ({value.shape[1]}) "
                    f"does not match '{hidden_arg}' L dimension ({hidden.shape[1]})."
                )

    # ------------------------------------------------------------------
    # Discriminative LR
    # ------------------------------------------------------------------

    def get_param_groups(self) -> list[dict]:
        """Build parameter groups from the `lr_groups` config plus the per-node
        `lr_group` labels.

        If `node.lr_group_overrides` is given (name substring -> lr_group
        name), specific parameters INSIDE a module can be routed to a group
        other than the node's main `lr_group` -- for instance when a small
        newly added sub-module should learn at a much higher or lower LR."""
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
