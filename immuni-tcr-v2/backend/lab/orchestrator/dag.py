"""
DAG.PY -- task dependency graph manager
================================================================
PURPOSE:
Declares how pipeline tasks depend on one another, detects cycles and
determines the execution order (topological sort).

RESPONSIBILITIES:
- Manage the DAGNode and DAGGraph data structures.
- Produce a deterministic topological order with Kahn's algorithm.
- Validate missing dependencies and cycles before anything runs.

PLACE IN THE ARCHITECTURE & DEPENDENCIES:
- Layer: Orchestrator (core)
- Uses: collections.deque, dataclasses, hashlib
- Used by: lab.orchestrator.pipeline, lab.orchestrator.executor
================================================================
"""
from __future__ import annotations
import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

@dataclass
class DAGNode:
    """A single executable unit."""
    name: str
    task_fn: Callable[..., Any]
    deps: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    optional: bool = False
    enabled: bool = True
    description: str = ""

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DAGNode) and self.name == other.name

class DAGGraph:
    """Directed acyclic graph (DAG) of pipeline tasks."""
    
    def __init__(self) -> None:
        self._nodes: dict[str, DAGNode] = {}

    def add_node(self, node: DAGNode) -> None:
        if node.name in self._nodes:
            raise ValueError(f"The DAG already contains a node named '{node.name}'.")
        self._nodes[node.name] = node

    def add_nodes(self, nodes: list[DAGNode]) -> None:
        for n in nodes:
            self.add_node(n)

    def get_node(self, name: str) -> DAGNode:
        if name not in self._nodes:
            raise KeyError(f"Node '{name}' was not found in the DAG.")
        return self._nodes[name]

    def all_nodes(self) -> list[DAGNode]:
        return list(self._nodes.values())

    def node_names(self) -> list[str]:
        return list(self._nodes.keys())

    def validate(self) -> None:
        """Raise ValueError if a dependency is missing or a cycle exists."""
        for node in self._nodes.values():
            for dep in node.deps:
                if dep not in self._nodes:
                    raise ValueError(f"Node '{node.name}' depends on '{dep}', which does not exist.")
        
        cycles = detect_cycles(self)
        if cycles:
            raise ValueError(f"Cycle detected in the DAG: {' -> '.join(cycles)}")

    def topological_sort(self) -> list[DAGNode]:
        """A valid execution order via Kahn's algorithm (deterministic)."""
        return topological_sort(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [{"name": n.name, "deps": n.deps, "optional": n.optional, "enabled": n.enabled} for n in self._nodes.values()],
            "edges": [{"from": dep, "to": n.name} for n in self._nodes.values() for dep in n.deps],
        }

    def stable_hash(self) -> str:
        serialised = str(sorted((n.name, tuple(sorted(n.deps)), n.enabled) for n in self._nodes.values()))
        return hashlib.sha256(serialised.encode()).hexdigest()


def topological_sort(graph: DAGGraph) -> list[DAGNode]:
    in_degree = {node.name: len(node.deps) for node in graph.all_nodes()}
    queue = deque(sorted(name for name, deg in in_degree.items() if deg == 0))
    result: list[DAGNode] = []

    while queue:
        name = queue.popleft()
        node = graph.get_node(name)
        result.append(node)
        
        children = sorted(n.name for n in graph.all_nodes() if name in n.deps)
        for child in children:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(result) != len(graph.node_names()):
        raise RuntimeError("Topological sort failed -- the graph contains a cycle.")
    return result


def detect_cycles(graph: DAGGraph) -> list[str]:
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {name: WHITE for name in graph.node_names()}
    parent: dict[str, str | None] = {name: None for name in graph.node_names()}
    cycle_path: list[str] = []

    def dfs(name: str) -> bool:
        color[name] = GRAY
        node = graph.get_node(name)
        for dep in node.deps:
            if color[dep] == GRAY:
                path = [dep, name]
                cur = name
                while parent[cur] is not None and parent[cur] != dep:
                    cur = parent[cur]  # type: ignore
                    path.append(cur)
                cycle_path.extend(reversed(path))
                return True
            if color[dep] == WHITE:
                parent[dep] = name
                if dfs(dep):
                    return True
        color[name] = BLACK
        return False

    for name in sorted(graph.node_names()):
        if color[name] == WHITE:
            if dfs(name):
                return cycle_path
    return []