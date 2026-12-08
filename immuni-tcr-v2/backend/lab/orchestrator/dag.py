"""
DAG.PY — Görev Bağımlılık Grafiği Yöneticisi
================================================================
AMAÇ:
Pipeline görevlerinin (tasks) birbirine olan bağımlılıklarını tanımlar, 
döngü (cycle) tespiti yapar ve yürütme sırasını (topological sort) belirler.

TEMEL SORUMLULUKLAR:
- DAGNode ve DAGGraph veri yapılarını yönetir.
- Kahn algoritması ile deterministik topolojik sıralama yapar.
- Eksik bağımlılıkları veya döngüleri çalıştırma öncesi doğrular.

MİMARİ KONUMU & BAĞIMLILIKLAR:
- Katman: Orchestrator (Çekirdek)
- Kullanır: collections.deque, dataclasses, hashlib
- Kullanılır by: lab.orchestrator.pipeline, lab.orchestrator.executor
================================================================
"""
from __future__ import annotations
import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

@dataclass
class DAGNode:
    """Tek bir yürütülebilir birim."""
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
    """Pipeline görevlerinin yönlendirilmiş döngüsüz grafiği (DAG)."""
    
    def __init__(self) -> None:
        self._nodes: dict[str, DAGNode] = {}

    def add_node(self, node: DAGNode) -> None:
        if node.name in self._nodes:
            raise ValueError(f"DAG zaten '{node.name}' adında bir düğüm içeriyor.")
        self._nodes[node.name] = node

    def add_nodes(self, nodes: list[DAGNode]) -> None:
        for n in nodes:
            self.add_node(n)

    def get_node(self, name: str) -> DAGNode:
        if name not in self._nodes:
            raise KeyError(f"Düğüm '{name}' DAG'de bulunamadı.")
        return self._nodes[name]

    def all_nodes(self) -> list[DAGNode]:
        return list(self._nodes.values())

    def node_names(self) -> list[str]:
        return list(self._nodes.keys())

    def validate(self) -> None:
        """Eksik bağımlılık veya döngü varsa ValueError fırlatır."""
        for node in self._nodes.values():
            for dep in node.deps:
                if dep not in self._nodes:
                    raise ValueError(f"Düğüm '{node.name}', mevcut olmayan '{dep}' düğümüne bağımlı.")
        
        cycles = detect_cycles(self)
        if cycles:
            raise ValueError(f"DAG'de döngü tespit edildi: {' -> '.join(cycles)}")

    def topological_sort(self) -> list[DAGNode]:
        """Kahn algoritması ile geçerli yürütme sırası (deterministik)."""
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
        raise RuntimeError("Topolojik sıralama başarısız — graf döngü içeriyor.")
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