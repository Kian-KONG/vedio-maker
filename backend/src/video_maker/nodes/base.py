from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class NodeContext:
    """Shared execution context passed through the graph."""

    models_dir: Any
    outputs_dir: Any
    configs_dir: Any
    task: str = "i2v"
    quant: str = "Q4_K_M"
    dtype_name: str = "bfloat16"
    cache: dict[str, Any] = field(default_factory=dict)
    progress: Callable[[str, float], None] | None = None

    def report(self, message: str, progress: float = 0.0) -> None:
        if self.progress:
            self.progress(message, progress)


class Node(ABC):
    type_name: str = "Node"
    inputs: dict[str, str] = {}
    outputs: dict[str, str] = {}

    def __init__(self, node_id: str, params: dict[str, Any] | None = None):
        self.node_id = node_id
        self.params = params or {}

    @abstractmethod
    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


NODE_REGISTRY: dict[str, type[Node]] = {}


def register_node(cls: type[Node]) -> type[Node]:
    NODE_REGISTRY[cls.type_name] = cls
    return cls


def create_node(type_name: str, node_id: str, params: dict[str, Any] | None = None) -> Node:
    if type_name not in NODE_REGISTRY:
        raise KeyError(f"Unknown node type: {type_name}. Known: {sorted(NODE_REGISTRY)}")
    return NODE_REGISTRY[type_name](node_id, params)
