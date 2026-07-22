from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import yaml

from video_maker.nodes import i2v_nodes  # noqa: F401  # register nodes
from video_maker.nodes.base import NODE_REGISTRY, NodeContext, create_node


def load_workflow(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".yaml", ".yml"}:
            return yaml.safe_load(f)
        import json

        return json.load(f)


def topological_order(nodes: dict[str, Any], links: list[dict[str, Any]]) -> list[str]:
    indegree = {nid: 0 for nid in nodes}
    graph: dict[str, list[str]] = defaultdict(list)
    for link in links:
        src = link["from_node"]
        dst = link["to_node"]
        graph[src].append(dst)
        indegree[dst] += 1

    queue = deque([nid for nid, deg in indegree.items() if deg == 0])
    order: list[str] = []
    while queue:
        nid = queue.popleft()
        order.append(nid)
        for nxt in graph[nid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(nodes):
        raise ValueError("Workflow graph has a cycle or disconnected dependency issue")
    return order


def execute_workflow(
    workflow: dict[str, Any],
    *,
    models_dir: Path,
    outputs_dir: Path,
    configs_dir: Path,
    task: str = "i2v",
    quant: str = "Q4_K_M",
    dtype_name: str = "bfloat16",
    progress=None,
) -> dict[str, Any]:
    nodes_spec = {n["id"]: n for n in workflow["nodes"]}
    links = workflow.get("links", [])
    order = topological_order(nodes_spec, links)

    # Map destination (node, input) -> (src_node, src_output)
    incoming: dict[tuple[str, str], tuple[str, str]] = {}
    for link in links:
        incoming[(link["to_node"], link["to_input"])] = (
            link["from_node"],
            link["from_output"],
        )

    ctx = NodeContext(
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        configs_dir=configs_dir,
        task=workflow.get("task", task),
        quant=quant,
        dtype_name=dtype_name,
        progress=progress,
    )

    results: dict[str, dict[str, Any]] = {}
    total = max(len(order), 1)
    for idx, node_id in enumerate(order):
        spec = nodes_spec[node_id]
        node = create_node(spec["type"], node_id, spec.get("params") or {})
        inputs: dict[str, Any] = {}
        for input_name in node.inputs:
            key = (node_id, input_name)
            if key not in incoming:
                continue
            src_node, src_out = incoming[key]
            inputs[input_name] = results[src_node][src_out]

        ctx.report(f"Running {spec['type']} ({node_id})", idx / total)
        results[node_id] = node.execute(ctx, inputs)

    ctx.report("Workflow complete", 1.0)
    # Prefer SaveVideo path as primary output.
    output_path = None
    for node_id in reversed(order):
        if nodes_spec[node_id]["type"] == "SaveVideo":
            output_path = results[node_id].get("path")
            break

    return {
        "outputs": results,
        "output_path": output_path,
        "node_types": sorted(NODE_REGISTRY.keys()),
    }
