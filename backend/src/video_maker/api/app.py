from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from video_maker.api.tasks import run_workflow_task, task_manager
from video_maker.config import get_settings
from video_maker.nodes.base import NODE_REGISTRY
from video_maker.nodes.executor import load_workflow
from video_maker.paths import status_for_tasks


app = FastAPI(title="Video Maker", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WorkflowRunRequest(BaseModel):
    workflow: dict[str, Any] | None = None
    workflow_path: str | None = None
    task: str | None = None
    quant: str | None = None
    dtype: str | None = None


class I2VRunRequest(BaseModel):
    image_path: str
    prompt: str
    negative_prompt: str | None = None
    preset: str = "draft"
    seed: int = 42
    quant: str | None = None
    filename: str | None = None


class T2VRunRequest(BaseModel):
    prompt: str
    negative_prompt: str | None = None
    preset: str = "draft"
    seed: int = 42
    quant: str | None = None
    filename: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    settings = get_settings()
    tasks = status_for_tasks(
        settings.models_dir,
        quant=settings.default_quant,
        configs_dir=settings.configs_dir,
    )
    ready_any = any(t["ready"] for t in tasks.values())
    missing_all = sorted({m for t in tasks.values() for m in t["missing"]})
    return {
        "models_dir": str(settings.models_dir),
        "quant": settings.default_quant,
        "ready": ready_any,
        "tasks": tasks,
        "hint": None
        if all(t["ready"] for t in tasks.values())
        else "Run `make download-models ARGS='--task all'` (or --task i2v / --task t2v).",
        "missing": missing_all,
    }


@app.get("/api/nodes")
def list_nodes() -> dict[str, Any]:
    from video_maker.nodes import i2v_nodes  # noqa: F401

    items = []
    for name, cls in sorted(NODE_REGISTRY.items()):
        items.append({"type": name, "inputs": cls.inputs, "outputs": cls.outputs})
    return {"nodes": items}


@app.get("/api/workflows")
def list_workflows() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[4] / "workflows"
    files = sorted(root.glob("*.json")) + sorted(root.glob("*.yaml"))
    return {"workflows": [{"name": f.stem, "path": str(f)} for f in files]}


def _start_workflow(
    workflow: dict[str, Any],
    *,
    kind: str,
    quant: str | None,
    dtype: str | None,
    task: str,
) -> dict[str, Any]:
    settings = get_settings()
    job = task_manager.create(kind)
    thread = threading.Thread(
        target=run_workflow_task,
        kwargs={
            "task_id": job.id,
            "workflow": workflow,
            "models_dir": settings.models_dir,
            "outputs_dir": settings.outputs_dir,
            "configs_dir": settings.configs_dir,
            "quant": quant or settings.default_quant,
            "dtype_name": dtype or settings.torch_dtype,
            "task": task,
        },
        daemon=True,
    )
    thread.start()
    return {"task_id": job.id}


@app.post("/api/workflows/run")
def run_workflow(body: WorkflowRunRequest) -> dict[str, Any]:
    if body.workflow is None and not body.workflow_path:
        raise HTTPException(400, "Provide workflow or workflow_path")

    if body.workflow is not None:
        workflow = body.workflow
    else:
        path = Path(body.workflow_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[4] / path
        workflow = load_workflow(path)

    task = body.task or workflow.get("task") or "i2v"
    return _start_workflow(
        workflow,
        kind="workflow",
        quant=body.quant,
        dtype=body.dtype,
        task=task,
    )


@app.post("/api/i2v/run")
def run_i2v_api(body: I2VRunRequest) -> dict[str, Any]:
    workflow = {
        "name": "api_i2v",
        "task": "i2v",
        "nodes": [
            {"id": "load_models", "type": "LoadGGUFExpert", "params": {"task": "i2v"}},
            {"id": "load_image", "type": "LoadImage", "params": {"path": body.image_path}},
            {"id": "prompt", "type": "Prompt", "params": {"text": body.prompt}},
            {
                "id": "neg",
                "type": "NegativePrompt",
                "params": {"text": body.negative_prompt or ""},
            },
            {
                "id": "sampler",
                "type": "WanI2VSampler",
                "params": {"preset": body.preset, "seed": body.seed},
            },
            {
                "id": "save",
                "type": "SaveVideo",
                "params": {"filename": body.filename or f"api_i2v_{body.seed}.mp4"},
            },
        ],
        "links": [
            {
                "from_node": "load_models",
                "from_output": "models",
                "to_node": "sampler",
                "to_input": "models",
            },
            {
                "from_node": "load_image",
                "from_output": "image",
                "to_node": "sampler",
                "to_input": "image",
            },
            {
                "from_node": "prompt",
                "from_output": "prompt",
                "to_node": "sampler",
                "to_input": "prompt",
            },
            {
                "from_node": "neg",
                "from_output": "negative_prompt",
                "to_node": "sampler",
                "to_input": "negative_prompt",
            },
            {
                "from_node": "sampler",
                "from_output": "frames",
                "to_node": "save",
                "to_input": "frames",
            },
            {
                "from_node": "sampler",
                "from_output": "meta",
                "to_node": "save",
                "to_input": "meta",
            },
        ],
    }
    return _start_workflow(workflow, kind="i2v", quant=body.quant, dtype=None, task="i2v")


@app.post("/api/t2v/run")
def run_t2v_api(body: T2VRunRequest) -> dict[str, Any]:
    workflow = {
        "name": "api_t2v",
        "task": "t2v",
        "nodes": [
            {"id": "load_models", "type": "LoadGGUFExpert", "params": {"task": "t2v"}},
            {"id": "prompt", "type": "Prompt", "params": {"text": body.prompt}},
            {
                "id": "neg",
                "type": "NegativePrompt",
                "params": {"text": body.negative_prompt or ""},
            },
            {
                "id": "sampler",
                "type": "WanT2VSampler",
                "params": {"preset": body.preset, "seed": body.seed},
            },
            {
                "id": "save",
                "type": "SaveVideo",
                "params": {"filename": body.filename or f"api_t2v_{body.seed}.mp4"},
            },
        ],
        "links": [
            {
                "from_node": "load_models",
                "from_output": "models",
                "to_node": "sampler",
                "to_input": "models",
            },
            {
                "from_node": "prompt",
                "from_output": "prompt",
                "to_node": "sampler",
                "to_input": "prompt",
            },
            {
                "from_node": "neg",
                "from_output": "negative_prompt",
                "to_node": "sampler",
                "to_input": "negative_prompt",
            },
            {
                "from_node": "sampler",
                "from_output": "frames",
                "to_node": "save",
                "to_input": "frames",
            },
            {
                "from_node": "sampler",
                "from_output": "meta",
                "to_node": "save",
                "to_input": "meta",
            },
        ],
    }
    return _start_workflow(workflow, kind="t2v", quant=body.quant, dtype=None, task="t2v")


@app.get("/api/tasks")
def list_tasks() -> dict[str, Any]:
    return {"tasks": [t.to_dict() for t in task_manager.list()]}


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    task = task_manager.get(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task.to_dict()
