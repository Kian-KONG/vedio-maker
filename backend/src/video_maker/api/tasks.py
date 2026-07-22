from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class TaskStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


@dataclass
class Task:
    id: str
    kind: str
    status: TaskStatus = TaskStatus.queued
    message: str = ""
    progress: float = 0.0
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status.value,
            "message": self.message,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TaskManager:
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._lock = threading.Lock()

    def create(self, kind: str) -> Task:
        task = Task(id=str(uuid.uuid4()), kind=kind)
        with self._lock:
            self._tasks[task.id] = task
        return task

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self) -> list[Task]:
        with self._lock:
            return sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)

    def update(
        self,
        task_id: str,
        *,
        status: TaskStatus | None = None,
        message: str | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            task = self._tasks[task_id]
            if status is not None:
                task.status = status
            if message is not None:
                task.message = message
            if progress is not None:
                task.progress = progress
            if result is not None:
                task.result = result
            if error is not None:
                task.error = error
            task.touch()


task_manager = TaskManager()


def run_workflow_task(
    task_id: str,
    workflow: dict[str, Any],
    *,
    models_dir: Path,
    outputs_dir: Path,
    configs_dir: Path,
    quant: str,
    dtype_name: str,
    task: str = "i2v",
) -> None:
    from video_maker.nodes.executor import execute_workflow

    def progress(message: str, value: float) -> None:
        task_manager.update(
            task_id,
            status=TaskStatus.running,
            message=message,
            progress=value,
        )

    try:
        task_manager.update(task_id, status=TaskStatus.running, message="Starting", progress=0.0)
        result = execute_workflow(
            workflow,
            models_dir=models_dir,
            outputs_dir=outputs_dir,
            configs_dir=configs_dir,
            task=task,
            quant=quant,
            dtype_name=dtype_name,
            progress=progress,
        )
        task_manager.update(
            task_id,
            status=TaskStatus.succeeded,
            message="Done",
            progress=1.0,
            result={
                "output_path": result.get("output_path"),
                "node_types": result.get("node_types"),
            },
        )
    except Exception as exc:  # noqa: BLE001 - surface to API clients
        task_manager.update(
            task_id,
            status=TaskStatus.failed,
            message="Failed",
            error=str(exc),
            progress=1.0,
        )
