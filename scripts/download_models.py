#!/usr/bin/env python3
"""Download Wan2.2 I2V/T2V assets from ModelScope.

Not run during `make setup`. Examples:
  make download-models ARGS='--task all --dry-run'
  make download-models ARGS='--task i2v'
  make download-models ARGS='--task t2v --quant Q6_K'
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml


def load_catalog(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_gguf_file(component: dict[str, Any], quant: str) -> str:
    files = component.get("files") or {}
    if quant not in files:
        available = ", ".join(sorted(files))
        raise SystemExit(f"Quant '{quant}' not found. Available: {available}")
    return files[quant]


def download_modelscope(
    model_id: str,
    local_dir: Path,
    *,
    allow_patterns: list[str] | None = None,
    dry_run: bool = False,
) -> None:
    print(f"[modelscope] {model_id} -> {local_dir}")
    if allow_patterns:
        print(f"  allow_patterns: {allow_patterns}")
    if dry_run:
        print("  dry-run: skip download")
        return

    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as exc:
        raise SystemExit("modelscope is not installed. Run `make setup` first.") from exc

    kwargs: dict[str, Any] = {"local_dir": str(local_dir)}
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    snapshot_download(model_id, **kwargs)


def download_single_file(
    model_id: str,
    file_path: str,
    dest: Path,
    *,
    dry_run: bool = False,
) -> None:
    print(f"[modelscope] {model_id}/{file_path} -> {dest}")
    if dry_run:
        print("  dry-run: skip download")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope.hub.file_download import model_file_download
    except ImportError as exc:
        raise SystemExit("modelscope is not installed. Run `make setup` first.") from exc

    downloaded = Path(model_file_download(model_id, file_path))
    if downloaded.resolve() != dest.resolve():
        shutil.copy2(downloaded, dest)


def process_component(
    name: str,
    component: dict[str, Any],
    *,
    task_root: Path,
    quant: str,
    dry_run: bool,
) -> None:
    kind = component["kind"]
    model_id = component["id"]
    local_dir = task_root / component["local_dir"]

    print(f"\n==> {name}: {component.get('description', '')}")

    if kind == "gguf":
        rel = resolve_gguf_file(component, quant)
        dest = local_dir / Path(rel).name
        download_single_file(model_id, rel, dest, dry_run=dry_run)
        return

    if kind == "diffusers_subdir":
        subfolders = component.get("subfolders") or [component["subfolder"]]
        patterns = [f"{sub}/*" for sub in subfolders]
        download_modelscope(
            model_id,
            task_root / "diffusers_base",
            allow_patterns=patterns,
            dry_run=dry_run,
        )
        marker = local_dir / f"{name}.SOURCE.txt"
        if dry_run:
            print(f"  would write marker: {marker}")
            return
        local_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            f"source={model_id}\nsubfolders={','.join(subfolders)}\n"
            f"resolved_from={task_root / 'diffusers_base'}\n",
            encoding="utf-8",
        )
        return

    if kind == "diffusers_config":
        download_modelscope(
            model_id,
            task_root / component["local_dir"],
            allow_patterns=component.get("allow_patterns"),
            dry_run=dry_run,
        )
        return

    raise SystemExit(f"Unknown component kind: {kind}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--quant", default="")
    parser.add_argument("--mirror", default="modelscope")
    parser.add_argument(
        "--task",
        default="all",
        help="i2v | t2v | all",
    )
    parser.add_argument(
        "--components",
        default="",
        help="Comma-separated component names; empty means task.required",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mirror != "modelscope":
        raise SystemExit("Only modelscope mirror is supported currently.")

    catalog = load_catalog(args.config)
    tasks = catalog["tasks"]
    quant = args.quant or catalog.get("quant_default", "Q4_K_M")

    if args.task == "all":
        selected_tasks = list(tasks.keys())
    elif args.task in tasks:
        selected_tasks = [args.task]
    else:
        raise SystemExit(f"Unknown task '{args.task}'. Available: {', '.join(tasks)}")

    print(f"Mirror: {args.mirror}")
    print(f"Models dir: {args.models_dir}")
    print(f"Quant: {quant}")
    print(f"Tasks: {', '.join(selected_tasks)}")
    if args.dry_run:
        print("Mode: dry-run (no files will be downloaded)")

    for task_name in selected_tasks:
        task = tasks[task_name]
        task_root = args.models_dir / task["local_root"]
        components = task["components"]
        if args.components.strip():
            selected = [c.strip() for c in args.components.split(",") if c.strip()]
        else:
            selected = list(task.get("required") or components.keys())

        missing = [name for name in selected if name not in components]
        if missing:
            raise SystemExit(f"[{task_name}] Unknown components: {', '.join(missing)}")

        print(f"\n######## task={task_name} root={task_root}")
        for name in selected:
            process_component(
                name,
                components[name],
                task_root=task_root,
                quant=quant,
                dry_run=args.dry_run,
            )

    print("\nDone.")
    if args.dry_run:
        print("Re-run without --dry-run to download.")
    else:
        print(f"Assets are under: {args.models_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
