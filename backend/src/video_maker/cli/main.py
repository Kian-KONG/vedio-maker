from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_maker.nodes.executor import execute_workflow, load_workflow
from video_maker.paths import status_for_tasks
from video_maker.pipeline.i2v import run_i2v
from video_maker.pipeline.t2v import run_t2v


def _add_shared_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models-dir", type=Path, default=Path("./models"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--configs-dir", type=Path, default=Path("./configs"))
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--dtype", default="bfloat16")


def cmd_status(args: argparse.Namespace) -> int:
    payload = {
        "quant": args.quant,
        "tasks": status_for_tasks(
            args.models_dir, quant=args.quant, configs_dir=args.configs_dir
        ),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    ready = all(t["ready"] for t in payload["tasks"].values())
    if not ready:
        print("\nHint: make download-models ARGS='--task all'")
        return 1
    return 0


def cmd_i2v(args: argparse.Namespace) -> int:
    result = run_i2v(
        image_path=args.image,
        prompt=args.prompt,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        configs_dir=args.configs_dir,
        preset=args.preset,
        quant=args.quant,
        dtype_name=args.dtype,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        output_name=args.output,
    )
    print(json.dumps(result.__dict__, indent=2, default=str, ensure_ascii=False))
    return 0


def cmd_t2v(args: argparse.Namespace) -> int:
    result = run_t2v(
        prompt=args.prompt,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        configs_dir=args.configs_dir,
        preset=args.preset,
        quant=args.quant,
        dtype_name=args.dtype,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        output_name=args.output,
    )
    print(json.dumps(result.__dict__, indent=2, default=str, ensure_ascii=False))
    return 0


def cmd_workflow(args: argparse.Namespace) -> int:
    workflow = load_workflow(args.workflow)
    if args.image or args.prompt:
        by_id = {n["id"]: n for n in workflow["nodes"]}
        if args.image and "load_image" in by_id:
            by_id["load_image"]["params"]["path"] = str(args.image)
        if args.prompt and "prompt" in by_id:
            by_id["prompt"]["params"]["text"] = args.prompt

    def progress(message: str, value: float) -> None:
        print(f"[{value:5.1%}] {message}")

    result = execute_workflow(
        workflow,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        configs_dir=args.configs_dir,
        task=args.task or workflow.get("task", "i2v"),
        quant=args.quant,
        dtype_name=args.dtype,
        progress=progress,
    )
    print(json.dumps({"output_path": result.get("output_path")}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-maker")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="Check local I2V/T2V model assets")
    _add_shared_paths(status)
    status.set_defaults(func=cmd_status)

    i2v = sub.add_parser("i2v", help="Run image-to-video")
    _add_shared_paths(i2v)
    i2v.add_argument("--image", type=Path, required=True)
    i2v.add_argument("--prompt", required=True)
    i2v.add_argument("--negative-prompt", default=None)
    i2v.add_argument("--preset", default="draft")
    i2v.add_argument("--seed", type=int, default=42)
    i2v.add_argument("--output", default=None)
    i2v.set_defaults(func=cmd_i2v)

    t2v = sub.add_parser("t2v", help="Run text-to-video")
    _add_shared_paths(t2v)
    t2v.add_argument("--prompt", required=True)
    t2v.add_argument("--negative-prompt", default=None)
    t2v.add_argument("--preset", default="draft")
    t2v.add_argument("--seed", type=int, default=42)
    t2v.add_argument("--output", default=None)
    t2v.set_defaults(func=cmd_t2v)

    wf = sub.add_parser("workflow", help="Execute a node workflow JSON/YAML")
    _add_shared_paths(wf)
    wf.add_argument("--workflow", type=Path, required=True)
    wf.add_argument("--task", default=None, help="i2v or t2v (overrides workflow.task)")
    wf.add_argument("--image", type=Path, default=None)
    wf.add_argument("--prompt", default=None)
    wf.set_defaults(func=cmd_workflow)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
