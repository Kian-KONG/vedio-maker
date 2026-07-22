from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from video_maker.loaders.gguf import load_wan_models
from video_maker.nodes.base import Node, NodeContext, register_node
from video_maker.paths import load_presets
from video_maker.pipeline.common import export_video
from video_maker.pipeline.i2v import build_i2v_pipeline
from video_maker.pipeline.t2v import build_t2v_pipeline


@register_node
class LoadGGUFExpert(Node):
    type_name = "LoadGGUFExpert"
    outputs = {"models": "WanModels"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        task = self.params.get("task", ctx.task)
        quant = self.params.get("quant", ctx.quant)
        dtype_name = self.params.get("dtype", ctx.dtype_name)
        cache_key = f"models:{task}:{quant}:{dtype_name}"
        if cache_key in ctx.cache:
            return {"models": ctx.cache[cache_key]}
        ctx.report(f"Loading Wan {task.upper()} GGUF experts...", 0.05)
        models = load_wan_models(
            Path(ctx.models_dir),
            task=task,
            quant=quant,
            dtype_name=dtype_name,
            configs_dir=Path(ctx.configs_dir),
        )
        ctx.cache[cache_key] = models
        return {"models": models}


@register_node
class LoadImage(Node):
    type_name = "LoadImage"
    outputs = {"image": "IMAGE"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        path = Path(self.params["path"])
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return {"image": Image.open(path).convert("RGB")}


@register_node
class Prompt(Node):
    type_name = "Prompt"
    outputs = {"prompt": "STRING"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        return {"prompt": str(self.params.get("text", ""))}


@register_node
class NegativePrompt(Node):
    type_name = "NegativePrompt"
    outputs = {"negative_prompt": "STRING"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        text = self.params.get("text")
        if not text:
            presets = load_presets(Path(ctx.configs_dir), task=ctx.task)
            text = presets.get("negative_prompt_default", "")
        return {"negative_prompt": str(text)}


def _merge_preset(ctx: NodeContext, params: dict[str, Any], task: str) -> dict[str, Any]:
    preset_name = params.get("preset", "draft")
    presets = load_presets(Path(ctx.configs_dir), task=task)
    merged = dict(presets["presets"][preset_name])
    for key in (
        "num_inference_steps",
        "guidance_scale",
        "guidance_scale_2",
        "height",
        "width",
        "num_frames",
        "boundary_ratio",
        "fps",
    ):
        if key in params and params[key] is not None:
            merged[key] = params[key]
    merged["_preset_name"] = preset_name
    return merged


@register_node
class WanI2VSampler(Node):
    type_name = "WanI2VSampler"
    inputs = {
        "models": "WanModels",
        "image": "IMAGE",
        "prompt": "STRING",
        "negative_prompt": "STRING",
    }
    outputs = {"frames": "FRAMES", "meta": "DICT"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        params = _merge_preset(ctx, self.params, "i2v")
        seed = int(self.params.get("seed", 42))
        boundary = float(params.get("boundary_ratio", 0.9))
        ctx.report("Building I2V pipeline...", 0.2)
        pipe = build_i2v_pipeline(
            inputs["models"],
            boundary_ratio=boundary,
            dtype_name=ctx.dtype_name,
        )
        generator = torch.Generator(
            device="cuda" if torch.cuda.is_available() else "cpu"
        ).manual_seed(seed)

        ctx.report("Sampling I2V...", 0.35)
        result = pipe(
            image=inputs["image"],
            prompt=inputs["prompt"],
            negative_prompt=inputs.get("negative_prompt", ""),
            height=int(params["height"]),
            width=int(params["width"]),
            num_frames=int(params["num_frames"]),
            num_inference_steps=int(params["num_inference_steps"]),
            guidance_scale=float(params["guidance_scale"]),
            guidance_scale_2=float(params.get("guidance_scale_2", params["guidance_scale"])),
            generator=generator,
        )
        frames = result.frames[0]
        meta = {
            "task": "i2v",
            "seed": seed,
            "preset": params["_preset_name"],
            "height": int(params["height"]),
            "width": int(params["width"]),
            "fps": int(params.get("fps", 16)),
            "frames": len(frames),
        }
        return {"frames": frames, "meta": meta}


@register_node
class WanT2VSampler(Node):
    type_name = "WanT2VSampler"
    inputs = {
        "models": "WanModels",
        "prompt": "STRING",
        "negative_prompt": "STRING",
    }
    outputs = {"frames": "FRAMES", "meta": "DICT"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        params = _merge_preset(ctx, self.params, "t2v")
        seed = int(self.params.get("seed", 42))
        boundary = float(params.get("boundary_ratio", 0.875))
        ctx.report("Building T2V pipeline...", 0.2)
        pipe = build_t2v_pipeline(
            inputs["models"],
            boundary_ratio=boundary,
            dtype_name=ctx.dtype_name,
        )
        generator = torch.Generator(
            device="cuda" if torch.cuda.is_available() else "cpu"
        ).manual_seed(seed)

        ctx.report("Sampling T2V...", 0.35)
        result = pipe(
            prompt=inputs["prompt"],
            negative_prompt=inputs.get("negative_prompt", ""),
            height=int(params["height"]),
            width=int(params["width"]),
            num_frames=int(params["num_frames"]),
            num_inference_steps=int(params["num_inference_steps"]),
            guidance_scale=float(params["guidance_scale"]),
            guidance_scale_2=float(params.get("guidance_scale_2", params["guidance_scale"])),
            generator=generator,
        )
        frames = result.frames[0]
        meta = {
            "task": "t2v",
            "seed": seed,
            "preset": params["_preset_name"],
            "height": int(params["height"]),
            "width": int(params["width"]),
            "fps": int(params.get("fps", 16)),
            "frames": len(frames),
        }
        return {"frames": frames, "meta": meta}


@register_node
class SaveVideo(Node):
    type_name = "SaveVideo"
    inputs = {"frames": "FRAMES", "meta": "DICT"}
    outputs = {"path": "STRING"}

    def execute(self, ctx: NodeContext, inputs: dict[str, Any]) -> dict[str, Any]:
        meta = inputs.get("meta") or {}
        filename = self.params.get("filename") or f"workflow_{meta.get('task', 'gen')}_{meta.get('seed', 0)}.mp4"
        output_path = Path(ctx.outputs_dir) / filename
        ctx.report("Exporting video...", 0.9)
        export_video(inputs["frames"], output_path, fps=int(meta.get("fps", 16)))
        return {"path": str(output_path)}
