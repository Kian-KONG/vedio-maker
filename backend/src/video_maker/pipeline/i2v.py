from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from video_maker.dtype_utils import resolve_dtype
from video_maker.loaders.gguf import LoadedWanModels, load_wan_models
from video_maker.paths import load_presets
from video_maker.pipeline.common import align_size, export_video


@dataclass
class I2VResult:
    output_path: Path
    frames: int
    height: int
    width: int
    seed: int
    preset: str


def build_i2v_pipeline(
    models: LoadedWanModels,
    *,
    boundary_ratio: float = 0.9,
    dtype_name: str = "bfloat16",
):
    import torch
    from diffusers import WanImageToVideoPipeline

    dtype = resolve_dtype(dtype_name)
    pipe = WanImageToVideoPipeline.from_pretrained(
        str(models.pipeline_root),
        transformer=models.transformer,
        transformer_2=models.transformer_2,
        vae=models.vae,
        text_encoder=models.text_encoder,
        tokenizer=models.tokenizer,
        image_encoder=models.image_encoder,
        image_processor=models.image_processor,
        torch_dtype=dtype,
        boundary_ratio=boundary_ratio,
    )
    if torch.cuda.is_available():
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cpu")
    return pipe


def run_i2v(
    *,
    image_path: Path,
    prompt: str,
    models_dir: Path,
    outputs_dir: Path,
    configs_dir: Path,
    preset: str = "draft",
    quant: str = "Q4_K_M",
    dtype_name: str = "bfloat16",
    negative_prompt: str | None = None,
    seed: int = 42,
    output_name: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> I2VResult:
    import torch

    preset_data = load_presets(configs_dir, task="i2v")
    if preset not in preset_data["presets"]:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(preset_data['presets'])}")

    params = dict(preset_data["presets"][preset])
    if overrides:
        params.update({k: v for k, v in overrides.items() if v is not None})

    neg = negative_prompt or preset_data.get("negative_prompt_default", "")
    height = align_size(int(params["height"]))
    width = align_size(int(params["width"]))
    boundary_ratio = float(params.get("boundary_ratio", 0.9))

    models = load_wan_models(
        models_dir,
        task="i2v",
        quant=quant,
        dtype_name=dtype_name,
        configs_dir=configs_dir,
    )
    pipe = build_i2v_pipeline(models, boundary_ratio=boundary_ratio, dtype_name=dtype_name)

    image = Image.open(image_path).convert("RGB")
    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(
        seed
    )

    result = pipe(
        image=image,
        prompt=prompt,
        negative_prompt=neg,
        height=height,
        width=width,
        num_frames=int(params["num_frames"]),
        num_inference_steps=int(params["num_inference_steps"]),
        guidance_scale=float(params["guidance_scale"]),
        guidance_scale_2=float(params.get("guidance_scale_2", params["guidance_scale"])),
        generator=generator,
    )

    frames = result.frames[0]
    out_name = output_name or f"i2v_{preset}_{seed}.mp4"
    output_path = outputs_dir / out_name
    export_video(frames, output_path, fps=int(params.get("fps", 16)))

    return I2VResult(
        output_path=output_path,
        frames=len(frames),
        height=height,
        width=width,
        seed=seed,
        preset=preset,
    )
