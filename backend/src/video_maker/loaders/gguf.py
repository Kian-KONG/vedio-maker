from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from video_maker.dtype_utils import resolve_dtype
from video_maker.paths import ModelPaths, missing_models_message, resolve_model_paths


@dataclass
class LoadedWanModels:
    task: str
    transformer: Any
    transformer_2: Any
    vae: Any
    text_encoder: Any
    tokenizer: Any
    image_encoder: Any | None
    image_processor: Any | None
    pipeline_root: Path
    paths: ModelPaths


def load_gguf_transformers(
    paths: ModelPaths,
    *,
    dtype_name: str = "bfloat16",
):
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel

    missing = paths.missing(require_image_encoder=False)
    if "high_noise" in missing or "low_noise" in missing:
        raise FileNotFoundError(missing_models_message(missing, task=paths.task))

    dtype = resolve_dtype(dtype_name)
    qcfg = GGUFQuantizationConfig(compute_dtype=dtype)
    config_source: str | Path = paths.pipeline_config or paths.config_id

    transformer = WanTransformer3DModel.from_single_file(
        str(paths.high_noise),
        quantization_config=qcfg,
        config=str(config_source),
        subfolder="transformer",
        torch_dtype=dtype,
    )
    transformer_2 = WanTransformer3DModel.from_single_file(
        str(paths.low_noise),
        quantization_config=qcfg,
        config=str(config_source),
        subfolder="transformer_2",
        torch_dtype=dtype,
    )
    return transformer, transformer_2, dtype


def load_auxiliary_components(paths: ModelPaths, dtype, *, need_image_encoder: bool):
    from diffusers import AutoencoderKLWan
    from transformers import (
        CLIPImageProcessor,
        CLIPVisionModel,
        T5EncoderModel,
        T5Tokenizer,
    )

    missing = paths.missing(require_image_encoder=need_image_encoder)
    critical = [
        m
        for m in missing
        if m in {"vae", "text_encoder", "tokenizer", "image_encoder", "pipeline_config"}
    ]
    if critical:
        raise FileNotFoundError(missing_models_message(critical, task=paths.task))

    vae = AutoencoderKLWan.from_pretrained(str(paths.vae), torch_dtype=dtype)
    text_encoder = T5EncoderModel.from_pretrained(str(paths.text_encoder), torch_dtype=dtype)
    tokenizer = T5Tokenizer.from_pretrained(str(paths.tokenizer))

    image_encoder = None
    image_processor = None
    if need_image_encoder:
        image_encoder = CLIPVisionModel.from_pretrained(
            str(paths.image_encoder), torch_dtype=dtype
        )
        processor_path = paths.image_processor or paths.image_encoder
        image_processor = CLIPImageProcessor.from_pretrained(str(processor_path))

    return vae, text_encoder, tokenizer, image_encoder, image_processor


def load_wan_models(
    models_dir: Path,
    *,
    task: str = "i2v",
    quant: str = "Q4_K_M",
    dtype_name: str = "bfloat16",
    configs_dir: Path | None = None,
) -> LoadedWanModels:
    paths = resolve_model_paths(
        models_dir, task=task, quant=quant, configs_dir=configs_dir
    )
    need_image = task == "i2v"
    missing = paths.missing(require_image_encoder=need_image)
    if missing:
        raise FileNotFoundError(missing_models_message(missing, task=task))

    transformer, transformer_2, dtype = load_gguf_transformers(paths, dtype_name=dtype_name)
    vae, text_encoder, tokenizer, image_encoder, image_processor = load_auxiliary_components(
        paths, dtype, need_image_encoder=need_image
    )
    return LoadedWanModels(
        task=task,
        transformer=transformer,
        transformer_2=transformer_2,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        image_encoder=image_encoder,
        image_processor=image_processor,
        pipeline_root=paths.pipeline_config or paths.task_root / "diffusers_base",
        paths=paths,
    )
