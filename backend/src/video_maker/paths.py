from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


SUPPORTED_TASKS = ("i2v", "t2v")


@dataclass(frozen=True)
class ModelPaths:
    task: str
    models_dir: Path
    task_root: Path
    high_noise: Path | None
    low_noise: Path | None
    vae: Path | None
    text_encoder: Path | None
    tokenizer: Path | None
    image_encoder: Path | None
    image_processor: Path | None
    pipeline_config: Path | None
    config_id: str
    boundary_ratio: float

    def missing(self, *, require_image_encoder: bool | None = None) -> list[str]:
        need_image = (
            self.task == "i2v" if require_image_encoder is None else require_image_encoder
        )
        required = {
            "high_noise": self.high_noise,
            "low_noise": self.low_noise,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "pipeline_config": self.pipeline_config,
        }
        if need_image:
            required["image_encoder"] = self.image_encoder
        missing: list[str] = []
        for name, path in required.items():
            if path is None or not path.exists():
                missing.append(name)
        return missing


def _first_existing(candidates: list[Path], *, require_file: str | None = None) -> Path | None:
    for path in candidates:
        if not path.exists():
            continue
        if require_file is None:
            return path
        if (path / require_file).exists():
            return path
    return None


def _find_gguf(task_root: Path, role: str, quant: str, task: str) -> Path | None:
    diffusion = task_root / "diffusion_models"
    role_aliases = {
        "high_noise": ["HighNoise", "high_noise", "high-noise"],
        "low_noise": ["LowNoise", "low_noise", "low-noise"],
    }
    aliases = role_aliases.get(role, [role])
    task_token = task.upper()  # I2V / T2V

    def match(paths: list[Path]) -> Path | None:
        quant_hits = [
            p
            for p in paths
            if quant.lower() in p.name.lower()
            and task_token in p.name.upper()
            and any(a.lower() in p.name.lower() for a in aliases)
        ]
        if quant_hits:
            return quant_hits[0]
        role_hits = [
            p
            for p in paths
            if task_token in p.name.upper()
            and any(a.lower() in p.name.lower() for a in aliases)
        ]
        return role_hits[0] if role_hits else None

    if diffusion.exists():
        hit = match(sorted(diffusion.glob("*.gguf")))
        if hit:
            return hit

    return match(sorted(task_root.rglob("*.gguf")))


def load_model_catalog(configs_dir: Path) -> dict:
    path = configs_dir / "models.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_model_paths(
    models_dir: Path,
    *,
    task: str = "i2v",
    quant: str = "Q4_K_M",
    configs_dir: Path | None = None,
) -> ModelPaths:
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task '{task}'. Use one of: {SUPPORTED_TASKS}")

    models_dir = models_dir.resolve()
    config_id = (
        "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
        if task == "i2v"
        else "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    )
    boundary_ratio = 0.9 if task == "i2v" else 0.875
    local_root = task

    if configs_dir is not None:
        catalog = load_model_catalog(configs_dir)
        task_cfg = catalog["tasks"][task]
        local_root = task_cfg.get("local_root", task)
        config_id = task_cfg.get("config_id", config_id)
        boundary_ratio = float(task_cfg.get("boundary_ratio", boundary_ratio))

    task_root = models_dir / local_root
    # Backward-compatible fallback: flat models/ layout from early I2V-only scaffold.
    if not task_root.exists() and task == "i2v" and (models_dir / "diffusion_models").exists():
        task_root = models_dir

    base = task_root / "diffusers_base"
    pipeline = task_root / "pipeline"

    return ModelPaths(
        task=task,
        models_dir=models_dir,
        task_root=task_root,
        high_noise=_find_gguf(task_root, "high_noise", quant, task),
        low_noise=_find_gguf(task_root, "low_noise", quant, task),
        vae=_first_existing([base / "vae", task_root / "vae", pipeline / "vae"]),
        text_encoder=_first_existing(
            [base / "text_encoder", task_root / "text_encoders" / "text_encoder", pipeline / "text_encoder"]
        ),
        tokenizer=_first_existing(
            [
                base / "tokenizer",
                task_root / "text_encoders" / "tokenizer",
                pipeline / "tokenizer",
            ]
        ),
        image_encoder=_first_existing(
            [
                base / "image_encoder",
                task_root / "image_encoders" / "image_encoder",
                pipeline / "image_encoder",
            ]
        ),
        image_processor=_first_existing(
            [
                base / "image_processor",
                task_root / "image_encoders" / "image_processor",
                pipeline / "image_processor",
            ]
        ),
        pipeline_config=_first_existing(
            [pipeline, base],
            require_file="model_index.json",
        ),
        config_id=config_id,
        boundary_ratio=boundary_ratio,
    )


def load_presets(configs_dir: Path, task: str = "i2v") -> dict:
    generation = configs_dir / "presets" / "generation.yaml"
    legacy = configs_dir / "presets" / "i2v_quality.yaml"
    path = generation if generation.exists() else legacy
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if "presets" in data and task == "i2v":
        # Legacy format.
        return data

    if task not in data:
        raise KeyError(f"No presets for task '{task}' in {path}")

    return {
        "presets": data[task],
        "negative_prompt_default": data.get("negative_prompt_default", ""),
    }


def missing_models_message(missing: list[str], task: str = "i2v") -> str:
    return (
        f"Missing {task} model assets: "
        + ", ".join(missing)
        + f". Run `make download-models ARGS='--task {task}'` "
        "(or add `--dry-run` first)."
    )


def status_for_tasks(
    models_dir: Path,
    *,
    quant: str,
    configs_dir: Path | None = None,
) -> dict:
    result = {}
    for task in SUPPORTED_TASKS:
        paths = resolve_model_paths(
            models_dir, task=task, quant=quant, configs_dir=configs_dir
        )
        missing = paths.missing()
        result[task] = {
            "ready": len(missing) == 0,
            "missing": missing,
            "task_root": str(paths.task_root),
            "boundary_ratio": paths.boundary_ratio,
            "resolved": {
                "high_noise": str(paths.high_noise) if paths.high_noise else None,
                "low_noise": str(paths.low_noise) if paths.low_noise else None,
                "vae": str(paths.vae) if paths.vae else None,
                "text_encoder": str(paths.text_encoder) if paths.text_encoder else None,
                "image_encoder": str(paths.image_encoder) if paths.image_encoder else None,
                "pipeline_config": str(paths.pipeline_config) if paths.pipeline_config else None,
            },
        }
    return result
