# Video Maker

本地 Wan2.2 **图生视频 (I2V)** 与 **文生视频 (T2V)**：PyTorch + GGUF 双专家，节点工作流，ModelScope 国内源。

## 快速开始

```bash
make setup
make download-models ARGS='--task all --dry-run'
make download-models ARGS='--task all'          # 或 --task i2v / --task t2v
make dev
```

- 后端：`http://127.0.0.1:8000`
- 前端：`http://127.0.0.1:5173`

## CLI

```bash
# 文生视频
make t2v ARGS='--prompt "海边冲浪的白猫，电影感推镜"'

# 图生视频
make i2v ARGS='--image /path/to.jpg --prompt "缓慢推镜，自然运动"'

.venv/bin/video-maker status
```

## 模型目录

下载后大致结构：

```
models/
  i2v/   # HighNoise/LowNoise GGUF + VAE/UMT5/CLIP + pipeline
  t2v/   # HighNoise/LowNoise GGUF + VAE/UMT5 + pipeline
```

I2V `boundary_ratio=0.9`，T2V `boundary_ratio=0.875`。

## 说明

- `make setup` / `make dev` **不会**下载模型
- 缺权重时 API/CLI 会提示 `make download-models`
- 需要 CUDA 与足够显存；建议先用 `draft` + `Q4_K_M`
