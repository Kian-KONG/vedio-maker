from pathlib import Path


def export_video(frames, output_path: Path, fps: int = 16) -> Path:
    import imageio.v2 as imageio
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = []
    for frame in frames:
        if hasattr(frame, "convert"):
            arrays.append(np.asarray(frame.convert("RGB")))
        else:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = (arr.clip(0, 1) * 255).astype(np.uint8)
            arrays.append(arr)

    imageio.mimsave(str(output_path), arrays, fps=fps, codec="libx264", quality=8)
    return output_path


def align_size(value: int, multiple: int = 16) -> int:
    return max(multiple, (value // multiple) * multiple)
