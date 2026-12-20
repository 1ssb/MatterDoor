"""Release adapter: require an already acquired DepthPro checkpoint; never download."""
from pathlib import Path

def check_for_model() -> Path:
    model_file = Path(__file__).resolve().parent.parent / "checkpoints" / "depth_pro.pt"
    if not model_file.is_file():
        raise FileNotFoundError(
            "DepthPro checkpoint missing. Acquire it from the official Apple project under its "
            "terms and place it at pipeline/src/depth_pro/checkpoints/depth_pro.pt. "
            "This release does not download weights automatically."
        )
    return model_file
