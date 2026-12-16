"""Load the paper's SAM2 checkpoint locally for both mask workflows."""
from configs import paths

DEFAULT_MODEL = "facebook/sam2-hiera-large"


def load_predictor(device, model=DEFAULT_MODEL):
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if model != DEFAULT_MODEL:
        return SAM2ImagePredictor.from_pretrained(model, device=device)
    if not paths.SAM2.is_file():
        if paths.BUNDLED:
            raise FileNotFoundError(f"Missing bundled SAM2 checkpoint: {paths.SAM2}")
        return SAM2ImagePredictor.from_pretrained(model, device=device)

    from sam2.build_sam import build_sam2

    # The original SAM2 Hiera Large checkpoint requires the 2.0 configuration.
    network = build_sam2("configs/sam2/sam2_hiera_l.yaml", str(paths.SAM2), device=device)
    return SAM2ImagePredictor(network)
