"""Parse materialized configs with the same libraries that training uses."""
import hashlib
import json
import sys
from configs import paths
from configs.models import DETECTORS
from training.recipes import config, M2F


def main(runtime):
    if runtime == "tcd_env":
        import yaml
        from models.segmentation import mask2former
        for model in M2F:
            cfg = yaml.safe_load(config(model, 0).read_text())
            assert cfg["model"]["backbone_type"] in {"dinov3", "efficientnet"}
            print(model, cfg["data"]["val_img_dir"])
        return
    import mmrotate
    checkout = "mmrotate1x" if runtime == "mmyolo" else runtime
    metadata = json.loads((paths.ROOT / "environments/frameworks.json").read_text())
    for relative, expected in metadata[checkout].get("patched_files", {}).items():
        path = paths.FRAMEWORKS / checkout / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or different framework file {path}. See environments/README.md")
    assert (paths.FRAMEWORKS / checkout / "mmrotate/__init__.py").samefile(mmrotate.__file__)
    if runtime == "striprcnn":
        from mmcv import Config
    else:
        from mmengine import Config
        if runtime == "mmyolo":
            import mmyolo
            from mmyolo.utils import register_all_modules
            assert (paths.FRAMEWORKS / "mmyolo/mmyolo/__init__.py").samefile(mmyolo.__file__)
            register_all_modules()
    for key, (_, prefix, env) in DETECTORS.items():
        if env == runtime:
            cfg = Config.fromfile(str(config(key, 2)))
            assert cfg.work_dir.endswith(f"{prefix}_s2")
            if runtime != "striprcnn":
                assert cfg.randomness.seed == 2
            print(key, cfg.model.type)


if __name__ == "__main__":
    main(sys.argv[1])
