# Environments and paths

Python 3.10 or newer is enough to run `verify`, `tables`, `bundle list` and the unit tests. With the data installed, `audit-data` and `prepare obb seg dota coco` also run on the standard library. The remaining commands use separate environments for incompatible model libraries.

## Annotating new images

The [annotation guide](../docs/annotation.md) uses `tcd_env` for tiling and optional CHM rendering, the selected detector environment for box prediction and `samgeo_env` for SAM2. For desktop review, install [LabelMe dependencies](labelme.txt) in a separate virtual environment. The `labelme` command uses the interpreter running `bench.py` or the executable specified by `CWD_PY_LABELME`.

## Select the interpreter for your task

Use [versions.json](versions.json) to match the recorded Python and package versions for each task. This inventory covers the main dependencies. GPU drivers, compiled extensions and transitive packages also need to be compatible. Training and most prediction commands expect CUDA.

| Environment | Tasks | Important dependencies |
|---|---|---|
| `cu121` | YOLO, fusion, NC crops, evaluation and figures | Ultralytics, PyTorch, OpenCV |
| `alserver_yolo` | Geometry self-tests, mask skeletons and geospatial YOLO | scikit-image, Rasterio, pyproj |
| `ai4rs` | O²-RT-DETR and OrientedFormer | `ai4rs` including both projects |
| `mmyolo` | RTMDet-R | `mmyolo` and `mmrotate1x` |
| `striprcnn` | ReDet, Oriented R-CNN, Strip R-CNN and LSKNet-S | Patched `striprcnn` and DOTA checkpoints |
| `tcd_env` | Mask2Former, raster overlays and map | DINOv3, timm, Transformers, Rasterio |
| `samgeo_env` | SAM2 mask generation | SAM2 Hiera Large configuration and checkpoint |

By default, the workspace is the parent of the CWDBench directory. `CWD_SHARED` defaults to the parent of the workspace. The launcher looks in `CWD_WORKSPACE/envs/` for `cu121` and the three detector environments. It looks in `CWD_SHARED/envs/` for the others. Set `CWD_PY_<NAME>` to the full path of a Python executable to override one environment. For example, if the correct YOLO environment is active, run the following from the repository root.

```bash
export CWD_PY_CU121="$(command -v python)"
python3 -B bench.py --dry-run train yolo11n --seed 0
```

`verify --live` uses Poppler's `pdftotext` from the shared `m2f` environment or the system PATH. It also checks the DINOv3 file `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` in `CWD_DINO`, which defaults to `CWD_SHARED/codes/dinov3/`. These files and the model environments must be installed separately.

## Detector source paths

[frameworks.json](frameworks.json) records the four source repositories, exact revisions and local file hashes. Place the four checkouts under `CWD_WORKSPACE/frameworks/` using the directory names in that file. Alternatively set `CWD_FRAMEWORKS` to their parent directory. Keep each version of MMRotate in its own environment. Update any editable installs when moving the checkouts.

The [Strip R-CNN patch](striprcnn-local.patch) supplies the DOTA imports, GPU indexing fix, LSKNet backbone and logging used by the detector configurations. Use it only on a **fresh checkout** of the recorded Strip R-CNN commit. The original research workspace already has these changes. From the CWDBench root, compare the patch SHA-256 with [frameworks.json](frameworks.json), then apply it once.

```bash
patch_file="$PWD/environments/striprcnn-local.patch"
sha256sum "$patch_file"
git -C ../frameworks/striprcnn apply --check "$patch_file"
git -C ../frameworks/striprcnn apply "$patch_file"
```

The patch preserves the original files' whitespace for checksum verification. Git may warn about trailing spaces. Keep the upstream notices and see [Strip R-CNN](https://github.com/HVision-NKU/Strip-R-CNN) and [LSKNet](https://github.com/zcablii/LSKNet) for the underlying implementations.

Run `python3 -B bench.py check-configs` to load the detector and Mask2Former configurations and check the five patched files. The 11 pretrained detector files belong under `assets/weights/pretrained/detectors/`.

## Input settings

[configs/paths.py](../configs/paths.py) defines the defaults. The launcher creates local caches and a temporary directory under `work/` for ML subprocesses. Keep the same mode throughout a run.

| Setting | Default or purpose |
|---|---|
| `CWD_TILES` | `assets/inputs/tiles/`, including site directories. The published split index stays in the repository. |
| `CWD_ARCHIVE` | `assets/inputs/final_codebase/` with run records, labels and predictions |
| `CWD_RUNS`, `CWD_ANALYSIS`, `CWD_PREDS`, `CWD_PROTOCOL`, `CWD_EXAMPLES` | Individual subdirectories of the run and analysis archive |
| `CWD_CHM`, `CWD_OVERLAY` | Fusion logs and training records under `assets/inputs/chm_fusion/` and its `runs/overlay/` folder |
| `CWD_VERIFIED_DATA` | `assets/inputs/dataset/all_verified_data/` |
| `CWD_WEIGHT_ROOT` | The entire [weight collection](../README.md#model-weights), defaulting to `assets/weights/` |
| `CWD_WEIGHTS`, `CWD_PRETRAINED` | Standard YOLO initialization files in `pretrained/yolo/` and rotated detector files in `pretrained/detectors/` |
| `CWD_DEADWOOD`, `CWD_SAM2` | Individual pretrained files for the deadwood and SAM2 models |
| `CWD_C2A`, `CWD_SAM` | Historical segmentation directory and its SAM prediction cache |

`--bundled` ignores these data overrides and uses `assets/inputs/` and `assets/weights/`. It still respects the interpreter, workspace, shared, DINOv3 and framework locations. In workspace mode the paper is read from `CWD_WORKSPACE/CWD_WACV27.pdf`. Some legacy source paths can be resolved through `research_archive/locations.csv` if present.

The default SAM2 checkpoint is local. Explicit alternate model IDs, some backbones and the coverage map can request downloads. The geospatial Oriented R-CNN workflow may require installing pyproj in its environment.
