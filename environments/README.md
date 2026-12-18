# Install CWDBench

**Choose the task you want to run.** If you only want to check the paper tables, you can stop after the first step. Each model has its own set of Python packages. Install only the ones you need.

| I want to… | Start here |
|---|---|
| Check saved results or prepare labels | [First step](#first-step) |
| Score box or mask predictions saved by any model | [CPU scoring](#score-saved-predictions) |
| Detect logs, train YOLO or use height data | [YOLO](#yolo) |
| Train Mask2Former, split a GeoTIFF into tiles or make height overlays | [Mask2Former](#mask2former) |
| Generate masks from existing boxes | [SAM2](#sam2) |
| Review or edit labels with optional canopy height overlays | [LabelMe](#labelme) |
| Label new images from scratch | [YOLO](#yolo) → [SAM2](#sam2) → [LabelMe](#labelme), then [follow the example](../docs/annotation.md) |
| Measure mask centerlines or run YOLO on a map | [Geometry](#geometry) |
| Run Oriented R-CNN, ReDet, Strip R-CNN, LSKNet-S, O²-RT-DETR, OrientedFormer or RTMDet-R | [Other detectors](detectors.md) |

## First step

Open a terminal. If you already have the code, go to the folder containing `bench.py`. Otherwise, download the code using Git.

```bash
git clone https://github.com/philadias/cwdbench.git
cd cwdbench
```

Run these commands with **Python 3.10 or newer**. They use results saved in the repository. You can run them without a GPU, data or weights.

```bash
python3 --version
python3 -B bench.py verify
python3 -B bench.py tables --check
```

Look for `Checks passed`. The table check reports how many values match the paper. To prepare labels, follow the [dataset guide](../docs/datasets.md). With the data in place, `audit-data` and `prepare obb seg dota coco` also need only Python.

## Before installing a model

- The examples use **Linux, Bash and a 64-bit Intel or AMD processor**. Use Python 3.12 for scoring, YOLO, Mask2Former, SAM2 and LabelMe. Geometry and the other detectors use Python 3.10. You only need the version for your task.
- Stay in the folder containing `bench.py`. Copy the whole block for your task into the terminal. It installs packages under `work/`. CWDBench finds them automatically, even after you close the terminal.
- **NVIDIA GPU** — Run `nvidia-smi` to check that your GPU is visible. The commands below install PyTorch with CUDA support. The numbers in the download addresses identify the CUDA version, such as `cu121` for 12.1.
- **CPU only** — Replace the last part of the PyTorch address, such as `/cu121` or `/cu126`, with `/cpu`. You can check the packages and try small examples with `--device cpu` where supported. Use a GPU for the paper training runs. Scoring saved files needs only three CPU packages. LabelMe needs a desktop. Both skip PyTorch.

Each setup includes `check-env`. Look for **Package check passed** and, for a model, your GPU name or `CPU only`. The check imports the packages. For models, it also runs a small calculation. It uses no data or weights. Download the [dataset](../README.md#dataset) and [model files](../README.md#model-weights) separately when your task needs them.

We tested the GPU commands on a Tesla V100. For Mask2Former and SAM2, use the CUDA 12.6 commands below on this card. The CUDA 13 packages recorded in the original [version list](versions.json) can detect a V100 but fail when they try to use it.

## Score saved predictions

Use this setup to [evaluate boxes or instance masks](../docs/evaluation.md) from any model. It needs Python 3.12, NumPy, SciPy and OpenCV. You can skip this installation if you already installed the YOLO environment below.

```bash
python3.12 -m venv work/envs/scoring
work/envs/scoring/bin/python -m pip install -r environments/scoring.txt
python3 -B bench.py check-env scoring
python3 -B examples/quickstart.py
```

Look for `Example passed`. The [example](../examples/README.md) uses synthetic inputs and needs no dataset, weights or GPU. To run a detector on images, install its model environment too.

## YOLO

Use this for YOLO detection, segmentation, height fusion and most scoring commands.

```bash
python3.12 -m venv work/envs/yolo
py=work/envs/yolo/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$py" -m pip install -r environments/yolo.txt
python3 -B bench.py check-env yolo
```

Preview a training command with `python3 -B bench.py --dry-run train yolo11n --seed 0`. This prints the command without starting a job. The [YOLO11n walkthrough](../docs/baselines.md#yolo11n) links to the starting weights and covers training. To [run predictions](../docs/inference.md), use a trained checkpoint.

## Mask2Former

```bash
python3.12 -m venv work/envs/mask2former
py=work/envs/mask2former/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
"$py" -m pip install -r environments/mask2former.txt
python3 -B bench.py check-env mask2former
```

For training, run `python3 -B bench.py prepare coco` after installing the data. The first EfficientNet run may download its starting weights. See the [training commands](../docs/commands.md#train).

<details>
<summary>Extra step for DINOv3 only</summary>

Download the ViT-B/16 weights from [DINOv3](https://github.com/facebookresearch/dinov3) and use the following source version.

```bash
git clone https://github.com/facebookresearch/dinov3.git work/dinov3
git -C work/dinov3 checkout --detach ffb4bb89c6558ca3244655c25a3955d01788b732
export CWD_DINO="$PWD/work/dinov3"
```

Place `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` in that directory. Repeat the `export` command each time you start a new terminal.

</details>

## SAM2

Use this for turning boxes into masks. The last install command reuses PyTorch and skips [SAM2’s optional CUDA extension](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md). The model can still use your GPU.

```bash
python3.12 -m venv work/envs/sam2
py=work/envs/sam2/bin/python
"$py" -m pip install --upgrade pip "setuptools<82" wheel
"$py" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
SAM2_BUILD_CUDA=0 "$py" -m pip install --no-build-isolation -r environments/sam2.txt
python3 -B bench.py check-env sam2
```

Download the [original SAM2 Hiera Large weights](https://huggingface.co/facebook/sam2-hiera-large/blob/main/sam2_hiera_large.pt) and save the file as `assets/weights/pretrained/sam2/sam2_hiera_large.pt`. Follow the [annotation steps](../docs/annotation.md#2-predict-boxes-and-generate-masks) for existing boxes or new predictions. The separate `sam-eval` command scores saved masks using the [YOLO packages](#yolo).

## LabelMe

For manual review, install these packages on the computer where you will view the images.

```bash
python3.12 -m venv work/labelme-env
py=work/labelme-env/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install -r environments/labelme.txt
python3 -B bench.py check-env labelme
```

The check loads the height overlay controls without opening a window. [Open the images in LabelMe](../docs/annotation.md#3-review-the-annotations-in-labelme) and press **C** to switch views when you have an overlay.

## Geometry

Use this for `selftest`, mask centerlines and YOLO predictions on georeferenced images.

```bash
python3.10 -m venv work/envs/geometry
py=work/envs/geometry/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$py" -m pip install -r environments/geometry.txt
python3 -B bench.py check-env geometry
python3 -B bench.py selftest
```

## If something goes wrong

| What you see | What to do |
|---|---|
| `python3.12: command not found` or `No module named venv` | Install the Python version for your task with its `venv` support. On Ubuntu with Python 3.12, the package is `python3.12-venv`. If `python3 --version` already shows 3.12, you can use `python3` in place of `python3.12`. |
| `No module named ...` | Check the Python path printed by `check-env`. Rerun the install block for that task, starting at the first failed command. |
| `CPU only` when you expected a GPU | Check `nvidia-smi` in the same terminal. Make sure you installed the GPU version of PyTorch. |
| `no kernel image is available` | Your PyTorch build may detect the GPU but lack support for it. Check the [PyTorch version list](https://pytorch.org/get-started/previous-versions/). On a Tesla V100, avoid CUDA 13 builds. |
| Missing image, model or `.pt` file | Check the [data layout](../docs/datasets.md) and [weight paths](../docs/checkpoints.md). Installing packages leaves these files separate. |

## Existing installations

<details>
<summary>Use Python packages you have already installed</summary>

[versions.json](versions.json) records the original research machines. Use the task instructions above to install packages. If you already have a working environment, you can point CWDBench to its Python program.

| Task | Optional setting |
|---|---|
| Saved box and mask predictions | `CWD_PY_SCORING` |
| YOLO | `CWD_PY_CU121` |
| Mask2Former | `CWD_PY_TCD_ENV` |
| SAM2 | `CWD_PY_SAMGEO_ENV` |
| LabelMe | `CWD_PY_LABELME` |
| Geometry | `CWD_PY_ALSERVER_YOLO` |
| Other detectors | `CWD_PY_AI4RS`, `CWD_PY_MMYOLO`, `CWD_PY_STRIPRCNN` |

For example, with your own YOLO environment active, run `export CWD_PY_CU121="$(command -v python)"`. This takes priority over the local installation. Run `unset CWD_PY_CU121` to use the default again.

If there is no override or local environment, the launcher looks in `CWD_WORKSPACE/envs/` for YOLO and the other detectors, and `CWD_SHARED/envs/` for the remaining models. LabelMe falls back to the Python running `bench.py`. The workspace defaults to the parent of the repository and the shared directory defaults to the parent of the workspace.

</details>

## Detector source paths

Follow the [other detector instructions](detectors.md) for source downloads, versions and the Strip R-CNN patch. Set `CWD_FRAMEWORKS` to the directory containing your checkouts if they are outside `CWD_WORKSPACE/frameworks/`.

## Input settings

<details>
<summary>Change where CWDBench looks for data, weights or saved results</summary>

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

The default SAM2 checkpoint is local. Some models and the coverage map can request downloads. For `verify --live`, install Poppler’s `pdftotext` on your PATH or in the shared `m2f` environment. The live check also expects the full evidence archive, research environments, DINOv3 source and weights. `CWD_DINO` defaults to `CWD_SHARED/codes/dinov3/`.

</details>
