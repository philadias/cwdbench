# Annotate a new site with a detector, SAM2 and LabelMe

Run these commands from the folder containing `bench.py`. Keep new data under `work/` so that the published benchmark stays unchanged. Use a separate folder for each site and each model run.

**The workflow** starts with RGB tiles. A trained detector proposes oriented boxes. SAM2 uses each box to generate one or more mask polygons. You can correct the boxes before running SAM2. Open the combined labels in LabelMe and use a canopy height model (CHM) overlay to review them. Both models use RGB pixels. CHM is an optional visual aid for the reviewer.

## 1. Prepare the images

**If you have PNG tiles**, place them in `work/new_site/rgb/images/`. No JSON files are required. Skip the tiling command. The paper used 1024 × 1024 tiles.

**If you have a mosaic**, install the [packages for image tiling and overlays](../environments/README.md#mask2former). Start with a north-up, georeferenced, 8-bit RGB or RGBA GeoTIFF. This command creates PNGs in `work/new_site/rgb/images/` and records their geographic bounds in `work/new_site/rgb/tiles_index.csv`.

```bash
python3 -B bench.py tile-mosaic \
  --src work/new_site/ortho.tif --out work/new_site/rgb \
  --prefix new_site --tile 1024 --overlap 0
```

**Optional CHM overlay.** If you already have aligned color PNGs, put them in `work/new_site/chm/`. Each overlay must have the same filename, pixel dimensions and geographic footprint as the corresponding RGB tile. Otherwise use the [tiling and overlay packages](../environments/README.md#mask2former), the tile index and a georeferenced raster of height above ground in metres.

```bash
python3 -B bench.py chm-overlays \
  --tiles work/new_site/rgb/images \
  --index work/new_site/rgb/tiles_index.csv \
  --chm-raster work/new_site/height.tif --out work/new_site/chm
```

The generator accepts the tiler's filenames directly. No renaming or benchmark flight ID is needed. It also accepts the older `__y…_x…` crop suffixes. Check that the sampled count matches the expected coverage and that `no-index` is zero. Grey areas have no height data. The default color range is 0–0.8 m. Use `--max-h` to change it. Inspect alignment before labeling. For a second height source, repeat the command with its own raster and output folder.

## 2. Predict boxes and generate masks

For automatic labeling, install [YOLO](../environments/README.md#yolo) for boxes and [SAM2](../environments/README.md#sam2) for masks. Place these two files from the [weights collection](../README.md#model-weights) in the paths shown.

- `assets/weights/detection/yolo11n/seed_0/best.pt`
- [SAM2 Hiera Large](https://huggingface.co/facebook/sam2-hiera-large/blob/main/sam2_hiera_large.pt) at `assets/weights/pretrained/sam2/sam2_hiera_large.pt`

Choose **one** of the following approaches. Use a fresh output directory to avoid overwriting reviewed labels.

### Run both models together

```bash
python3 -B bench.py prelabel \
  --tiles-dir work/new_site/rgb/images --out work/new_site/labels \
  --model yolo11n --seed 0 --conf 0.25
```

The detector runs first. SAM2 then rotates each box prompt to align with the log and selects a mask using the paper's logness score. The command creates two folders.

| Output | What to use it for |
|---|---|
| `work/new_site/labels/boxes/` | Detector proposals with confidence scores, plus relative links to the RGB images |
| `work/new_site/labels/review/` | Independent RGB copies and matching LabelMe JSON files containing both boxes and masks. Open this folder for final review. |

The detector reads the PNGs only. Existing JSON files in the source folder remain unchanged. A tile with no detections still gets an empty JSON so you can add missed logs.

For a small test, add `--limit 2 --device cpu` and use `--out work/new_site/trial`. SAM2 can be slow on CPU. The default device is automatic. The other seven [detector keys](commands.md#train) use CUDA and their respective environments. They default to `epoch_72.pth` for the selected seed. Pass `--checkpoint` for a different trusted checkpoint compatible with the chosen model. Run each model in its own output folder. The 0.25 confidence is a starting point for annotation. Check its suitability on a small sample from each new site.

### Correct boxes before running SAM2

Use this route when false positives or missed logs are common. Run the detector only, then open `boxes/` using the [desktop setup](#3-review-the-annotations-in-labelme) below. Omit `--chm-dir` if you have no overlays.

```bash
python3 -B bench.py prelabel --boxes-only \
  --tiles-dir work/new_site/rgb/images --out work/new_site/labels

python3 -B bench.py labelme \
  --tiles-dir work/new_site/labels/boxes --chm-dir work/new_site/chm
```

Delete false detections, adjust the boxes, add missed logs as `obb_ref` oriented rectangles, save your edits and close LabelMe. Leave the polygon step to SAM2. If you move the intermediate folder to another computer, copy the linked PNG contents along with the JSON and bring the reviewed JSON back to the run directory.

```bash
python3 -B bench.py sam-annotations --include-boxes \
  --tiles-dir work/new_site/labels/boxes --out work/new_site/labels/review
```

You can also use this command directly on existing pairs of PNGs and reviewed box JSONs. Each PNG needs a matching JSON, including tiles with no boxes. It accepts `obb_ref` and legacy `cwd` oriented rectangles and skips SAM prompts on `bad_image` tiles. It refuses inputs that already contain `cwd` polygons. To repeat segmentation after a correction, use the corrected `boxes/` folder and choose a fresh output such as `review_v2/`.

## 3. Review the annotations in LabelMe

Use a computer with a graphical desktop. The model inference environments are unnecessary for desktop review. If you ran inference on a server, copy `labels/review/` and the optional CHM directories to the desktop alongside the CWDBench source tree, keeping the same paths below `work/new_site/`.

Follow the [LabelMe setup](../environments/README.md#labelme) once on the desktop. The launcher finds LabelMe 6.3.1 automatically in `work/labelme-env/`.

Open the RGB images and combined labels with the optional CHM layer.

```bash
python3 -B bench.py labelme \
  --tiles-dir work/new_site/labels/review --chm-dir work/new_site/chm
```

Omit `--chm-dir` for RGB alone. Add `--chm-dir2 work/new_site/chm_second` to compare two sources. On Windows, use `py -3.12` in place of `python3` and `work\labelme-env\Scripts\python.exe` for the environment's Python. You can also set `CWD_PY_LABELME` to a desktop Python interpreter with those dependencies.

| Key | Action |
|---|---|
| `C` | Cycle through RGB, blended RGB and CHM, then CHM alone |
| `[` and `]` | Decrease or increase overlay opacity |
| `X` | Switch height sources when both were supplied |
| `V` | Cycle through all shapes, masks alone and boxes alone |

Save the verified JSON alongside each RGB image. Keep `obb_ref` for oriented rectangles and `cwd` for polygon masks. A box and all of its mask fragments share one `group_id`. Check polygons marked `low_quality` and boxes marked `no_mask`. Correct missing and extra instances even on unflagged tiles. If a box is deleted during final review, delete its mask fragments too.

The resulting labels are proposals until a person verifies them. Keep the reviewed set separate from the [published benchmark](datasets.md) and back it up before clearing `work/`. The annotation commands never update the 714-tile index or the paper metrics.
