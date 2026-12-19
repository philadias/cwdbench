<h1 align="center">🌲 CWDBench</h1>

<p align="center">
  <strong>A Benchmark for Instance-Level Characterization of Coarse Woody Debris in Aerial Imagery</strong>
</p>

<p align="center">
  Oishee Bintey Hoque<sup>1</sup> &nbsp;·&nbsp;
  Theresa Chen<sup>2</sup> &nbsp;·&nbsp;
  K. C. Cushman<sup>3</sup> &nbsp;·&nbsp;
  Philipe Ambrozio Dias<sup>3</sup>
</p>

<p align="center">
  <sup>1</sup> University of Virginia &nbsp;·&nbsp;
  <sup>2</sup> University of Minnesota &nbsp;·&nbsp;
  <sup>3</sup> Oak Ridge National Laboratory
</p>

<p align="center">
  📄 <strong>WACV paper</strong> (link forthcoming) &nbsp;·&nbsp;
  <a href="https://doi.org/10.13139/ORNLNCCS/17259197">🗂️ <strong>Dataset</strong></a> &nbsp;·&nbsp;
  <a href="#model-weights">📦 <strong>Model weights</strong></a>
</p>

<p align="center">
  <a href="#benchmark-results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="environments/README.md">Installation</a> &nbsp;·&nbsp;
  <a href="examples/README.md">Examples</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="#contact">Contact</a>
</p>

---

<p align="center">
  <a href="docs/overview.png">
    <img src="docs/overview.png" width="100%" alt="CWDBench survey areas and dataset composition, with one aerial tile shown as oriented boxes, instance masks, and canopy height models from LiDAR and photogrammetry.">
  </a>
</p>

CWDBench evaluates how well computer vision models detect and segment individual fallen logs in high-resolution aerial imagery. It pairs RGB imagery with canopy height models (CHMs) derived from LiDAR and photogrammetry to study when height information improves detection.

**714 indexed tiles** &nbsp;·&nbsp; **10,399 oriented bounding boxes** &nbsp;·&nbsp; **9,912 instance masks** &nbsp;·&nbsp; **5 evaluation areas**

<a name="benchmark-results"></a>

## 📊 Benchmark results

A small offset can sharply reduce the overlap between two long, narrow boxes. CWDBench complements intersection over union (IoU) with centerline metrics that measure whether a detector found the right log and how much of its length it recovered.

| Experiment | What the benchmark measures | Results |
|---|---|---|
| Oriented object detection | Eight detectors evaluated across four test settings and five random seeds | [Table 1](results/tables/table1.md) |
| Canopy height fusion | Early fusion and gated cross-attention with two height sources, evaluated with and without height input | [Table 2](results/tables/table2.md) |
| Instance segmentation | Mask accuracy across three sites, including SAM2 prompted with ground-truth boxes | [Table 3](results/tables/table3.md) |

<a name="quick-start"></a>

## 🚀 Quick start

**New to CWDBench?** Try the [two-tile example](examples/README.md#try-the-scorers) on a CPU. It runs both scorers without downloading the dataset or model weights.

The [installation guide](environments/README.md) lists the packages needed for each task in the paper.

- **Object detection** — Follow the [YOLO setup instructions](environments/README.md#yolo) or the [setup guide for the other seven detectors](environments/detectors.md).
- **Instance segmentation** — Follow the instructions for [YOLO](environments/README.md#yolo), [Mask2Former](environments/README.md#mask2former), or [SAM2](environments/README.md#sam2).

| I want to… | Start here |
|---|---|
| Train a paper baseline | [Browse all baseline models and training commands](docs/baselines.md) |
| Detect logs in new images or run a trained model | [Run predictions](docs/inference.md) |
| Compare my own detector or instance segmentation model | [Export custom predictions](docs/custom_models.md) |
| Score prediction files and interpret the results | [Evaluation guide](docs/evaluation.md) |
| Label images with SAM2 and canopy height overlays | [Annotation guide](docs/annotation.md) |

**Just checking the paper tables?** Use Python 3.10 or newer. From the directory containing `bench.py`, run the commands below. They use saved measurements and require no extra packages, GPU, dataset or model weights.

```bash
python3 -B bench.py verify
python3 -B bench.py tables --check
python3 -B -m unittest discover -s tests
```

The checks validate the source, model templates, split index, manifests and 281 saved observations. To write the tables to `results/tables/`, run `python3 -B bench.py tables`.

<a name="dataset"></a>

## 🗂️ Dataset

Download the benchmark from **[Oak Ridge National Laboratory · DOI 10.13139/ORNLNCCS/17259197](https://doi.org/10.13139/ORNLNCCS/17259197)**.

The repository includes the [split index](assets/inputs/tiles/main_dataset.csv) and [file manifests](assets/manifests/). The index records each usable image and annotation, split assignment, label counts and checksums. Follow the [dataset guide](docs/datasets.md) to arrange the downloaded tiles and height overlays.

| Area | Directory under `assets/inputs/tiles/` | Tiles | Split |
|---|---|---:|---|
| Woodfin A | `A/tiles/` | 278 | 238 training, 40 validation |
| Woodfin B | `B/tiles/` | 259 | Test |
| ACC | `ACC/tiles/` | 97 | Test |
| DeadTrees | `deadtree_all/tiles/` | 75 | Test |
| NC | `NC/tiles/` | 5 | Test, boxes only |

**Train and validate on Woodfin A. Use Woodfin B only for testing.** Keep the folder names from the data release. Once the tiles are in place, check all image–annotation pairs and build the oriented bounding box training set under `work/datasets/`.

```bash
python3 -B bench.py audit-data
python3 -B bench.py prepare obb
```

<a name="model-weights"></a>

## 📦 Model weights

**Training a baseline?** The [baseline guide](docs/baselines.md) links to the public YOLO starting weights and lists the files required for the other models.

**Looking for models already trained on CWDBench?** Public download links for the research checkpoints are pending. Model files stay outside Git.

The [checkpoint guide](docs/checkpoints.md) recommends seven models for common tasks. The [full inventory](assets/manifests/weights.json) lists all 116 original files. Verify exported weights using the checksums supplied with each download.

<details>
<summary>Full research archive · 100 trained checkpoints and 16 pretrained models (31.38 GiB)</summary>

| Directory | Files | Example path within the directory |
|---|---:|---|
| `detection/` | 70 | `oriented_rcnn/seed_0/epoch_72.pth` |
| `segmentation/` | 9 | `yolo11n_seg/seed_1/best.pt` |
| `chm_fusion/` | 21 | `xattn_kc/seed_0/best.pt` |
| `pretrained/` | 16 | `yolo/yolo11n-obb.pt` |

Detector and fusion runs use the [model keys](docs/baselines.md) and `seed_0` through `seed_4`. Six detectors have both final and best-validation checkpoints. The original Figure 8 model is `chm_fusion/figure_8/seed_0/best.pt`. Single-run Mask2Former and YOLOv8 checkpoints sit directly under their model directories.

To verify the complete original archive, place its files under `assets/weights/` using the manifest paths and run `python3 -B bench.py bundle check weights --local`. Inference exports have their own checksums.

</details>

<a name="annotate-new-imagery"></a>

## 🏷️ Annotate new imagery

The [annotation guide](docs/annotation.md) covers GeoTIFF tiling, CHM overlays, detector predictions, SAM2 mask generation and manual review in the modified LabelMe interface.

With PNG tiles in `work/new_site/rgb/images/`, the [model environments](environments/README.md) configured and YOLO11n and SAM2 weights installed, run the following command.

```bash
python3 -B bench.py prelabel --tiles-dir work/new_site/rgb/images --out work/new_site/labels
```

Review the boxes and masks in `work/new_site/labels/review/`. Add `--boxes-only` to correct the boxes before generating masks. The [LabelMe guide](docs/annotation.md#3-review-the-annotations-in-labelme) explains how to switch between RGB and CHM views while editing.

<a name="reproduce-the-experiments"></a>

## 🔬 Reproduce the experiments

| Task | Starting point |
|---|---|
| Inspect the input inventory | `python3 -B bench.py bundle list` |
| Install and check a model | [Step-by-step installation](environments/README.md) · [Other detectors](environments/detectors.md) |
| Preview a training run | `python3 -B bench.py --dry-run train yolo11n --seed 0` |
| Train, evaluate or run inference | [Model commands](docs/commands.md) |
| Check observations against the original logs | `python3 -B bench.py --bundled tables --live --check` with the [evidence files](docs/transfer.md#moving-the-data) installed |
| Regenerate paper figures | [Figure inventory and reproduction notes](results/figures/README.md) |
| Transfer data to another machine | [Source and data transfer guide](docs/transfer.md) |

Use `python3 -B bench.py --help` for all commands. Keep the same input mode for preparation and training. The `--bundled` option reads the local input snapshot and writes prepared data to `work/bundled_datasets/`. Keep new outputs in `work/` and treat `assets/inputs/` and `assets/weights/` as read-only.

<details>
<summary>Repository structure</summary>

| Directory | Purpose |
|---|---|
| [configs](configs/paths.py) and [environments](environments/) | Input paths, model templates, interpreters and framework revisions |
| [data_preparation](data_preparation/) | LabelMe annotations, split checks, label conversion and imagery preparation |
| [training](training/) and [models](models/) | Detection, segmentation and height fusion |
| [evaluation](evaluation/) and [inference](inference/) | Scoring, prediction, NC merging and geospatial inference |
| [scripts](scripts/), [visualization](visualization/) and [results](results/) | Input checks, paper evidence, tables and figures |
| [tests](tests/) | Offline tests and checks that use installed models |

</details>

<a name="citation"></a>

## 📚 Citation

If you use the dataset, please cite the [ORNL dataset record](https://impact.ornl.gov/en/datasets/cwdbench-a-benchmark-for-instance-level-characterization-of-coars/).

<details>
<summary>Dataset citation in BibTeX</summary>

```bibtex
@misc{binteyhoque2026cwdbench,
  title     = {{CWDBench}: A Benchmark for Instance-Level Characterization of Coarse Woody Debris in Aerial Imagery},
  author    = {Bintey Hoque, Oishee and Cushman, KC and Pyle, Joe and
               Krassovski, Misha and Chen, Theresa and Ferrier, Maxwell and
               Kumar, Jitendra and Murphy, Bailey and Rathore, Saubhagya and
               Santos, Fernanda and Ambrozio Dias, Philipe},
  year      = {2026},
  publisher = {Oak Ridge National Laboratory},
  doi       = {10.13139/ORNLNCCS/17259197},
  url       = {https://doi.org/10.13139/ORNLNCCS/17259197}
}
```

</details>

<a name="contact"></a>

## ✉️ Contact

For questions about the dataset, code or experiments, contact either author below.

- **Oishee Bintey Hoque** · University of Virginia · [oishee@virginia.edu](mailto:oishee@virginia.edu)
- **Philipe Ambrozio Dias** · Oak Ridge National Laboratory · [ambroziodiap@ornl.gov](mailto:ambroziodiap@ornl.gov)
