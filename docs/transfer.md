# What goes into Git?

Use the directory containing `bench.py` as the root of the CWDBench repository. Keep the research workspace separate. The included [ignore rules](../.gitignore) allow only nine metadata files under `assets/`.

| Include | Purpose |
|---|---|
| `.gitignore`, `README.md`, `bench.py` | Repository rules, introduction and command line |
| `configs/`, `data_preparation/`, `models/`, `training/` | Configuration templates, spatial index, data preparation and training |
| `evaluation/`, `inference/`, `visualization/`, `scripts/` | Scoring, geospatial inference, plots and checks |
| `examples/`, `tests/`, `docs/`, `environments/` | Runnable examples, tests, instructions, package versions, framework revisions and the Strip R-CNN patch |
| `results/` | Small observation files, paper values, label comparison, tables and figure inventory |
| `assets/inputs/tiles/main_dataset.csv` | Published split, per-tile counts and hashes |
| `assets/manifests/*.json` | Eight lists of input paths, sizes and SHA-256 hashes |

Keep images, annotations, overlays, model files, prediction caches, the manuscript, generated files in `work/`, installed environments, framework checkouts and the research archive outside Git. See the [runtime setup](../environments/README.md#detector-source-paths) for the pinned framework versions and patch instructions.

Preview exactly what Git sees from the directory containing `bench.py`. The first command includes tracked and untracked files. The second shows only the asset metadata. Neither command stages files.

```bash
git ls-files --cached --others --exclude-standard -- .
git ls-files --cached --others --exclude-standard -- assets/
```

## Moving the data

1. Copy or extract the source tree. Run `python3 -B bench.py verify` from its root.
2. Get the benchmark data from [ORNL](https://doi.org/10.13139/ORNLNCCS/17259197). Separate public links for all weights will appear under [Model weights](../README.md#model-weights). Follow the instructions and checksums included with each inference export. For the original research archive, place the files listed in `weights.json` under `assets/weights/`. Place files from the other seven manifests under `assets/inputs/`. Preserve the directory structure in each manifest. For example, the manifest entry `tiles/A/tiles/example.png` would go under `assets/inputs/tiles/A/tiles/`. Keep the index supplied with the source. The launcher does not download a dataset.
3. Check the groups you received. Only load trusted model files and prediction caches. Set up the [ML environments](../environments/README.md) before using model commands.
4. Run the [training and evaluation steps](commands.md) you need. Rebuild the prepared data on the destination because its image links and generated configurations depend on local paths.

```bash
python3 -B bench.py bundle list
python3 -B bench.py bundle check tiles --local
python3 -B bench.py --bundled audit-data
python3 -B bench.py --bundled tables --live --check
```

The last command needs the archived measurement files. It works without the PDF.

| Manifest group | Files | When to transfer |
|---|---:|---|
| [tiles](../assets/manifests/tiles.json) | 1,538 | RGB tiles and LabelMe annotations for data checks and training |
| [overlays](../assets/manifests/overlays.json) | 1,268 | Height fusion |
| [evidence](../assets/manifests/evidence.json) | 797 | Original measurement files, label exports, spatial indexes, map and paper PDF |
| [weights](../assets/manifests/weights.json) | 116 | Pretrained models, selected checkpoints and figure inference |
| [predictions](../assets/manifests/predictions.json) | 52 | Cached detector and mask results for replay or figures |
| [references](../assets/manifests/references.json) | 1,308 | Historical labels, settings, training records and figure comparisons |
| [sources](../assets/manifests/sources.json) | 536 | Source imagery, height inputs and sample data |
| [geography](../assets/manifests/geography.json) | 5 | Three LiDAR height rasters and two NC mosaics |

The complete input inventory contains **5,620 files, about 48.59 GiB**. The index is tracked separately. The [checkpoint guide](../README.md#model-weights) lists the weight subdirectories. Check the 116 original weight files independently with `python3 -B bench.py bundle check weights --local`. Use `bundle check GROUP --local` for any other group.

## Checking a complete copy

Place the original version of `CWD_WACV27.pdf` in `assets/inputs/` before running the full checks. The manuscript version matters because the checker extracts the printed table values from pages 6–8.

```bash
python3 -B bench.py bundle check --local
python3 -B bench.py --bundled verify --live
```

The first command hashes every input and rejects symbolic links. The second checks the PDF, data, original measurements, framework files, interpreters and DINOv3 weights. It needs the [runtime dependencies](../environments/README.md), including Poppler. In the original research workspace, `python3 -B bench.py verify --live` reads the parent directory's PDF.

`bundle plan` and `bundle stage` are for maintainers who already have the original research tree. They inspect that workspace and expect the source files to exist. Use `bundle list` on a fresh checkout.
