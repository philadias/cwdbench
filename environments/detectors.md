# Install a detector that predicts rotated boxes

For YOLO11n, use the [YOLO instructions](README.md#yolo). The seven detectors below use three different versions of the detection software. Choose **one row** and follow the matching section.

| Detector | Setup | Name for training |
|---|---|---|
| O²-RT-DETR or OrientedFormer | [AI4RS](#ai4rs) | `o2` or `of` |
| RTMDet-R | [MMYOLO](#mmyolo) | `rtmdet` |
| ReDet, Oriented R-CNN, Strip R-CNN or LSKNet-S | [Strip R-CNN](#strip-r-cnn) | `redet`, `oriented_rcnn`, `strip_rcnn` or `lsknet` |

## Before you start

Use Linux on an Intel or AMD 64-bit machine, Git, Python 3.10 and an NVIDIA GPU that supports CUDA 11.8. Run commands from the folder containing `bench.py`. The models use [PyTorch 2.0.0](https://pytorch.org/get-started/previous-versions/) and [OpenMMLab packages for CUDA 11.8](https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html).

The commands put the detector code in a folder called `frameworks` beside `cwdbench`. They install the Python packages separately under `work/envs/`. CWDBench loads the correct source code for each model.

Use the download steps on **fresh folders**. If you already have the source, check the versions in [frameworks.json](frameworks.json) and skip the download if they match. For a different source location, [set the detector path](README.md#detector-source-paths).

## AI4RS

```bash
git clone https://github.com/wokaikaixinxin/ai4rs.git ../frameworks/ai4rs
git -C ../frameworks/ai4rs checkout --detach e018cb4a20b307d6c4f0eab290696971c70bf869

python3.10 -m venv work/envs/ai4rs
py=work/envs/ai4rs/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install -r environments/ai4rs.txt
python3 -B bench.py check-env ai4rs
```

## MMYOLO

RTMDet-R needs both source folders. Keep the name `mmrotate1x` so CWDBench can find the right version.

```bash
git clone https://github.com/open-mmlab/mmyolo.git ../frameworks/mmyolo
git -C ../frameworks/mmyolo checkout --detach 8c4d9dc503dc8e327bec8147e8dc97124052f693
git clone https://github.com/open-mmlab/mmrotate.git ../frameworks/mmrotate1x
git -C ../frameworks/mmrotate1x checkout --detach 3ff004eb21ea040455b5585db229edba4037f1bf

python3.10 -m venv work/envs/mmyolo
py=work/envs/mmyolo/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install -r environments/mmyolo.txt
python3 -B bench.py check-env mmyolo
```

## Strip R-CNN

All four models in this group need the [local changes](striprcnn-local.patch) to [Strip R-CNN](https://github.com/HVision-NKU/Strip-R-CNN). These include support for [LSKNet](https://github.com/zcablii/LSKNet), dataset loading and a GPU indexing fix. Apply the changes **once** to the exact version below. The original research workspace already includes them.

```bash
git clone https://github.com/HVision-NKU/Strip-R-CNN.git ../frameworks/striprcnn
git -C ../frameworks/striprcnn checkout --detach c2d3cf4f9c561f4dea6d6779bcc7aaf3c5ae1b78
patch_file="$PWD/environments/striprcnn-local.patch"
git -C ../frameworks/striprcnn apply --check "$patch_file" &&
  git -C ../frameworks/striprcnn apply "$patch_file"
```

Git may warn about trailing spaces. Keep the original whitespace so the file checks pass.

```bash
python3.10 -m venv work/envs/striprcnn
py=work/envs/striprcnn/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118
"$py" -m pip install -r environments/striprcnn.txt
python3 -B bench.py check-env striprcnn
```

## After installation

Look for `Package check passed` and your GPU name. The check reads the model settings. For Strip R-CNN, it also verifies the five changed files. If you see a missing `mmcv` package, check that you used Python 3.10 and the CUDA 11.8 command for your model.

To train, [install the dataset](../docs/datasets.md), run `python3 -B bench.py prepare dota` and place the required [pretrained files](../assets/manifests/weights.json) in `assets/weights/pretrained/detectors/`. The [baseline guide](../docs/baselines.md#other-detectors) lists the files and command for each model. To score saved predictions, install the [CPU scoring packages](README.md#score-saved-predictions) or use an existing YOLO installation.
