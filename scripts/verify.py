"""Local source and evidence checks. Use --live to include external research assets."""
import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
from configs import paths as p
from configs.models import DETECTORS, FUSION
from data_preparation import dataset
from scripts import tables
from training import recipes


def sources():
    files = list(p.ROOT.glob("*.py"))
    for directory in p.ROOT.iterdir():
        if directory.is_dir() and directory not in (p.WORK, p.ASSETS) and not directory.name.startswith("."):
            files.extend(directory.rglob("*.py"))
    for file in files:
        text = file.read_text()
        ast.parse(text, filename=str(file))
        if re.search(r"/(mnt/helene|tmp|home)/", text):
            raise ValueError(f"Unconfigured path in {file}")
    for key in [*list(DETECTORS)[1:], *recipes.M2F]:
        for seed in ([0] if key in recipes.M2F else range(5)):
            recipes.config(key, seed, False)
    print(f"{len(files)} Python files parsed, templates checked at all paper seeds")


def evidence(live):
    rows = json.loads(tables.SNAPSHOT.read_text())
    if len(rows) != 281:
        raise ValueError("Incomplete observations")
    if live and rows != tables.read_archive():
        raise ValueError("Archive changed. Run tables --live for details")
    for name, output in tables.render(rows):
        if (p.RESULTS / "tables" / name).read_text() != output:
            raise ValueError(f"Stale table output {name}")
    print(f"Verified {len(rows)} records" + (" against live files" if live else " from local evidence"))


def label_changes():
    current = {img.stem: len(boxes) for img, boxes, _ in dataset.tiles("B")}
    historical = []
    for tag in ("cwd_CtoA/labels/test", "cwd_CtoA_dota/test/annfiles"):
        directory = p.ARCHIVE / "datasets" / tag
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        historical.append({f.stem: len(f.read_text().splitlines()) for f in directory.glob("*.txt")})
    result = ["tile,current,archived_YOLO,archived_DOTA"]
    for tile in sorted(set(current).union(*historical)):
        counts = [d.get(tile, "") for d in [current, *historical]]
        if len(set(counts)) != 1:
            result.append(",".join([tile, *map(str, counts)]))
    return "\n".join(result) + "\n"


def assets():
    paper = p.INPUT / "CWD_WACV27.pdf"
    if hashlib.sha256(paper.read_bytes()).hexdigest() != "2ff4b1be6b8286f44ecddf75e2ef75af4028398af902068265846dc7bd699cb0":
        raise ValueError("Paper version has changed")
    tool = p.python("m2f").parent / "pdftotext"
    if not tool.is_file():
        tool = shutil.which("pdftotext")
    if not tool:
        raise FileNotFoundError("Install Poppler pdftotext to check the source PDF")
    output = subprocess.check_output([tool, "-layout", paper, "-"], env=p.environment(), text=True)
    pages = output.split("\f")
    reference = json.loads((tables.EVIDENCE / "paper.json").read_text())
    for page, key, size in ((6, "a", 18), (7, "b", 8), (8, "c", 9)):
        numbers = [re.findall(r"[01]\.\d{3}", line) for line in pages[page-1].splitlines()]
        if [row for row in numbers if len(row) == size] != reference[key]:
            raise ValueError(f"Mismatch extracting table from PDF page {page}")
    print("All 720 reference values verified directly against the PDF")
    dataset.audit()
    if label_changes() != (tables.EVIDENCE / "site_b_labels.csv").read_text():
        raise ValueError("Site B label counts changed")
    needed = paper_weights() + paper_assets()
    needed += [p.python(env) for env in json.loads((p.ROOT / "environments/versions.json").read_text())]
    needed += [p.FRAMEWORKS / env / "tools/train.py" for env in p.DETECTOR_LIBS]
    needed.append(p.FRAMEWORKS / "mmrotate1x/mmrotate/__init__.py")
    needed += [p.DINO / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"]
    missing = sorted({file for file in needed if not file.is_file() or not file.stat().st_size})
    if missing:
        raise SystemExit("Missing assets\n" + "\n".join(map(str, missing)))
    print(f"Paper hash and {len(set(needed))} asset paths checked")


def paper_weights():
    """Checkpoints used in the tables, figure exports and training recipes."""
    needed = [value[1] for value in recipes.YOLO.values()]
    needed.append(p.SAM2)
    for template in (p.ROOT / "configs/detection").glob("*.in"):
        needed.extend(p.PRETRAINED / name for name in re.findall(r"@PRETRAINED@/([^']+)", template.read_text()))
    for key in FUSION:
        needed.extend(p.FUSION_WEIGHTS / key / f"seed_{i}/best.pt" for i in range(5))
    needed.append(p.FUSION_WEIGHTS / "figure_8/seed_0/best.pt")
    for key in recipes.M2F:
        needed.append(p.SEGMENTATION_WEIGHTS / key / "best.pth")
    for key in ("yolov8_normal_ft", "yolov8_deadwood_ft"):
        needed.append(p.SEGMENTATION_WEIGHTS / key / "best.pt")
    for i in range(5):
        needed.append(p.SEGMENTATION_WEIGHTS / "yolo11n_seg" / f"seed_{i}/best.pt")
        for key in DETECTORS:
            run = p.DETECTION_WEIGHTS / key / f"seed_{i}"
            if key == "yolo11n":
                needed.append(run / "best.pt")
                continue
            # Preserve the final epoch and the separate validation selections.
            needed.append(run / "epoch_72.pth")
            if key != "o2":
                metric = "dota_mAP" if key in ("rtmdet", "of") else "mAP"
                best = list(run.glob(f"best_{metric}_epoch_*.pth"))
                if len(best) != 1:
                    raise ValueError(f"Expected one best validation checkpoint in {run}")
                needed.append(best[0])
    return needed


def paper_assets():
    """Additional paper inputs shared by live verification and the transfer command."""
    needed = []
    # The immutable paper predictions retain their original flight IDs.
    for site in ("A", "ACC", "deadtree_all", "NC"):
        keys = ["yolo11n", "o2_rtdetr", "oriented_rcnn", "strip_rcnn"]
        if site != "NC":
            keys.append("orientedformer")
            needed.extend(p.SAM / f"sam_{site}_{v}.pkl" for v in ("logness", "argmax"))
            needed.extend(p.EXAMPLES / site / file for file in
                          ["tiles.json", "scored_all.pkl", "masks_sam.pkl", "masks_yolo.pkl",
                           "masks_m2f_dinov3.pkl", "masks_m2f_effnet.pkl",
                           "masks_yolov8_dw_ft.pkl", "masks_yolov8_dw_zero.pkl"])
        if site in ("A", "ACC"):
            keys += ["redet", "rtmdet_r", "lsknet"]
        needed.extend(p.PREDS / f"{key}_{site}.pkl" for key in keys)
    needed += [p.input_path("notes/dataset_coverage_map_satellite_relabeled4.svg"),
               p.input_path("supp_sample_dataset/README.md")]
    for site, variants in {"A": ("chm_overlays_pc", "chm_overlays_dsmdtm"),
                           "B": ("chm_overlays", "chm_overlays_dsmdtm"),
                           "ACC": ("chm_overlays_pc", "chm_overlays")}.items():
        images = [im for im, *_ in dataset.tiles(site)]
        folder = p.site_dir(site)
        for source in variants:
            needed.extend(folder / source / im.name for im in images)
    return needed


def main():
    from scripts import bundle

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="also inspect original data, runs and figure inputs")
    args = ap.parse_args()
    sources()
    stats = list(bundle.inventory())
    print(f"{len(stats)} manifests describe {sum(n for _, n, _ in stats):,} inputs. "
          "Use bundle check --local to verify file contents.")
    print(f"Checked {len(dataset.read_public_index())} split entries against the tile manifest")
    evidence(args.live)
    if args.live:
        assets()
    print("Checks passed. Paper differences are recorded in results/tables/comparison.md")
