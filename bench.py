"""Command line for the CWDBench paper experiments."""
import sys
sys.dont_write_bytecode = True

import argparse
import os
import shlex
import subprocess
from pathlib import Path
if "--bundled" in sys.argv[1:]:
    os.environ["CWD_BUNDLE"] = "1"

from configs import paths as p
from configs.models import DETECTORS, FUSION, MASKS
from training import recipes
from scripts import figures
from data_preparation import dataset
from data_preparation.annotation.prelabel import checkpoint_for, fresh_output

SEEDS = range(5)
ENVIRONMENTS = {name: runtime for runtime, name in p.ENV_NAMES.items()}
FLIGHTS = ("A", "B", "ACC", "deadtree_all", "NC", "NC_sliced")
TOOLS = {
    "selftest": ("alserver_yolo", "evaluation.selftest", "run geometry and scoring tests"),
    "replay": ("cu121", "tests.replay", "compare current and archived Site B labels"),
    "evaluate": ("cu121", "evaluation.run_eval", "score detections and centerlines"),
    "evaluate-masks": ("scoring", "evaluation.run_masks", "score saved instance masks against the benchmark"),
    "sam-annotations": ("samgeo_env", "data_preparation.sam_masks.annotations", "propose LabelMe annotations with SAM2"),
    "chm-examples": ("cu121", "visualization.dump_chm_examples", "export height fusion examples"),
    "chm-recovered": ("cu121", "visualization.dump_chm_recovered", "show detections recovered by height fusion"),
    "sam-examples": ("cu121", "visualization.dump_sam_logness_examples", "export SAM mask examples"),
    "sam-predict": ("samgeo_env", "data_preparation.sam_masks.predict", "build SAM2 mask caches"),
    "sam-eval": ("cu121", "models.segmentation.seg_protocol_sam", "score cached SAM2 masks"),
    "chm-overlays": ("tcd_env", "data_preparation.chm_generation.make_chm_overlays", "align a height raster with imagery"),
    "tile-mosaic": ("tcd_env", "data_preparation.tile_orthomosaic", "split an orthomosaic into tiles"),
    "mosaic": ("alserver_yolo", "inference.infer_yolo_mosaic", "run detection on a tiled mosaic"),
    "geotiff": ("alserver_yolo", "inference.infer_geotiff", "run sliding window inference on a GeoTIFF"),
    "compare-figures": ("cu121", "scripts.figures", "compare rendered panels to archived images"),
    "check-masks": ("tcd_env", "tests.masks", "load both Mask2Former models and a COCO sample"),
    "check-models": ("cu121", "tests.fusion", "check fusion models on both input modes"),
}


def parser():
    ap = argparse.ArgumentParser(description=__doc__, epilog="See docs/baselines.md for training, docs/inference.md for predictions and docs/evaluation.md for scoring.")
    ap.add_argument("--bundled", action="store_true", help="use local files under assets/inputs and assets/weights")
    ap.add_argument("--dry-run", action="store_true", help="show external commands without executing")
    subs = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")
    subs.add_parser("verify", add_help=False, help="check the saved results and source files")
    subs.add_parser("tables", add_help=False, help="rebuild or check the three paper tables")
    subs.add_parser("bundle", add_help=False, help="list published inputs, plan, stage or verify files")
    subs.add_parser("audit-data", help="check the 714 indexed pairs, splits, labels and hashes")
    check = subs.add_parser("check-env", help="test one installation without data or weights")
    check.add_argument("name", choices=ENVIRONMENTS)
    subs.add_parser("check-configs", help="load model configurations in their native environments")
    annotate = subs.add_parser("prelabel", help="predict boxes and SAM2 masks on new unlabeled RGB tiles")
    annotate.add_argument("--tiles-dir", type=Path, required=True, help="folder of PNGs, no labels required")
    annotate.add_argument("--out", type=Path, required=True, help="new folder for boxes/ and review/")
    annotate.add_argument("--model", choices=DETECTORS, default="yolo11n")
    annotate.add_argument("--seed", type=int, choices=SEEDS, default=0)
    annotate.add_argument("--checkpoint", type=Path, help="override the selected detector checkpoint")
    annotate.add_argument("--conf", type=float, default=0.25, help="minimum box confidence (default 0.25)")
    annotate.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    annotate.add_argument("--limit", type=int, default=0, help="process the first N PNGs (0 means all)")
    annotate.add_argument("--boxes-only", action="store_true", help="stop for manual box review before SAM2")
    gui = subs.add_parser("labelme", help="review a LabelMe folder with optional CHM overlays on a desktop")
    gui.add_argument("--tiles-dir", type=Path, required=True)
    gui.add_argument("--chm-dir", type=Path, help="aligned overlay PNGs with matching names")
    gui.add_argument("--chm-dir2", type=Path, help="optional second overlay folder")
    build = subs.add_parser("prepare", help="create training data and NC crops in work/")
    build.add_argument("formats", nargs="+", choices=["obb", "seg", "dota", "coco", "nc", "kc", "dsmdtm", "sample"])
    train = subs.add_parser("train", help="train one model and seed")
    train.add_argument("model", choices=recipes.MODELS)
    pred = subs.add_parser("predict", help="generate detector predictions")
    pred.add_argument("model", choices=DETECTORS)
    pred.add_argument("flight", choices=FLIGHTS)
    pred.add_argument("checkpoint", type=Path)
    seg = subs.add_parser("segment", help="score a segmentation checkpoint")
    seg.add_argument("model", choices=[k for k in MASKS if not k.startswith("sam")])
    seg.add_argument("checkpoint", type=Path)
    chm = subs.add_parser("fusion-eval", help="evaluate a height fusion checkpoint")
    chm.add_argument("model", choices=FUSION)
    chm.add_argument("checkpoint", type=Path)
    for job in [train, pred, seg, chm]:
        job.add_argument("--seed", type=int, choices=SEEDS, default=0)
    nc = subs.add_parser("merge-nc", help="merge NC crop detections")
    nc.add_argument("predictions", type=Path)
    nc.add_argument("--conf", type=float, required=True)
    nc.add_argument("--legacy-best-f1", action="store_true")
    plot = subs.add_parser("figures", help="render paper panels by figure number")
    plot.add_argument("numbers", nargs="*", type=int, metavar="N")
    for command, (_, _, description) in TOOLS.items():
        subs.add_parser(command, add_help=False, help=description)
    return ap


def main():
    ap = parser()
    args, other = ap.parse_known_args()
    command, dry = args.command, args.dry_run
    if other and command not in {*TOOLS, "tables", "verify", "bundle"}:
        ap.error("unexpected arguments " + " ".join(other))

    def launch(runtime, argv, extra=None):
        interpreter = p.python(runtime)
        cmd = [str(interpreter), "-B", *map(str, argv)]
        libs = [p.ROOT, p.ROOT / "models/chm_fusion", *p.DETECTOR_LIBS.get(runtime, ())]
        extra = {**(extra or {}), "PYTHONPATH": os.pathsep.join(map(str, libs))}
        if dry:
            print(shlex.join([f"{k}={v}" for k, v in extra.items()] + cmd))
            return
        if not interpreter.is_file():
            ap.error(f"Cannot find Python for {p.ENV_NAMES[runtime]} at {interpreter}. "
                     f"Follow environments/README.md or set CWD_PY_{runtime.upper()}.")
        env = {**p.environment(), **extra}
        # Keep training side effects (e.g. library defaults) in the ignored work tree.
        result = subprocess.run(cmd, cwd=p.WORK, env=env)
        if result.returncode:
            raise SystemExit(result.returncode)

    if command == "check-env":
        launch(ENVIRONMENTS[args.name], ["-m", "tests.environment", args.name])
    elif command == "prelabel":
        if not 0 <= args.conf <= 1 or args.limit < 0:
            ap.error("Use --conf between 0 and 1 and a nonnegative --limit")
        tiles = args.tiles_dir.resolve()
        checkpoint = args.checkpoint.resolve() if args.checkpoint else checkpoint_for(args.model, args.seed)
        out = args.out.resolve()
        if not dry:
            try:
                fresh_output(out)
            except ValueError as exc:
                ap.error(str(exc))
            if not any(tiles.glob("*.png")):
                ap.error(f"No PNG tiles in {tiles}")
            if not checkpoint.is_file():
                ap.error(f"Missing detector checkpoint {checkpoint}")
            if not args.boxes_only and not p.SAM2.is_file():
                ap.error(f"Missing SAM2 checkpoint {p.SAM2}. Use --boxes-only for detection alone.")
        cfg = [] if args.model == "yolo11n" else ["--config", recipes.config(args.model, args.seed, not dry)]
        launch(DETECTORS[args.model][2], ["-m", "data_preparation.annotation.prelabel",
               "--tiles-dir", tiles, "--out", out / "boxes", "--model", args.model,
               "--checkpoint", checkpoint, "--conf", args.conf, "--device", args.device,
               "--limit", args.limit, *cfg])
        if not args.boxes_only:
            launch("samgeo_env", ["-m", "data_preparation.sam_masks.annotations", "--include-boxes",
                   "--tiles-dir", out / "boxes", "--out", out / "review", "--device", args.device])
    elif command == "labelme":
        if args.chm_dir2 and not args.chm_dir:
            ap.error("--chm-dir2 requires --chm-dir")
        folder = args.tiles_dir.resolve()
        if not dry and (not folder.is_dir() or folder.is_relative_to(p.ASSETS.resolve())):
            ap.error("Open a working copy of the images and labels outside assets/")
        options = []
        for flag, path in [("--chm-dir", args.chm_dir), ("--chm-dir2", args.chm_dir2)]:
            if path:
                if not dry and not any((path / f.name).is_file() for f in folder.glob("*.png")):
                    ap.error(f"No matching overlay PNGs in {path}")
                options.extend([flag, path.resolve()])
        launch("labelme", ["-m", "data_preparation.annotation.labelme_chm", *options, folder])
    elif command == "bundle":
        from scripts import bundle
        bundle.main(other, dry)
    elif command in ("tables", "verify"):
        from scripts import tables, verify
        sys.argv = [command, *other]
        (tables if command == "tables" else verify).main()
    elif command in TOOLS:
        env, module, _ = TOOLS[command]
        if command in ("evaluate", "evaluate-masks", "mosaic", "geotiff", "chm-overlays", "sam-annotations", "tile-mosaic"):
            for i, arg in enumerate(other[:-1]):
                if arg in ("--pred", "--validation", "--tiles-dir", "--tiles", "--image", "--weights",
                           "--config", "--tiles-index", "--acc-frame-geom", "--index", "--chm-raster", "--out", "--src"):
                    other[i+1] = str(Path(other[i+1]).resolve())
        if command == "evaluate":
            if "mask" in other or "both" in other:
                env = "alserver_yolo"
            elif not any(arg.endswith(".pt") for arg in other):
                env = "scoring"
        if command in ("mosaic", "geotiff") and "oriented_rcnn" in other:
            env = "striprcnn"
        launch(env, ["-m", module, *other])
    elif command == "check-configs":
        for runtime in ("ai4rs", "striprcnn", "mmyolo", "tcd_env"):
            launch(runtime, ["-m", "tests.framework_configs", runtime])
    elif command == "audit-data":
        try:
            dataset.audit()
        except (FileNotFoundError, ValueError) as error:
            ap.error(str(error))
    elif command == "prepare":
        for fmt in args.formats:
            if fmt in ("kc", "dsmdtm"):
                launch("cu121", ["-m", "data_preparation.chm_generation.bake", fmt])
            elif fmt in ("nc", "sample"):
                launch("cu121", ["-m", "data_preparation." + fmt])
            elif dry:
                print(f"Prepare {fmt} in {p.DATA}")
            else:
                dataset.prepare(fmt)
    elif command == "train":
        recipes.train(args.model, args.seed, launch, dry)
    elif command == "predict":
        model = args.model
        out = p.WORK / "preds" / f"{model}_{args.flight}_s{args.seed}.pkl"
        cfg = [] if model == "yolo11n" else [recipes.config(model, args.seed, not dry)]
        launch(DETECTORS[model][2], ["-m", "models.detection.predict", model, args.flight,
                                     args.checkpoint.resolve(), out, *cfg])
    elif command == "merge-nc":
        if not 0 <= args.conf <= 1:
            ap.error("Expected confidence in [0, 1]")
        out = p.WORK / "metrics" / (args.predictions.stem + "_NC.json")
        legacy = ["--legacy-best-f1"] if args.legacy_best_f1 else []
        launch("scoring", ["-m", "evaluation.nc", args.predictions.resolve(), out, args.conf, *legacy])
    elif command == "segment":
        if args.model in recipes.M2F and args.seed:
            ap.error("Mask2Former uses a single run")
        if args.model in recipes.M2F:
            cfg = recipes.config(args.model, args.seed, not dry)
            launch("tcd_env", ["-m", "models.segmentation.seg_protocol_m2f", cfg,
                               args.checkpoint.resolve(), args.model[4:]])
        else:
            launch("cu121", ["-m", "models.segmentation.yolo", args.model,
                             args.checkpoint.resolve(), args.seed])
    elif command == "fusion-eval":
        launch("cu121", ["-m", "models.chm_fusion.evaluate", args.checkpoint.resolve(),
                         f"{args.model}_s{args.seed}"], recipes.overlay_env(args.model))
    elif command == "figures":
        if any(n not in figures.PANELS for n in args.numbers):
            ap.error("Specify figure numbers 2–15. Use prepare sample for Figure 1 inputs")
        figures.run(launch, args.numbers)


if __name__ == "__main__":
    main()
