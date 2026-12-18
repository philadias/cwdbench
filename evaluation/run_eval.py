"""Evaluate predictions at a fixed threshold or one learned on Woodfin A validation."""
import argparse
import os
import json
from pathlib import Path
from configs import paths
from data_preparation.dataset import read_public_index

from . import io as EIO
from . import metrics as M


def build_images(pred, gt, key):
    """{stem: {preds, gts}} using GT list `key` ('obb' or 'cwd'); tiles with no GT entry skipped."""
    images = {}
    for stem, g in gt.items():
        images[stem] = {"preds": [dict(p) for p in pred.get(stem, [])], "gts": [dict(x) for x in g[key]]}
    return images


def main():
    ap = argparse.ArgumentParser(prog="bench.py evaluate", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--pred", required=True, help="YOLO .pt checkpoint, or a .json/.pkl predictions file")
    ap.add_argument("--gt-flight", default="B", help="site to score (default B, the Woodfin test set)")
    ap.add_argument("--tiles-dir", default="", help="override tiles dir (default assets/inputs/tiles/<flight>/tiles)")
    ap.add_argument("--centerline", default="obb", choices=["obb", "mask", "both"])
    ap.add_argument("--task", default="obb", choices=["obb", "seg"], help="YOLO head type (for .pt preds)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--conf", type=float, help="fixed confidence for P/R/F1 and correspondence")
    group.add_argument("--validation", help="predictions on Woodfin A (file or .pt) to tune confidence on row r05")
    ap.add_argument("--legacy-best-f1", action="store_true", help="select detection P/R/F1 on evaluation labels")
    ap.add_argument("--save", help="output JSON filename under work/metrics")
    ap.add_argument("--pred-conf", type=float, default=0.001, help="min conf kept from the model (AP curve)")
    ap.add_argument("--tau-min", type=float, default=4.0)
    ap.add_argument("--eta-match", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N tiles (0 = all)")
    args = ap.parse_args()

    want_cwd = args.centerline in ("mask", "both")
    if args.gt_flight == "C":
        ap.error("Use A for Woodfin training and validation or B for testing.")
    if args.validation and args.gt_flight == "A":
        ap.error("Use Woodfin A for validation and a separate site such as B for evaluation.")
    tiles_dir = args.tiles_dir or paths.site_dir(args.gt_flight) / "tiles"
    gt = EIO.load_gt(args.gt_flight, tiles_dir, want_cwd=want_cwd)
    if not gt:
        ap.error(f"No ground truth at {tiles_dir}")
    if args.validation:
        held_out = {Path(row["image"]).stem for row in read_public_index().values() if row["split"] == "val"}
        val = EIO.load_gt("A", stems=held_out)
        if val.keys() != held_out:
            ap.error("Missing Woodfin A validation labels. Check the dataset with audit-data.")
        if args.validation.endswith(".pt"):
            val_pred = EIO.yolo_predict(args.validation, paths.site_dir("A") / "tiles", sorted(val),
                                        args.imgsz, args.pred_conf, args.task, args.device)
        else:
            val_pred = EIO.load_pred_file(args.validation)
        if val.keys() - val_pred.keys():
            ap.error("Validation predictions must include every held-out tile, including empty lists")
        args.conf = M.select_conf(build_images(val_pred, val, "obb"))
    if not 0 <= args.conf <= 1:
        ap.error("Expected a threshold in [0, 1]")
    print(f"Confidence {args.conf}, legacy detection P/R/F1 {args.legacy_best_f1}")
    stems = sorted(gt)
    if args.limit:
        stems = stems[:args.limit]
        gt = {s: gt[s] for s in stems}

    if args.pred.endswith(".pt"):
        pred = EIO.yolo_predict(args.pred, tiles_dir, stems, imgsz=args.imgsz,
                                conf=args.pred_conf, task=args.task, device=args.device)
    else:
        pred = EIO.load_pred_file(args.pred)

    if not gt.keys() & pred.keys():
        ap.error("No prediction stems match this site")
    # Woodfin A and B share two filenames, so a nonempty intersection can hide a site swap.
    if not args.tiles_dir and gt.keys() - pred.keys():
        ap.error(f"Missing predictions for {len(gt.keys() - pred.keys())} tiles at {args.gt_flight}. "
                 "Check the site and include an empty list for each tile with no detections.")

    # detection + OBB-centerline on the obb_ref GT
    images = build_images(pred, gt, "obb")
    res = M.evaluate(images, centerline_source="obb", tau_min=args.tau_min,
                     eta_match=args.eta_match, conf_thres=args.conf, legacy_best_f1=args.legacy_best_f1)

    # mask-centerline on the cwd polygon GT (separate GT set; needs predicted masks)
    if want_cwd:
        images_m = build_images(pred, gt, "cwd")
        res["correspondence"]["mask"] = M.correspondence_block(
            images_m, "mask", args.tau_min, args.eta_match, args.conf, gamma=2, want_mask=True)
        if args.centerline == "mask":
            res["correspondence"].pop("obb", None)

    target = args.tiles_dir or f"flight {args.gt_flight}"
    print(f"\npred: {args.pred}\nGT: {target} ({len(stems)} tiles)   "
          f"centerline: {args.centerline}\n")
    print(M.format_report(res))
    if args.save:
        directory = paths.WORK / "metrics"
        directory.mkdir(exist_ok=True)
        (directory / os.path.basename(args.save)).write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
