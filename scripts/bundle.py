"""Stage selected paper inputs without moving the original research tree."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from configs import paths as p
from configs.models import ARCHIVE_DETECTORS, FUSION
from data_preparation.dataset import SITE_COUNTS
from scripts import figures, tables, verify
from training import recipes

GROUPS = ("evidence", "tiles", "overlays", "weights", "predictions", "sources",
          "geography", "references")
GEOGRAPHY = (
    "KC_v2/ACC_chm_3m_drone_p2r_5cm_filled.tif",
    "KC_v2/Woodfin_chm_3m_drone_p2r_5cm_filled.tif",
    "KC_v2/Woodfin_chm_drone_p2r_5cm_filled.tif",
    "nc_woodfin/NCA_labeled_tiles_mosaic.tif",
    "nc_woodfin/NCB_labeled_tiles_mosaic.tif",
)


def group_root(group):
    """Manifest paths are relative to the local destination for their group."""
    return p.ASSETS / ("weights" if group == "weights" else "inputs")


def archived_references():
    """Preserve historical splits and settings separately from current training inputs."""
    yield from figures.reference_panels()
    datasets = p.ARCHIVE / "datasets"
    # The Site B detection test exports are already in evidence. The NC and
    # DeadTrees jobs reused the Woodfin A training and validation labels.
    for split in ("train", "val"):
        yield from (datasets / "cwd_CtoA/labels" / split).glob("*.txt")
        yield from (datasets / "cwd_CtoA_dota" / split / "annfiles").glob("*.txt")
    for split in ("train", "val", "test", "test_ACC"):
        yield datasets / "cwd_CtoA_coco" / split / "annotations.json"
    yield from (datasets / "cwd_CtoA_seg/labels").glob("*/*.txt")
    for variant in ("cwd_CtoNC", "cwd_Ctodeadtree_all"):
        yield from (datasets / variant / "labels/test").glob("*.txt")
    for name in ("cwd_CtoA/cwd.yaml", "cwd_CtoA_seg/cwd_seg.yaml", "cwd_CtoNC/cwd.yaml",
                 "cwd_Ctodeadtree_all/cwd.yaml"):
        yield datasets / name

    # Only include configuration and training records for selected runs.
    for model in ("effnet", "dinov3"):
        yield p.ARCHIVE_MODELS / f"mask2former/m2f_{model}_cwd_cA.yaml"
    # Logs retain the original training identifiers even after weights move.
    runs = {p.RUNS / f"cwd_{key}_cA" for key in recipes.M2F}
    runs.add(p.OVERLAY / "ov_xattn_kcp020_obb_s0")
    for seed in range(5):
        runs.add(p.RUNS / f"yolo11n_seg_s{seed}")
        runs.update(p.RUNS / f"{prefix}_s{seed}" for _, prefix, _ in ARCHIVE_DETECTORS.values())
        runs.update(p.OVERLAY / f"ov_{prefix}_obb_s{seed}" for _, prefix in FUSION.values())
    for run in sorted(runs):
        for pattern in ("*.py", "args.yaml", "config.yaml", "results.csv"):
            yield from run.glob(pattern)


def catalog(selected=GROUPS):
    """Use the paper verification list instead of copying entire experiment trees."""
    groups = {k: {} for k in GROUPS}
    # Map individual CWD_* overrides back to the same logical layout.
    roots = [
        (p.TILES, "tiles"), (p.RUNS, "final_codebase/runs"),
        (p.VERIFIED_DATA, "dataset/all_verified_data"),
        (p.PROTOCOL, "final_codebase/models/analysis/mask_recovery"),
        (p.EXAMPLES, "final_codebase/models/analysis/figs/seg_examples"),
        (p.PREDS, "final_codebase/models/analysis/preds"),
        (p.ANALYSIS, "final_codebase/models/analysis"),
        (p.ARCHIVE_MODELS, "final_codebase/models"),
        (p.ARCHIVE, "final_codebase"), (p.OVERLAY, "chm_fusion/runs/overlay"),
        (p.CHM, "chm_fusion"), (p.SAM, "cwd_experiments/c2a/sam_preds"),
        (p.C2A, "cwd_experiments/c2a"),
        *((folder, key) for key, folder in p.archive_locations(p.WS).items()),
        (p.ASSETS / "inputs", ""),
        (p.WS, ""),
    ]
    weight_roots = [
        (p.SAM2, "pretrained/sam2/sam2_hiera_large.pt"),
        (p.DEADWOOD, "pretrained/yolo/YOLOv8n_both.pt"),
        (p.PRETRAINED, "pretrained/detectors"), (p.WEIGHTS, "pretrained/yolo"),
        (p.WEIGHT_ROOT, ""),
    ]

    def add(group, file):
        for base, prefix in (weight_roots if group == "weights" else roots):
            if file.is_relative_to(base):
                name = str(Path(prefix) / file.relative_to(base))
                break
        else:
            raise ValueError(f"Unexpected input outside workspace and tile roots: {file}")
        if group in ("tiles", "overlays"):
            root, folder, rest = name.split("/", 2)
            name = f"{root}/{public_sites.get(folder, folder)}/{rest}"
        if not file.is_file():
            raise FileNotFoundError(file)
        if name in groups[group] and groups[group][name] != file:
            raise ValueError(f"Conflicting sources for {name}")
        groups[group][name] = file

    if "weights" in selected:
        for f in verify.paper_weights():
            add("weights", f)
        if set(selected) == {"weights"}:
            return groups

    public_sites = {folder: site for site, folder in p.site_folders(p.TILES).items()}

    # Keep the original per-run measurements and both historical label sets.
    origins = {"RUNS": p.RUNS, "CHM": p.CHM, "PROTOCOL": p.PROTOCOL}
    for origin, *_ in json.loads(tables.SNAPSHOT.read_text()).values():
        key, name = origin.split("/", 1)
        add("evidence", origins[key] / name)
    for pattern in ("cwd_CtoA/labels/test/*.txt", "cwd_CtoA_dota/test/annfiles/*.txt"):
        for f in (p.ARCHIVE / "datasets").glob(pattern):
            add("evidence", f)
    for f in p.PROTOCOL.glob("*.json"):
        add("evidence", f)
    for name in ("CWD_WACV27.pdf", "acc_prep/acc_frame_geom.csv",
                 "dataset/all_verified_data/ortho_tiles_4096_labelled/tiles_index.csv",
                 "dataset/all_verified_data/ortho_tiles_153607_verified/tiles_index.csv"):
        add("evidence", p.input_path(name))
    for site in SITE_COUNTS:
        for f in (p.site_dir(site) / "tiles").iterdir():
            if f.suffix in (".json", ".png"):
                add("tiles", f)
    for f in verify.paper_assets():
        if f.is_relative_to(p.TILES):
            group = "overlays"
        elif f.suffix == ".pkl":
            group = "predictions"
        else:
            group = "evidence"
        add(group, f)

    for pattern in ("**/*.png", "**/*.json"):
        for f in p.VERIFIED_DATA.glob(pattern):
            if f.is_file():
                add("sources", f)
    for pattern in ("KC_dtm/chm_dsmdtm/*_chm.tif", "KC_dtm/chm_32617.tif",
                    "pc_labels/*_dsm_ndsm.tif", "supp_sample_dataset/**/*"):
        top, subpattern = pattern.split("/", 1)
        directory = p.input_path(top)
        for f in directory.glob(subpattern):
            if f.is_file() and str(Path(top) / f.relative_to(directory)) not in groups["evidence"]:
                add("sources", f)
    if "geography" in selected:
        for relative in GEOGRAPHY:
            add("geography", p.input_path(relative))
    if "references" in selected:
        for f in archived_references():
            add("references", f)
    return groups


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def destination(base, name):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe bundle path {name}")
    # Manifest keys always follow the release layout. Resolve the destination
    # independently of CWD_TILES, which may point to an older source tree.
    if len(rel.parts) >= 3 and rel.parts[0] == "tiles" and rel.parts[1] in ("A", "B"):
        root, site, *rest = rel.parts
        rel = Path(root, p.site_folders(base / root).get(site, site), *rest)
    out = base / rel
    if out.parent.resolve() != out.parent:
        raise ValueError(f"Refusing redirected destination {out.parent}")
    return out


def inventory():
    """Validate metadata without opening any of the external inputs."""
    seen = set()
    for group in GROUPS:
        records = json.loads((p.ASSETS / f"manifests/{group}.json").read_text())
        if not records:
            raise ValueError(f"Empty manifest: {group}")
        for name, record in records.items():
            key = Path(name)
            if (key.is_absolute() or ".." in key.parts or not key.parts or str(key) != name
                    or group_root(group) / key in seen or not re.fullmatch("[a-f0-9]{64}", record.get("sha256", ""))
                    or not isinstance(record.get("bytes"), int) or record["bytes"] < 0):
                raise ValueError(f"Invalid or duplicate input in {group}: {name}")
            seen.add(group_root(group) / key)
        yield group, len(records), sum(record["bytes"] for record in records.values())


def stage(src, out, copy):
    """Only replace a symlink to this source. Keep independent files immutable."""
    before = src.stat()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_symlink():
        if out.resolve(strict=True) != src.resolve(strict=True):
            raise ValueError(f"Conflicting link {out}")
    elif out.exists():
        checksum = digest(src)
        if not out.is_file() or digest(out) != checksum:
            raise ValueError(f"Conflicting file {out}")
        return {"bytes": before.st_size, "sha256": checksum}
    if not copy:
        if not out.is_symlink():
            out.symlink_to(os.path.relpath(src, out.parent))
        return {"bytes": before.st_size, "link": os.readlink(out), "mtime_ns": before.st_mtime_ns}

    # Read back the destination before promoting it. An interrupted copy leaves
    # either the original link or no file, and the same command can be repeated.
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        shutil.copyfile(src, tmp)
        checksum = digest(tmp)
        after = src.stat()
        if (before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns
                or digest(src) != checksum):
            raise ValueError(f"Source changed or copy failed for {src}")
        if out.is_symlink() and out.resolve(strict=True) == src.resolve(strict=True):
            os.replace(tmp, out)
        else:
            os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return {"bytes": before.st_size, "sha256": checksum}


def check(base, records, local=False):
    if not records:
        raise ValueError("Empty transfer manifest")
    for name, record in records.items():
        out = destination(base, name)
        if not out.is_file() or out.stat().st_size != record["bytes"]:
            raise ValueError(f"Missing or resized input {out}")
        if "link" in record:
            if local:
                raise ValueError(f"Still linked to an external input: {out}")
            if (not out.is_symlink() or os.readlink(out) != record["link"]
                    or out.stat().st_mtime_ns != record["mtime_ns"]):
                raise ValueError(f"Linked input changed: {out}")
        elif out.is_symlink() or digest(out) != record["sha256"]:
            raise ValueError(f"Checksum mismatch: {out}")


def main(argv, dry=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "plan", "stage", "check"],
                        help="list published metadata, plan from existing files, stage inputs, or check hashes")
    parser.add_argument("groups", nargs="*", metavar="GROUP", help=", ".join(GROUPS))
    parser.add_argument("--copy", action="store_true", help="create verified copies instead of relative links")
    parser.add_argument("--local", action="store_true", help="fail the check if any selected files are linked")
    args = parser.parse_args(argv)
    if (args.copy and args.action != "stage") or (args.local and args.action != "check"):
        parser.error("--copy is for stage and --local is for check")
    groups = args.groups or GROUPS
    if set(groups) - set(GROUPS):
        parser.error("Available groups are " + ", ".join(GROUPS))
    if args.action == "list":
        for group, count, size in inventory():
            if group in groups:
                print(f"{group:12} {count:5} inputs   {size/2**20:9.1f} MiB")
        return
    if p.BUNDLED and args.action != "check":
        parser.error("Plan or stage from the original workspace without --bundled")
    files = None if args.action == "check" else catalog(groups)
    for group in groups:
        manifest = destination(p.ASSETS, f"manifests/{group}.json")
        base = group_root(group)
        if args.action == "check":
            records = json.loads(manifest.read_text())
            check(base, records, args.local)
        else:
            sources = files[group]
            if args.action == "plan" or dry:
                total = sum(f.stat().st_size for f in sources.values())
                print(f"{group:12} {len(sources):5} inputs   {total/2**20:9.1f} MiB")
                continue
            if manifest.is_symlink():
                raise ValueError(f"Unexpected manifest link: {manifest}")
            if not sources:
                raise ValueError(f"No inputs found for {group}")
            old = {}
            if manifest.exists():
                old = json.loads(manifest.read_text())
                if set(old) != set(sources):
                    raise ValueError(f"Input list changed. Review {manifest} before replacing the snapshot.")
                for name, item in old.items():
                    info = sources[name].stat()
                    if "link" in item and (info.st_size, info.st_mtime_ns) != (item["bytes"], item["mtime_ns"]):
                        raise ValueError(f"Source changed since staging: {name}")
                    # A legacy source may now point back into this bundle. Comparing it
                    # to itself cannot detect a write through the legacy path.
                    if "sha256" in item:
                        out = destination(base, name)
                        if args.copy and not out.exists() and not out.is_symlink():
                            if info.st_size != item["bytes"] or digest(sources[name]) != item["sha256"]:
                                raise ValueError(f"Source differs from published snapshot: {name}")
                            continue
                        if out.is_symlink() or not out.is_file() or digest(out) != item["sha256"]:
                            raise ValueError(f"Local snapshot changed since staging: {name}")
            records = {name: stage(src, destination(base, name), args.copy)
                       for name, src in sorted(sources.items())}
            if any("sha256" in item and records[name] != item for name, item in old.items()):
                raise ValueError(f"Refusing to change published checksums in {manifest}")
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, delete=False) as fh:
                json.dump(records, fh, indent=1, sort_keys=True)
                fh.write("\n")
            os.replace(fh.name, manifest)
        links = sum("link" in item for item in records.values())
        print(f"{group:12} {len(records)-links:5} copies   {links:5} links", flush=True)
