"""One spatial split for OBB, DOTA, YOLO segmentation and COCO."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from configs import paths

SITE_COUNTS = {"A": (278, 7370, 7309), "B": (259, 1827, 1839), "ACC": (97, 298, 297),
               "deadtree_all": (75, 469, 467), "NC": (5, 435, 0)}
SITE_NAMES = {"A": "Woodfin A", "B": "Woodfin B", "ACC": "ACC", "deadtree_all": "DeadTrees", "NC": "NC"}
INDEX = paths.ASSETS / "inputs/tiles/main_dataset.csv"


def read_public_index():
    """Validate the released A/B split without consulting local data folders."""
    files = json.loads((paths.ASSETS / "manifests/tiles.json").read_text())
    with INDEX.open(newline="") as stream:
        return validate_index(csv.DictReader(stream), files)


def read_index():
    """Return the split with paths relative to the local tile root."""
    index = read_public_index()
    # Existing research exports use these physical paths as keys. Never change
    # the paper site, split, counts or hashes when reading an older tile tree.
    folders = paths.site_folders(paths.TILES)
    if folders:
        for row in index.values():
            site = row["internal_folder"]
            if site in folders:
                row["internal_folder"] = folders[site]
                for key in ("image", "annotation"):
                    row[key] = folders[site] + "/" + row[key].split("/", 1)[1]
        return {row["image"]: row for row in index.values()}
    return index


def validate_index(rows, files):
    index = {}
    totals = defaultdict(Counter)
    for row in rows:
        site, name = row["internal_folder"], row["image"]
        image = Path(name)
        if (name in index or site not in SITE_NAMES or row["site"] != SITE_NAMES[site]
                or image.suffix != ".png" or name != f"{site}/tiles/{image.name}"
                or row["annotation"] != str(image.with_suffix(".json"))):
            raise ValueError(f"Invalid or duplicate tile in main_dataset.csv: {name}")
        split = "test"
        if site == "A":
            match = re.search(r"_r(0[0-5])_c\d+__", image.stem)
            if not match:
                raise ValueError(f"Invalid Woodfin A row: {name}")
            split = "val" if match[1] == "05" else "train"
        if row["split"] != split:
            raise ValueError(f"Expected {split} split for {name}")
        for key in ("image", "annotation"):
            digest = row[f"{key}_sha256"]
            if (not re.fullmatch("[0-9a-f]{64}", digest)
                    or files.get("tiles/" + row[key], {}).get("sha256") != digest):
                raise ValueError(f"Tile manifest disagrees with index for {row[key]}")
        boxes, masks = int(row["obb_boxes"]), int(row["grouped_masks"])
        if min(boxes, masks) < 0:
            raise ValueError(f"Negative label count for {name}")
        totals[site].update(tiles=1, boxes=boxes, masks=masks)
        index[name] = row
    for site, expected in SITE_COUNTS.items():
        if tuple(totals[site][key] for key in ("tiles", "boxes", "masks")) != expected:
            raise ValueError(f"Unexpected tile or label counts for {site} in {INDEX.name}")
    if Counter(row["split"] for row in index.values()) != {"train": 238, "val": 40, "test": 436}:
        raise ValueError(f"Unexpected split counts in {INDEX.name}")
    return index


def tiles(site):
    return _tiles(paths.site_dir(site))


def _tiles(folder):
    for annotation in sorted((folder / "tiles").glob("*.json")):
        doc = json.loads(annotation.read_text())
        shapes = doc.get("shapes", [])
        if any(s.get("label") == "bad_image" for s in shapes):
            continue
        image = annotation.with_suffix(".png")
        if not image.is_file():
            raise FileNotFoundError(image)
        boxes, groups = [], defaultdict(list)
        for i, shape in enumerate(shapes):
            pts = shape.get("points", [])
            if (shape.get("label") == "obb_ref" and shape.get("shape_type") == "oriented_rectangle"
                    and len(pts) == 4):
                boxes.append(pts)
            if shape.get("label") == "cwd" and len(pts) >= 3:
                group = shape.get("group_id")
                groups[("single", i) if group is None else ("group", group)].append(pts)
        yield image, boxes, list(groups.values())


def indexed_tiles(site, index, check_hashes=False):
    """Read one physical internal_folder from read_index(), verifying membership."""
    remaining = {k for k, row in index.items() if row["internal_folder"] == site}
    for image, boxes, groups in _tiles(paths.TILES / site):
        key = str(image.relative_to(paths.TILES))
        if key not in remaining:
            raise ValueError(f"Unindexed tile: {image}")
        remaining.remove(key)
        row = index[key]
        if (len(boxes), len(groups)) != (int(row["obb_boxes"]), int(row["grouped_masks"])):
            raise ValueError(f"Label counts changed for {image}")
        if check_hashes:
            for field in ("image", "annotation"):
                file = paths.TILES / row[field]
                if hashlib.sha256(file.read_bytes()).hexdigest() != row[f"{field}_sha256"]:
                    raise ValueError(f"Checksum mismatch: {file}")
        yield row["split"], (image, boxes, groups)
    if remaining:
        raise ValueError(f"{len(remaining)} missing or excluded tiles under {paths.TILES}, "
                         f"including {min(remaining)}. See docs/datasets.md")


def split():
    index = read_index()
    result = {"train": [], "val": [], "test": []}
    for site in ("A", "B"):
        for name, item in indexed_tiles(paths.site_dir(site).name, index):
            result[name].append(item)
    return result


def counts(items):
    return len(items), sum(len(x[1]) for x in items), sum(len(x[2]) for x in items)


def audit():
    index = read_index()
    for site in SITE_COUNTS:
        groups = defaultdict(list)
        for name, item in indexed_tiles(paths.site_dir(site).name, index, check_hashes=True):
            groups[name].append(item)
        for name, items in groups.items():
            print(SITE_NAMES[site], name, counts(items), "tiles, OBBs, grouped masks")
    print(f"Verified {len(index)} image and annotation pairs against {INDEX.name}")


def normalized(poly):
    return [f"{min(1, max(0, v / 1024)):.6f}" for pt in poly for v in pt]


def coco_annotation(polys, iid, aid):
    x, y = zip(*(point for poly in polys for point in poly))
    area = sum(abs(sum(a*d - b*c for (a,b), (c,d) in zip(poly, poly[1:]+poly[:1]))) / 2
               for poly in polys)
    return dict(id=aid, image_id=iid, category_id=1, iscrowd=0, area=area,
                bbox=[min(x), min(y), max(x)-min(x), max(y)-min(y)],
                segmentation=[[v for pt in poly for v in pt] for poly in polys])


def prepare(fmt):
    split_items = split()
    root = paths.DATA / ("cwd_AtoB" + {"obb": "", "seg": "_seg", "dota": "_dota", "coco": "_coco"}[fmt])
    yolo = fmt in ("obb", "seg")
    for name, items in split_items.items():
        if not items:
            raise ValueError(f"Empty {name} split")
        images = (root / "images" / name) if yolo else (root / name / "images")
        labels = (root / "labels" / name) if yolo else (root / name / "annfiles")
        images.mkdir(parents=True, exist_ok=True)
        if fmt != "coco":
            labels.mkdir(parents=True, exist_ok=True)
        index, anns = [], []
        for iid, (image, boxes, groups) in enumerate(items, 1):
            link = images / image.name
            if not link.is_symlink():
                link.symlink_to(image.resolve())
            elif link.resolve() != image.resolve():
                raise ValueError(f"Unexpected image link {link}")
            if fmt == "coco":
                index.append(dict(id=iid, file_name=image.name, height=1024, width=1024))
                for polys in groups:
                    anns.append(coco_annotation(polys, iid, len(anns)+1))
                continue
            polys = boxes if fmt != "seg" else [poly for group in groups for poly in group]
            lines = []
            for poly in polys:
                coords = normalized(poly)
                if fmt == "dota":
                    lines.append(" ".join(f"{float(v)*1024:.1f}" for v in coords) + " cwd 0")
                else:
                    lines.append("0 " + " ".join(coords))
            (labels / (image.stem + ".txt")).write_text("".join(line+"\n" for line in lines))
        if {f.name for f in images.glob("*.png")} != {t[0].name for t in items}:
            raise ValueError(f"Stale images under {images}")
        if fmt == "coco":
            data = dict(images=index, annotations=anns, categories=[dict(id=1, name="cwd")])
            (root / name / "annotations.json").write_text(json.dumps(data))
        print(fmt, name, counts(items))
    if yolo:
        (root / ("cwd.yaml" if fmt == "obb" else "cwd_seg.yaml")).write_text(
            f"path: {json.dumps(str(root))}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [cwd]\n")
