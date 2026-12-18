"""Run both scorers on two small synthetic tiles without downloading any model or data."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "work/examples/quickstart"


def write(name, data):
    file = DEMO / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, indent=2) + "\n")
    return file


def score(command, predictions, output):
    subprocess.run([sys.executable, "-B", "bench.py", command, "--tiles-dir", DEMO / "labels",
                    "--pred", predictions, "--conf", "0.5", "--save", output],
                   cwd=ROOT, check=True)
    return json.loads((ROOT / "work/metrics" / output).read_text())


def main():
    # LabelMe uses pairs of x, y coordinates. A box and a mask refer to the same log.
    corners = [[8, 20], [54, 20], [54, 32], [8, 32]]
    outline = [[10, 22], [52, 22], [52, 30], [10, 30]]
    size = {"imageHeight": 64, "imageWidth": 64}
    write("labels/log.json", dict(size, shapes=[
        {"label": "obb_ref", "shape_type": "oriented_rectangle", "points": corners},
        {"label": "cwd", "shape_type": "polygon", "points": outline, "group_id": 1},
    ]))
    write("labels/empty.json", dict(size, shapes=[]))

    # These predictions deliberately match the labels exactly.
    boxes = write("boxes.json", {"log": [[8, 20, 54, 20, 54, 32, 8, 32, 0.95]], "empty": []})
    masks = write("masks.json", {"log": [{"score": 0.95,
                                         "segmentation": [[10, 22, 52, 22, 52, 30, 10, 30]]}],
                                 "empty": []})
    detection = score("evaluate", boxes, "example_boxes.json")
    instances = score("evaluate-masks", masks, "example_masks.json")
    if min(detection["detection"]["iou"]["AP50"], instances["mAP50"], instances["IoU_box"]) < 0.999:
        raise SystemExit("Unexpected example scores. Check the files in " + str(DEMO))
    print("Example passed. Box AP50, mask AP50 and IoU_box are all 1.0.")
    print(f"Inspect the example inputs in {DEMO}")


if __name__ == "__main__":
    main()
