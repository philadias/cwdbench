"""Convert NumPy instance masks and confidence scores to CWDBench prediction JSON."""
import argparse
import json
from pathlib import Path

import numpy as np


def encode_mask(mask):
    """Count alternating background and foreground pixels, reading down each column."""
    flat = mask.reshape(-1, order="F")
    if mask.ndim != 2 or not flat.any() or not np.all((flat == 0) | (flat == 1)):
        raise ValueError("Each mask must be a nonempty two-dimensional binary array")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, changes, flat.size]).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def export(folder, output):
    data = {}
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as arrays:
            masks, scores = arrays["masks"], arrays["scores"]
            if masks.ndim != 3 or scores.shape != (len(masks),):
                raise ValueError(f"{file} needs masks shaped (N, H, W) and scores shaped (N,)")
            if not np.all((0 <= scores) & (scores <= 1)):
                raise ValueError(f"{file} has confidence scores outside [0, 1]")
            data[file.stem] = [{"score": float(s), "segmentation": encode_mask(m)}
                               for m, s in zip(masks, scores)]
    if not data:
        raise ValueError(f"No .npz files in {folder}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(data, stream, allow_nan=False)
    print(f"Saved {len(data)} tiles to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="one .npz file for every tile in a single split")
    parser.add_argument("output", type=Path, help="a new JSON file")
    args = parser.parse_args()
    try:
        export(args.folder, args.output)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
