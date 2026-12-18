"""Rebuild Tables 1–3 from compact per-run observations, or verify against the archive."""
import argparse
import json
import re
from statistics import mean, pstdev
from configs import paths as p
from configs.models import ARCHIVE_DETECTORS as DETECTORS, ARCHIVE_SITES as SITES, FUSION, MASKS

EVIDENCE = p.RESULTS / "evidence"
SNAPSHOT = EVIDENCE / "observations.json"
DETECTION = "iou_AP25 iou_AP50 iou_P iou_R iou_F1 corr_P_inst corr_R_inst corr_F_inst corr_F_line".split()
SEGMENTATION = ["mAP25", "mAP50", "IoU_box"]
LOG = re.compile(r"^RESULT seed=(\S+)_s(\d+) (RGB\S+)\s+(\S+)\s+.*?AP50 ([.0-9]+).*?F_inst ([.0-9]+)", re.M)


def read_archive():
    rows = {}

    def record(key, source, values):
        if key in rows:
            raise ValueError(f"Duplicate run {key}")
        rows[key] = [source, *values]

    for site in [*SITES, "old_subset"]:
        for slug, (_, prefix, _) in DETECTORS.items():
            if site == "old_subset" and slug != "lsknet":
                continue
            for seed in range(5):
                file = {"A": "metrics.json", "ACC": "acc_metrics.json",
                        "old_subset": "deadtree_metrics.json"}.get(site)
                name = (f"{prefix}_s{seed}/{file}" if file else
                        f"{slug}_{site}_s{seed}/metrics.json")
                d = json.loads((p.RUNS / name).read_text())
                record(f"{site}/{slug}/{seed}", "RUNS/" + name,
                       [d[k] for k in DETECTION] + [d.get("corr_n_gt"), d.get("c_star")])

    for suffix in ("", "2"):
        name = f"final_cA/overlay/eval_5seed_results{suffix}.txt"
        for model, seed, mode, site, ap, inst in LOG.findall((p.CHM / name).read_text()):
            if model in FUSION and (model == "xattn_kc") == bool(suffix):
                record(f"{model}/{mode}/{site}/{seed}", "CHM/" + name, [float(ap), float(inst)])

    for model in MASKS:
        for site in list(SITES)[:3]:
            for suffix in ([f"_s{i}" for i in range(5)] if model == "yolo" else [""]):
                name = f"proto_{model}_{site}{suffix}.json"
                d = json.loads((p.PROTOCOL / name).read_text())
                record(f"{model}/{site}{suffix}", "PROTOCOL/" + name,
                       [d[k] for k in SEGMENTATION] + [d["n"]])
    if len(rows) != 281:
        raise ValueError(f"Expected 281 records, found {len(rows)}")
    return rows


def aggregate(rows, prefix, indices):
    return [op([rows[f"{prefix}/{i}"][index] for i in range(5)])
            for index in indices for op in (mean, pstdev)]


def tables(rows):
    detection = [(f"{site} · {name}", aggregate(rows, f"{fl}/{slug}", range(1, 10)))
                 for fl, site in SITES.items() for slug, (name, *_) in DETECTORS.items()]
    yield "Detection", "AP25 AP50 P R F1 Pinst Rinst Finst Fline".split(), detection

    fusion = [("YOLO11n RGB", sum((aggregate(rows, f"{fl}/yolo11n", [2, 8])
                                  for fl in ("A", "ACC")), []))]
    for key, (name, _) in FUSION.items():
        for mode in ("RGB+overlay", "RGB-only"):
            values = [x for fl in ("A100", "ACC")
                      for x in aggregate(rows, f"{key}/{mode}/{fl}", [1, 2])]
            fusion.append((f"{name} · {mode}", values))
    yield "CHM fusion", ["B AP50", "B Finst", "ACC AP50", "ACC Finst"], fusion

    masks = []
    for key, name in MASKS.items():
        suffix = "_s1" if key == "yolo" else ""
        masks.append((name, [x for fl in list(SITES)[:3] for x in rows[key+"/"+fl+suffix][1:4]]))
    yield "Segmentation", [f"{site} {metric}" for site in list(SITES.values())[:3]
                           for metric in SEGMENTATION], masks


def render(rows):
    reference = json.loads((EVIDENCE / "paper.json").read_text())
    report = ["# Comparison with CWD_WACV27.pdf", "",
              "Each mean and population standard deviation counts separately. Values are rounded to three decimals.",
              "", "| Table | Row | Statistic | Paper | Rebuilt |", "|---|---|---|---|---|"]
    for number, (title, headers, table) in enumerate(tables(rows), 1):
        paper = reference["abc"[number-1]]
        stride = 1 if number == 3 else 2
        if len(paper) != len(table):
            raise ValueError("Inconsistent number of rows")
        lines = [f"# Table {number} · {title}", "",
                 "Saved metrics. See [comparison](comparison.md) for differences from the paper.", "",
                 "| Model | " + " | ".join(headers) + " |", "|---" * (1 + len(headers)) + "|"]
        differences = total = 0
        for (label, data), expected in zip(table, paper):
            values = [f"{value:.3f}" for value in data]
            if len(values) != len(expected) or len(values) != stride*len(headers):
                raise ValueError(label)
            cells = [" ± ".join(values[j:j+stride]) for j in range(0, len(values), stride)]
            lines.append("| " + " | ".join([label] + cells) + " |")
            for j, (old, new) in enumerate(zip(expected, values)):
                total += 1
                if old != new:
                    stat = headers[j//stride] + ((" mean", " SD")[j%2] if stride == 2 else "")
                    report.append(f"| {number} | {label} | {stat} | {old} | {new} |")
                    differences += 1
        print(f"Table {number}   {total-differences}/{total} match the paper")
        yield f"table{number}.md", "\n".join(lines) + "\n"
    report += ["", "## Checks on run selection", ""]
    for key in ("old_subset", "deadtree_all"):
        m, sd = aggregate(rows, f"{key}/lsknet", [9])
        n = sorted({rows[f"{key}/lsknet/{i}"][10] for i in range(5)})
        report.append(f"- LSKNet-S {key} ({n[0]} ground-truth boxes) gives Fline {m:.3f} ± {sd:.3f}.")
    ap = [rows[f"yolo/A_s{i}"][2] for i in range(5)]
    report.append("- YOLO11n-Seg Site B AP50 for seeds 0–4 is " + ", ".join(f"{x:.4f}" for x in ap)
                  + ". Table 3 uses seed 1 on all three sites.")
    report += ["", "See [reproduction notes](../../docs/reproduction.md) for protocol limitations."]
    yield "comparison.md", "\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="compare all observations with original files")
    parser.add_argument("--check", action="store_true", help="fail on stale output without writing")
    args = parser.parse_args()
    rows = json.loads(SNAPSHOT.read_text())
    if args.live:
        live = read_archive()
        changed = [k for k in rows.keys() | live.keys() if live.get(k) != rows.get(k)]
        if changed:
            raise SystemExit(f"Archive changed for {len(changed)} records, including {sorted(changed)[:5]}")
        print(f"All {len(live)} archived observations match the snapshot")
    for name, content in render(rows):
        file = p.RESULTS / "tables" / name
        if args.check:
            if not file.exists() or file.read_text() != content:
                raise SystemExit(f"Stale output {file}")
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content)
