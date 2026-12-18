"""Small CPU checks that require only the Python standard library."""
from collections import Counter
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from configs import paths
from configs.models import DETECTORS
from data_preparation import dataset
from data_preparation.dataset import coco_annotation, normalized
from scripts import tables
from training import recipes


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(tables.SNAPSHOT.read_text())

    def test_paper_order_and_shape(self):
        groups = list(tables.tables(self.rows))
        self.assertEqual([len(g[2]) for g in groups], [32, 9, 8])
        self.assertEqual(sum(len(row) for _, _, group in groups for _, row in group), 720)

    def test_missing_run_fails(self):
        del self.rows["ncsliced/o2/3"]
        with self.assertRaises(KeyError):
            list(tables.tables(self.rows))

    def test_full_deadtrees_population(self):
        full = tables.aggregate(self.rows, "deadtree_all/lsknet", [9])
        subset = tables.aggregate(self.rows, "old_subset/lsknet", [9])
        self.assertEqual([round(x, 3) for x in full], [0.913, 0.002])
        self.assertEqual([round(x, 3) for x in subset], [0.898, 0.004])

    def test_archived_mask_selection(self):
        row = list(tables.tables(self.rows))[2][2][5][1]
        for i, site in enumerate(("A", "ACC", "deadtree_all")):
            self.assertEqual(row[3*i:3*i+3], self.rows[f"yolo/{site}_s1"][1:4])


class DatasetTests(unittest.TestCase):
    def test_published_index(self):
        index = dataset.read_public_index()
        self.assertEqual(len(index), 714)
        self.assertEqual(sum(int(row["obb_boxes"]) for row in index.values()), 10399)
        self.assertEqual(sum(int(row["grouped_masks"]) for row in index.values()), 9912)

    def test_woodfin_layouts(self):
        paths.WORK.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=paths.WORK) as directory, patch.object(
                paths, "TILES", Path(directory)):
            for train, test in (("A", "B"), ("C", "A")):
                with self.subTest(train=train, test=test):
                    (paths.TILES / train).mkdir(exist_ok=True)
                    (paths.TILES / test).mkdir(exist_ok=True)
                    self.assertEqual(paths.site_dir("A"), paths.TILES / train)
                    self.assertEqual(paths.site_dir("B"), paths.TILES / test)
                    index = dataset.read_index()
                    counts = Counter()
                    for name, row in index.items():
                        if row["site"].startswith("Woodfin"):
                            folder = row["internal_folder"]
                            counts[row["site"], folder, row["split"]] += 1
                            self.assertEqual(name, row["image"])
                            self.assertEqual(Path(name).parent, Path(folder, "tiles"))
                            self.assertEqual(Path(row["annotation"]), Path(name).with_suffix(".json"))
                    self.assertEqual(counts, {("Woodfin A", train, "train"): 238,
                                              ("Woodfin A", train, "val"): 40,
                                              ("Woodfin B", test, "test"): 259})
                    (paths.TILES / test).rmdir()
            (paths.TILES / "B").mkdir()
            with self.assertRaisesRegex(ValueError, "Mixed Woodfin"):
                dataset.read_index()

    def test_invalid_index(self):
        row = next(iter(dataset.read_public_index().values()))
        manifest = json.loads((paths.ASSETS / "manifests/tiles.json").read_text())
        for change, error in [({"split": "test"}, "split"), ({"image_sha256": "0" * 64}, "manifest"),
                              ({"image": "../sample.png"}, "Invalid"), ({"site": "NC"}, "Invalid")]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                dataset.validate_index([{**row, **change}], manifest)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            dataset.validate_index([row, row], manifest)

    def test_changed_image_or_missing_tile(self):
        name, row = next(iter(dataset.read_index().items()))
        paths.WORK.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=paths.WORK) as directory, patch.object(
                paths, "TILES", Path(directory)):
            image = paths.TILES / name
            site = row["internal_folder"]
            with self.assertRaisesRegex(ValueError, "missing or excluded"):
                list(dataset.indexed_tiles(site, {name: row}))
            image.parent.mkdir(parents=True)
            image.write_bytes(b"changed")
            image.with_suffix(".json").write_text('{"shapes": []}')
            empty = dict(row, obb_boxes="0", grouped_masks="0")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                list(dataset.indexed_tiles(site, {name: empty}, check_hashes=True))

    def test_multipart_annotation(self):
        square = [[0, 0], [1, 0], [1, 1], [0, 1]]
        result = coco_annotation([square, [[x+2, y] for x, y in square]], 2, 4)
        self.assertEqual(result["area"], 2)
        self.assertEqual(result["bbox"], [0, 0, 3, 1])
        self.assertEqual(len(result["segmentation"]), 2)

    def test_clipping(self):
        self.assertEqual(normalized([[-1, 1100], [512, 0]]),
                         ["0.000000", "1.000000", "0.500000", "0.000000"])


class RecipeTests(unittest.TestCase):
    def test_training_isolated(self):
        commands = []
        with patch.object(paths, "TRAIN", paths.WORK / "runs"):
            for name in recipes.MODELS:
                recipes.train(name, 0, lambda *args: commands.append(args), dry=True)
        self.assertEqual(len(commands), 17)
        for runtime, cmd, extra in commands:
            self.assertNotIn(str(paths.ARCHIVE), str(cmd))
            self.assertNotIn(str(paths.ARCHIVE), str(extra))
            if runtime in paths.DETECTOR_LIBS:
                self.assertEqual(cmd[0], paths.FRAMEWORKS / runtime / "tools/train.py")
        self.assertEqual(len(DETECTORS), 8)

    def test_overlay_selection(self):
        early = recipes.overlay_env("early_dsmdtm")
        gated = recipes.overlay_env("xattn_kc")
        self.assertEqual(early["BLANK_RGBONLY"], "1")
        self.assertEqual(gated["BLANK_RGBONLY"], "")
        self.assertEqual(gated["OV_TAG"], "_kcp020_posbias")
        for env in (early, gated):
            self.assertEqual(Path(env["A_OV"]), paths.site_dir("A") / "chm_overlays_pc")
        self.assertEqual(Path(early["B_OV"]), paths.site_dir("B") / "chm_overlays_dsmdtm")
        self.assertEqual(Path(gated["B_OV"]), paths.site_dir("B") / "chm_overlays")


if __name__ == "__main__":
    unittest.main()
