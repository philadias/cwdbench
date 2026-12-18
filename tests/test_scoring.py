"""Scoring checks use the optional CPU packages. No benchmark data required."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from configs import paths

HAS_SCORING = all(find_spec(name) for name in ("cv2", "numpy", "scipy"))
if HAS_SCORING:
    import numpy as np
    from evaluation import run_masks, io
    from examples.export_masks import encode_mask, export
    from models.segmentation import seg_protocol as protocol
    from models.segmentation.mask_recovery import mask_ap


@unittest.skipUnless(HAS_SCORING, "Install environments/scoring.txt to run mask scoring checks")
class ScoringTests(unittest.TestCase):
    def setUp(self):
        paths.WORK.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=paths.WORK)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.file = self.root / "pred.json"
        self.shape = (30, 45)
        self.parts = [[3, 5, 8, 5, 8, 9, 3, 9], [12, 5, 18, 5, 18, 9, 12, 9]]
        self.instance = {"score": 0.7, "segmentation": self.parts}

    def test_multipart_polygon_and_empty_tile(self):
        mask, score = run_masks.decode_instance(self.instance, self.shape)
        self.assertEqual(score, 0.7)
        self.assertTrue(mask[6, 4] and mask[6, 16])
        self.assertFalse(mask[6, 10])
        self.file.write_text(json.dumps({"tile.png": [self.instance], "empty": []}))
        self.assertEqual(run_masks.read_predictions(self.file), {"tile": [self.instance], "empty": []})

    def test_mask_export_preserves_pixels_and_empty_tiles(self):
        masks = np.zeros((2, *self.shape), dtype=bool)
        masks[0, 0, 0] = masks[0, 3:6, 1:8] = True
        masks[1, -2:, -6:] = True
        np.savez(self.root / "logs.npz", masks=masks, scores=[0.9, 0.3])
        np.savez(self.root / "empty.npz", masks=masks[:0], scores=[])
        export(self.root, self.file)
        data = run_masks.read_predictions(self.file)
        self.assertEqual(data["empty"], [])
        self.assertEqual(encode_mask(masks[0])["counts"][0], 0)
        for instance, original in zip(data["logs"], masks):
            decoded, _ = run_masks.decode_instance(instance, self.shape)
            np.testing.assert_array_equal(original, decoded)

    def test_reject_bad_masks(self):
        for change in ({"score": -0.1}, {"score": float("nan")}, {"score": True},
                       {"segmentation": [[1, 2, 3]]}, {"segmentation": [[1, 2, 5, 5, 90, 2]]},
                       {"segmentation": {"size": [30, 45], "counts": [1, 2]}},
                       {"segmentation": {"size": [45, 30], "counts": [1350]}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run_masks.decode_instance({**self.instance, **change}, self.shape)

    def test_reject_duplicate_names(self):
        for raw in ('{"a": [], "a.png": []}', '{"a": [], "a": []}'):
            self.file.write_text(raw)
            for read in (run_masks.read_predictions, lambda f: io.load_pred_file(str(f))):
                with self.assertRaises(ValueError):
                    read(self.file)

    def test_validation_uses_only_held_out_tiles(self):
        rows = {name: dict(image=f"A/tiles/{name}.png", internal_folder="A", split=name)
                for name in ("train", "val")}
        with patch.object(run_masks, "read_public_index", return_value=rows), \
             patch.object(run_masks, "iter_gt", return_value=[("val", {}, self.shape)]) as labels:
            self.file.write_text(json.dumps({"train": [], "val": [self.instance]}))
            output = list(run_masks.tiles(self.file, "A"))
            self.assertEqual([item[0] for item in output], ["val"])
            self.assertEqual(labels.call_args.kwargs["stems"], {"val"})
            for data in ({"train": []}, {"val": [], "wrong_site": []}):
                self.file.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    list(run_masks.tiles(self.file, "A"))

    def test_rank_across_tiles_and_one_match_per_instance(self):
        good = np.ones(self.shape, bool)
        none = np.zeros(self.shape, bool)
        truth = {"empty": [], "one": [good], "two": [good]}
        pred = {"empty": [(good, 0.9)], "one": [(good, 0.8), (good, 0.7)],
                "two": [(none, 0.9), (good, 0.6)]}
        self.assertEqual(mask_ap(pred, truth, [0.25, 0.5]), {0.25: 0.5, 0.5: 0.5})
        self.assertEqual(mask_ap({"one": pred["one"]}, truth, [0.5]), {0.5: 0.5})

    def test_saved_masks_and_model_outputs_use_identical_scores(self):
        mask, _ = run_masks.decode_instance(self.instance, self.shape)
        poly = np.array([[1, 1], [20, 1], [20, 12], [1, 12]])
        labels = {"cwd": [{"mask": mask}], "obb": [{"poly": poly}]}
        gt = {"one": labels}
        predictions = {"one": [(np.ones(self.shape, bool), 0.1), (mask, 0.9)]}
        tiles = [("one", labels, predictions["one"])]
        cstar, _ = protocol.pick_cstar(gt, predictions, protocol.obbs_of(gt))
        self.assertGreater(cstar, 0.1)
        self.assertEqual(cstar, protocol.validation_threshold(tiles))
        report = protocol.score_tiles(tiles, cstar)
        self.assertEqual(report, protocol.six_metrics(gt, predictions, cstar))
        self.assertEqual(report["IoU_box"], 1.0)
        self.assertEqual(report["mAP50"], 1.0)
        self.assertEqual(protocol.score_tiles([("one", labels, [])], cstar)["IoU_box"], 0.0)
