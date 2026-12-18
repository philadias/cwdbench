"""Transfer checks with tiny private fixtures. No external research files required."""
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from configs import paths
from data_preparation.sam_masks.predictor import load_predictor
from scripts import bundle, figures, verify


class TransferTests(unittest.TestCase):
    def setUp(self):
        paths.WORK.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=paths.WORK)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "source"
        self.source.write_bytes(b"input A")
        self.base = self.root / "assets/inputs"
        self.key = "dataset/test.bin"
        self.target = self.base / self.key

    def test_evaluation_and_figure_weights_are_both_selected(self):
        expected = set()
        for model in ("rtmdet", "of", "redet", "oriented_rcnn", "strip_rcnn", "lsknet"):
            metric = "dota_mAP" if model in ("rtmdet", "of") else "mAP"
            for seed in range(5):
                run = self.root / model / f"seed_{seed}"
                run.mkdir(parents=True)
                best = run / f"best_{metric}_epoch_54.pth"
                best.touch()
                expected.update([run / "epoch_72.pth", best])
        with (patch.object(paths, "DETECTION_WEIGHTS", self.root),
              patch.object(verify.dataset, "tiles", return_value=[])):
            selected = verify.paper_weights()
            self.assertEqual(selected.count(paths.SAM2), 1)
            self.assertIn(paths.input_path("notes/dataset_coverage_map_satellite_relabeled4.svg"),
                          verify.paper_assets())
            self.assertTrue(all(selected.count(file) == 1 for file in expected))
            best.unlink()
            with self.assertRaisesRegex(ValueError, "best validation checkpoint"):
                verify.paper_weights()

    def test_weight_root_and_bundled_mode(self):
        local = paths.ASSETS / "weights"
        for env, root in [({}, local), ({"CWD_WEIGHT_ROOT": str(self.root)}, self.root),
                          ({"CWD_WEIGHT_ROOT": str(self.root), "CWD_BUNDLE": "1"}, local)]:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(paths.__file__)
                for key, subdir in (("DETECTION_WEIGHTS", "detection"),
                                    ("SEGMENTATION_WEIGHTS", "segmentation"),
                                    ("FUSION_WEIGHTS", "chm_fusion"),
                                    ("WEIGHTS", "pretrained/yolo"),
                                    ("PRETRAINED", "pretrained/detectors")):
                    self.assertEqual(config[key], root / subdir)
                self.assertEqual(config["SAM2"], root / "pretrained/sam2/sam2_hiera_large.pt")
                self.assertEqual(config["DEADWOOD"], root / "pretrained/yolo/YOLOv8n_both.pt")

    def test_stage_and_check_weights_without_other_inputs(self):
        key = "detection/yolo11n/seed_0/best.pt"
        checkpoint = self.root / "external" / key
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        with (patch.object(paths, "ASSETS", self.base.parent),
              patch.object(paths, "BUNDLED", False),
              patch.object(paths, "WEIGHT_ROOT", self.root / "external"),
              patch.object(verify, "paper_weights", return_value=[checkpoint]),
              patch.object(verify, "paper_assets", side_effect=AssertionError)):
            bundle.main(["stage", "weights", "--copy"])
            target = self.base.parent / "weights" / key
            self.assertEqual(target.read_bytes(), checkpoint.read_bytes())
            self.assertFalse(self.base.exists())
            bundle.main(["check", "weights", "--local"])
            target.write_bytes(b"modified!!")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                bundle.main(["check", "weights", "--local"])

    def test_benchmark_runs_use_local_inputs_unless_explicitly_overridden(self):
        local = paths.ASSETS / "inputs/final_codebase"
        external = self.root / "original"
        for env, expected in (
            ({}, local),
            ({"CWD_ARCHIVE": str(external)}, external),
            ({"CWD_ARCHIVE": str(external), "CWD_BUNDLE": "1"}, local),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(paths.__file__)
                self.assertEqual(config["RUNS"], expected / "runs")
                self.assertEqual(config["ARCHIVE_MODELS"], expected / "models")
                self.assertEqual(config["input_path"]("final_codebase/datasets"), expected / "datasets")

    def test_tile_location(self):
        local = paths.ASSETS / "inputs/tiles"
        for env, expected in [({}, local), ({"CWD_TILES": str(self.root)}, self.root),
                              ({"CWD_TILES": str(self.root), "CWD_BUNDLE": "1"}, local)]:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(runpy.run_path(paths.__file__)["TILES"], expected)

    def test_tile_destinations_use_the_target_layout(self):
        root = self.base / "tiles"
        with patch.object(paths, "TILES", self.root / "source_tiles"):
            (paths.TILES / "C").mkdir(parents=True)
            for key in ("A/tiles/example.png", "B/chm_overlays/example.png"):
                self.assertEqual(bundle.destination(self.base, "tiles/" + key), root / key)
            (root / "C").mkdir(parents=True)
            self.assertEqual(bundle.destination(self.base, "tiles/A/tiles/example.png"),
                             root / "C/tiles/example.png")
            self.assertEqual(bundle.destination(self.base, "tiles/B/chm_overlays/example.png"),
                             root / "A/chm_overlays/example.png")

    def test_woodfin_sam_cache(self):
        archive = self.root / "sam_preds"
        archive.mkdir()
        with patch.object(paths, "C2A", self.root), patch.object(paths, "SAM", archive):
            (archive / "sam_A_logness.pkl").touch()
            self.assertEqual(paths.sam_prediction("B", "logness"), archive / "sam_A_logness.pkl")
            (archive / "sam_B_logness.pkl").touch()
            self.assertEqual(paths.sam_prediction("B", "logness"), archive / "sam_B_logness.pkl")
        with patch.object(paths, "SAM", self.root):
            self.assertEqual(paths.sam_prediction("B", "logness"), self.root / "sam_B_logness.pkl")

    def test_published_inventory(self):
        self.assertEqual({name: count for name, count, size in bundle.inventory() if size > 0},
                         dict(evidence=797, tiles=1538, overlays=1268, weights=116,
                              predictions=52, sources=536, geography=5, references=1308))

    def test_chm_sources_and_overlays_use_the_same_bundle_by_default(self):
        local = paths.ASSETS / "inputs/chm_fusion"
        external = self.root / "external"
        overlay = self.root / "weights"
        (self.root / "chm_fusion").mkdir()
        overrides = {"CWD_CHM": str(external), "CWD_OVERLAY": str(overlay)}
        for env, source, weights in (
            ({}, local, local / "runs/overlay"),
            ({"CWD_CHM": str(external)}, external, external / "runs/overlay"),
            (overrides, external, overlay),
            ({**overrides, "CWD_BUNDLE": "1"}, local, local / "runs/overlay"),
        ):
            env = {"CWD_WORKSPACE": str(self.root), **env}
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(paths.__file__)
                self.assertEqual(config["CHM"], source)
                self.assertEqual(config["OVERLAY"], weights)
                self.assertEqual(config["input_path"]("chm_fusion/data/x.npy"), source / "data/x.npy")

    def test_verified_data_uses_the_local_snapshot_and_supports_overrides(self):
        local = paths.ASSETS / "inputs/dataset/all_verified_data"
        external = self.root / "external"
        index = "ortho_tiles_4096_labelled/tiles_index.csv"
        for env, source in (
            ({}, local),
            ({"CWD_VERIFIED_DATA": str(external)}, external),
            ({"CWD_VERIFIED_DATA": str(external), "CWD_BUNDLE": "1"}, local),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(paths.__file__)
                self.assertEqual(config["VERIFIED_DATA"], source)
                self.assertEqual(config["input_path"]("dataset/all_verified_data/" + index),
                                 source / index)

    def test_archived_notes_and_lidar_use_local_paper_files(self):
        archive = self.root / "research_archive"
        archive.mkdir()
        (archive / "locations.csv").write_text(
            "previous_path,current_path\n"
            "notes,research_archive/records/notes\n"
            "KC_v2,research_archive/field_data/KC_v2\n")
        with (patch.object(paths, "WS", self.root), patch.object(paths, "BUNDLED", False),
              patch.object(paths, "ASSETS", self.base.parent)):
            for folder, section, filename in (
                ("notes", "records", "dataset_coverage_map_satellite_relabeled4.svg"),
                ("KC_v2", "field_data", "ACC_chm_3m_drone_p2r_5cm_filled.tif"),
            ):
                key = Path(folder) / filename
                self.assertEqual(paths.input_path(key), archive / section / key)
                (self.base / folder).mkdir(parents=True)
                (self.base / key).touch()
                self.assertEqual(paths.input_path(key), self.base / key)
                self.assertEqual(paths.input_path(folder), archive / section / folder)

    def test_detector_frameworks_and_pretrained_weights_are_independent(self):
        workspace = {"CWD_WORKSPACE": str(self.root)}
        custom = {"CWD_FRAMEWORKS": str(self.root / "code"),
                  "CWD_PRETRAINED": str(self.root / "weights")}
        local = paths.ASSETS / "weights/pretrained/detectors"
        for env, frameworks, weights in (
            ({}, self.root / "frameworks", local),
            (custom, self.root / "code", self.root / "weights"),
            ({**custom, "CWD_BUNDLE": "1"}, self.root / "code", local),
        ):
            with self.subTest(env=env), patch.dict(os.environ, {**workspace, **env}, clear=True):
                config = runpy.run_path(paths.__file__)
                self.assertEqual(config["DETECTOR_LIBS"], {
                    "striprcnn": (frameworks / "striprcnn",),
                    "ai4rs": (frameworks / "ai4rs",),
                    "mmyolo": (frameworks / "mmyolo", frameworks / "mmrotate1x"),
                })
                self.assertEqual(config["PRETRAINED"], weights)
                self.assertEqual(config["input_path"]("striprcnn_setup/pretrained/stripnet_s.pth.tar"),
                                 weights / "stripnet_s.pth.tar")

    def test_phase_two_weights_respect_live_overrides(self):
        local = paths.ASSETS / "weights/pretrained/yolo"
        external = self.root / "weights"
        for env, expected in (
            ({}, local),
            ({"CWD_WEIGHTS": str(external)}, external),
            ({"CWD_WEIGHTS": str(external), "CWD_BUNDLE": "1"}, local),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(paths.__file__)
                self.assertEqual(config["WEIGHTS"], expected)
                for name in ("yolo11n-obb.pt", "yolo11n-seg.pt"):
                    self.assertEqual(config["input_path"]("phase_2/weights/" + name),
                                     expected / name)

    def test_segmentation_inputs_use_local_copies_and_respect_live_overrides(self):
        keys = {
            "C2A": "cwd_experiments/c2a",
            "SAM": "cwd_experiments/c2a/sam_preds",
            "SAM2": paths.SAM2_RELATIVE,
            "DEADWOOD": paths.DEADWOOD_RELATIVE,
        }
        local = {name: paths.ASSETS / "inputs" / key for name, key in keys.items()}
        local["SAM2"] = paths.ASSETS / "weights/pretrained/sam2/sam2_hiera_large.pt"
        local["DEADWOOD"] = paths.ASSETS / "weights/pretrained/yolo/YOLOv8n_both.pt"
        external = {name: self.root / name for name in keys}
        overrides = {"CWD_" + name: str(path) for name, path in external.items()}
        for env, expected in (
            ({}, local),
            (overrides, external),
            ({"CWD_C2A": str(external["C2A"])},
             {**local, "C2A": external["C2A"], "SAM": external["C2A"] / "sam_preds"}),
            ({**overrides, "CWD_BUNDLE": "1"}, local),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(paths.__file__)
                for name, key in keys.items():
                    self.assertEqual(config[name], expected[name])
                    self.assertEqual(config["input_path"](key), expected[name])
                self.assertEqual(config["input_path"](keys["SAM"] + "/sam_A_argmax.pkl"),
                                 expected["SAM"] / "sam_A_argmax.pkl")

    def test_archive_locations_preserve_original_and_bundled_layouts(self):
        archive = self.root / "research_archive"
        archive.mkdir()
        (archive / "locations.csv").write_text(
            "previous_path,current_path\n"
            "chm_tiles,research_archive/field_data/chm_tiles\n"
            "dataset,research_archive/field_data/dataset\n")
        (self.root / "dataset").mkdir()
        with (patch.object(paths, "WS", self.root), patch.object(paths, "BUNDLED", False)):
            self.assertEqual(paths.input_path("chm_tiles/x.tif"), archive / "field_data/chm_tiles/x.tif")
            self.assertEqual(paths.input_path("dataset/y.png"), self.root / "dataset/y.png")
            with self.assertRaises(ValueError):
                paths.input_path("../other")
        with (patch.object(paths, "BUNDLED", True), patch.object(paths, "INPUT", self.base),
              patch.object(paths, "archive_locations", side_effect=AssertionError)):
            self.assertEqual(paths.input_path("chm_tiles/x.tif"), self.base / "chm_tiles/x.tif")

    def test_archive_index_rejects_paths_outside_archive(self):
        archive = self.root / "research_archive"
        archive.mkdir()
        (archive / "locations.csv").write_text(
            "previous_path,current_path\nchm_tiles,research_archive/../other\n")
        with self.assertRaisesRegex(ValueError, "Invalid archive mapping"):
            paths.archive_locations(self.root)

    def test_sam2_offline_loading_and_explicit_model(self):
        predictor, builder = Mock(), Mock()
        modules = {"sam2.sam2_image_predictor": predictor, "sam2.build_sam": builder}
        with (patch.dict(sys.modules, modules), patch.object(paths, "SAM2", self.source),
              patch.object(paths, "BUNDLED", True)):
            load_predictor("cpu")
            builder.build_sam2.assert_called_once_with(
                "configs/sam2/sam2_hiera_l.yaml", str(self.source), device="cpu")
            predictor.SAM2ImagePredictor.assert_called_once_with(builder.build_sam2.return_value)
            self.source.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing bundled SAM2"):
                load_predictor("cpu")
            predictor.SAM2ImagePredictor.from_pretrained.assert_not_called()
            load_predictor("cpu", "custom/model")
            predictor.SAM2ImagePredictor.from_pretrained.assert_called_once_with(
                "custom/model", device="cpu")

    def test_archived_panels_use_the_original_names_and_directories(self):
        with (patch.object(paths, "ANALYSIS", self.root / "analysis"),
              patch.object(paths, "CHM", self.root / "chm")):
            panels = set(figures.reference_panels())
            analysis = paths.ANALYSIS / "figs"
            self.assertEqual(len(panels), 19)
            self.assertIn(analysis / "f1_size_aspect_A.png", panels)
            self.assertEqual(figures.reference("metricviews_seg_B.png"),
                             analysis / "detector_examples/metricviews_seg_A.png")
            self.assertEqual(figures.reference("f1_size_aspect_main_B.png"),
                             analysis / "f1_size_aspect_A.png")
            self.assertNotIn(figures.reference("f1_size_aspect_full_A.png"), panels)
            self.assertIn(analysis / "detector_examples/metricviews_seg_ACC.png", panels)
            self.assertIn(paths.CHM / "final_cA/overlay/figs/chm_helps_acc.png", panels)

    def test_link_then_copy_then_detach(self):
        with (patch.object(paths, "ASSETS", self.base.parent),
              patch.object(paths, "BUNDLED", False),
              patch.object(bundle, "catalog", return_value={"tiles": {self.key: self.source}})):
            bundle.main(["stage", "tiles"], dry=True)
            self.assertFalse(self.base.exists())
            bundle.main(["stage", "tiles"])
            self.assertTrue(self.target.samefile(self.source))
            self.assertFalse(Path(self.target.readlink()).is_absolute())
            with self.assertRaisesRegex(ValueError, "Still linked"):
                bundle.main(["check", "tiles", "--local"])
            bundle.main(["stage", "tiles", "--copy"])
            bundle.main(["stage", "tiles"])  # a rerun must preserve a full copy
            self.assertFalse(self.target.is_symlink())
            self.source.unlink()
            bundle.main(["check", "tiles", "--local"])
            self.target.write_bytes(b"input B")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                bundle.main(["check", "tiles"])

    def test_restore_copy_from_published_manifest(self):
        with (patch.object(paths, "ASSETS", self.base.parent),
              patch.object(paths, "BUNDLED", False),
              patch.object(bundle, "catalog", return_value={"tiles": {self.key: self.source}})):
            bundle.main(["stage", "tiles", "--copy"])
            self.target.unlink()
            self.source.write_bytes(b"input B")
            with self.assertRaisesRegex(ValueError, "differs from published"):
                bundle.main(["stage", "tiles", "--copy"])
            self.assertFalse(self.target.exists())
            self.source.write_bytes(b"input A")
            bundle.main(["stage", "tiles", "--copy"])
            bundle.main(["check", "tiles", "--local"])

    def test_legacy_path_cannot_rebaseline_modified_input(self):
        with (patch.object(paths, "ASSETS", self.base.parent),
              patch.object(paths, "BUNDLED", False),
              patch.object(bundle, "catalog", return_value={"tiles": {self.key: self.source}})):
            bundle.main(["stage", "tiles", "--copy"])
            manifest = self.base.parent / "manifests/tiles.json"
            original = manifest.read_bytes()
            self.source.unlink()
            self.source.symlink_to(self.target)
            bundle.main(["stage", "tiles"])
            self.source.write_bytes(b"input B")
            with self.assertRaisesRegex(ValueError, "Local snapshot changed"):
                bundle.main(["stage", "tiles", "--copy"])
            self.assertEqual(manifest.read_bytes(), original)

    def test_conflicts_are_never_overwritten(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"input B")
        with self.assertRaisesRegex(ValueError, "Conflicting file"):
            bundle.stage(self.source, self.target, True)
        self.assertEqual(self.target.read_bytes(), b"input B")
        link = self.base / "alternate"
        link.symlink_to(self.target)
        with self.assertRaisesRegex(ValueError, "Conflicting link"):
            bundle.stage(self.source, link, True)
        self.assertTrue(link.is_symlink())

    def test_escape_and_redirected_parent(self):
        self.base.mkdir(parents=True)
        (self.base / "redirect").symlink_to(self.root, target_is_directory=True)
        for name in ("../source", str(self.source), "redirect/source"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bundle.destination(self.base, name)

    def test_edited_source_is_detected(self):
        record = bundle.stage(self.source, self.target, False)
        self.source.write_bytes(b"changed contents")
        with self.assertRaises(ValueError):
            bundle.check(self.base, {self.key: record})

    def test_partial_copy_keeps_original_link(self):
        bundle.stage(self.source, self.target, False)
        with patch.object(bundle.shutil, "copyfile", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                bundle.stage(self.source, self.target, True)
        self.assertTrue(self.target.samefile(self.source))
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])


if __name__ == "__main__":
    unittest.main()
