"""Test installation paths without importing model packages."""
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import bench
from configs import paths


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        paths.WORK.mkdir(exist_ok=True)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=paths.WORK)))
        stack.enter_context(patch.object(paths, "WORK", self.root))
        stack.enter_context(patch.dict(os.environ, {}, clear=True))

    def test_local_environment_and_override(self):
        for name, env in bench.ENVIRONMENTS.items():
            with self.subTest(name=name):
                folder = self.root / "labelme-env" if name == "labelme" else self.root / "envs" / name
                local = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                local.parent.mkdir(parents=True)
                local.touch()
                self.assertEqual(paths.python(env), local)
                with patch.dict(os.environ, {"CWD_PY_" + env.upper(): sys.executable}):
                    self.assertEqual(paths.python(env), Path(sys.executable))

    def test_original_locations_still_work(self):
        self.assertEqual(paths.python("cu121"), paths.WS / "envs/cu121/bin/python")
        self.assertEqual(paths.python("tcd_env"), paths.SHARED / "envs/tcd_env/bin/python")
        self.assertEqual(paths.python("labelme"), Path(sys.executable))

    def test_scoring_falls_back_to_existing_yolo_setup(self):
        with patch.dict(os.environ, {"CWD_PY_CU121": sys.executable}):
            self.assertEqual(paths.python("scoring"), Path(sys.executable))

    def test_scoring_commands_choose_a_compatible_environment(self):
        for args, expected in [
                (["evaluate-masks", "--pred", "masks.json"], "scoring"),
                (["evaluate", "--pred", "boxes.json"], "scoring"),
                (["evaluate", "--pred", "model.pt"], "cu121"),
                (["evaluate", "--pred", "boxes.json", "--validation", "model.pt"], "cu121"),
                (["evaluate", "--pred", "model.pt", "--centerline", "mask"], "alserver_yolo")]:
            with self.subTest(args=args), patch.object(sys, "argv", ["bench.py", *args]), \
                 patch.object(paths, "python", return_value=Path(sys.executable)) as resolve, \
                 patch.object(bench.subprocess, "run") as run:
                run.return_value.returncode = 0
                bench.main()
                resolve.assert_called_once_with(expected)
                self.assertIn(str(Path(args[2]).resolve()), run.call_args.args[0])

    def test_check_uses_the_same_python_as_training(self):
        with patch.object(sys, "argv", ["bench.py", "check-env", "yolo"]), \
             patch.object(paths, "python", return_value=Path(sys.executable)) as resolve, \
             patch.object(bench.subprocess, "run") as run:
            run.return_value.returncode = 0
            bench.main()
        resolve.assert_called_once_with("cu121")
        self.assertEqual(run.call_args.args[0], [sys.executable, "-B", "-m", "tests.environment", "yolo"])
