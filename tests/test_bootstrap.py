import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import bootstrap


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "测试 project"
        self.root.mkdir()

    @unittest.skipUnless(os.name == "nt", "Windows batch file")
    def test_shortcut_with_other_working_directory(self):
        shutil.copy(bootstrap.ROOT / "start.bat", self.root)
        (self.root / "utils").mkdir()
        (self.root / "utils/bootstrap.py").write_text(
            "import sys; print(sys.argv[1:]); sys.exit(7)", encoding="utf-8")
        env = dict(os.environ, SMOKE_PYTHON=sys.executable)
        result = subprocess.run(["cmd.exe", "/d", "/c", r"测试 project\start.bat",
                                 "--check", "--port", "8015"], env=env, cwd=self.root.parent,
                                capture_output=True, timeout=30)
        self.assertIn(b"['--check', '--port', '8015']", result.stdout, result.stderr)
        self.assertNotEqual(result.returncode, 0)

    def test_unusable_environment_is_preserved(self):
        env = self.root / ".venv"
        env.mkdir()
        (env / "keep.txt").write_text("original")
        args = bootstrap.build_parser().parse_args(["--new-venv"])
        with patch.object(bootstrap, "ROOT", self.root), patch.object(bootstrap, "VENV_DIR", env), \
                patch.object(bootstrap, "pick_python", return_value=(sys.executable, (3, 11, 0))), \
                patch.object(bootstrap, "run", return_value=subprocess.CompletedProcess([], 1)), \
                patch.object(bootstrap, "log"), self.assertRaises(SystemExit):
            bootstrap.ensure_interpreter(args)
        self.assertEqual(next(self.root.glob(".venv-backup-*/keep.txt")).read_text(), "original")

    def test_gpu_runtime_requires_working_cuda_ops_and_respects_cpu(self):
        exe = self.root / "gpu-runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        exe.parent.mkdir(parents=True)
        exe.touch()
        parser = bootstrap.build_parser()
        with patch.object(bootstrap, "VENV_DIR", self.root), \
                patch.object(bootstrap, "py_version", return_value=(3, 10, 0)), \
                patch.object(bootstrap, "missing_required", return_value=[]), \
                patch.object(bootstrap, "log"), patch.object(bootstrap, "run_text") as probe:
            self.assertIsNone(bootstrap.gpu_runtime(parser.parse_args(["--cuda", "off"])))
            probe.assert_not_called()
            probe.return_value = (1, "", "NMS unavailable")
            self.assertIsNone(bootstrap.gpu_runtime(parser.parse_args([])))
            probe.return_value = (0, "GPU", "")
            self.assertEqual(bootstrap.gpu_runtime(parser.parse_args([])), str(exe))

    def test_failed_docker_compose_does_not_wait_for_database(self):
        failed = subprocess.CompletedProcess([], 1)
        with patch.object(bootstrap, "docker_ready", return_value=True), \
                patch.object(bootstrap, "container_host_port", return_value=""), \
                patch.object(bootstrap, "run", return_value=failed), \
                patch.object(bootstrap, "log"), patch.object(bootstrap, "wait_for_database") as wait:
            self.assertIsNone(bootstrap.start_docker_mysql("docker", {}, sys.executable))
            wait.assert_not_called()
