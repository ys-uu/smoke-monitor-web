import tempfile
import unittest
from pathlib import Path
from unittest import mock

from webapp.api import ApiError
from webapp.services.video_transcoder import (
    _scale_filter,
    transcode_if_needed,
)


class ScaleFilterTests(unittest.TestCase):
    def test_contains_target_and_auto_even(self):
        result = _scale_filter(1280)
        self.assertTrue(result.startswith("scale="))
        self.assertIn("1280", result)
        self.assertIn("-2", result)  # 另一边自动取偶数，保持宽高比


class TranscodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.video = self.folder / "video.mp4"
        self.video.write_bytes(b"original")
        self.config = {"FFMPEG_PATH": "ffmpeg"}

    def tearDown(self):
        self.tmp.cleanup()

    def _patch_probe(self, width, height):
        # transcode_if_needed 内部从 source_resolver 导入 probe_video，patch 该模块属性即可
        return mock.patch(
            "webapp.services.source_resolver.probe_video",
            return_value={"width": width, "height": height},
        )

    def test_small_video_not_transcoded(self):
        with self._patch_probe(720, 1280):
            changed = transcode_if_needed(self.video, 1280, self.config)
        self.assertFalse(changed)
        self.assertEqual(self.video.read_bytes(), b"original")  # 原样保留

    def test_large_video_transcoded_and_replaced(self):
        def fake_run(command, capture_output, timeout):
            Path(command[-1]).write_bytes(b"transcoded")  # 模拟 ffmpeg 写出临时文件
            return mock.Mock(returncode=0)

        with self._patch_probe(2156, 3840), mock.patch(
            "webapp.services.video_transcoder.subprocess.run", side_effect=fake_run
        ) as run_mock:
            changed = transcode_if_needed(self.video, 1280, self.config)
        self.assertTrue(changed)
        self.assertEqual(self.video.read_bytes(), b"transcoded")  # 原文件已被替换
        run_mock.assert_called_once()

    def test_missing_ffmpeg_returns_actionable_error(self):
        with self._patch_probe(1920, 1080), mock.patch(
            "webapp.services.video_transcoder.subprocess.run", side_effect=FileNotFoundError
        ):
            with self.assertRaisesRegex(ApiError, "FFmpeg") as error:
                transcode_if_needed(self.video, 1280, self.config)
        self.assertEqual(error.exception.status, 503)
        self.assertEqual(self.video.read_bytes(), b"original")

    def test_failure_keeps_original_and_cleans_tmp(self):
        with self._patch_probe(2156, 3840), mock.patch(
            "webapp.services.video_transcoder.subprocess.run",
            return_value=mock.Mock(returncode=1, stderr=b"boom"),
        ):
            with self.assertRaises(ApiError):
                transcode_if_needed(self.video, 1280, self.config)
        self.assertEqual(self.video.read_bytes(), b"original")  # 原文件保留
        self.assertFalse(list(self.folder.glob("*_transcoded.mp4")))  # 临时文件已清理


if __name__ == "__main__":
    unittest.main()
