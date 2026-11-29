# -*- coding: utf-8 -*-
"""上传视频按需转码：用 ffmpeg 把高分辨率视频按长边压缩，降低解码/JPEG 开销。

规则：
- 仅当源长边 > 目标长边时才转码缩小；源更小或相等时原样保留，不上采样、不补黑边；
- 转码先写临时文件，成功后替换原文件，失败则清理临时文件并保留原文件。
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from ..api import ApiError


def _scale_filter(long_edge: int) -> str:
    """构造保持宽高比的 scale 滤镜：横屏把宽、竖屏把高设为目标，另一边 -2 自动取偶数。"""
    return (f"scale='if(gt(iw,ih),{long_edge},-2)':"
            f"'if(gt(iw,ih),-2,{long_edge})'")


def transcode_if_needed(path: Path, long_edge: int, config) -> bool:
    """按需转码，返回是否实际执行了转码。"""
    from .source_resolver import probe_video

    meta = probe_video(str(path))
    if max(meta["width"], meta["height"]) <= long_edge:
        return False  # 小视频不处理，避免无意义上采样

    tmp = path.with_name(f"{path.stem}_transcoded{path.suffix}")
    command = [
        config["FFMPEG_PATH"], "-y", "-i", str(path),
        "-vf", _scale_filter(long_edge),
        "-an",  # 监控视频不需要音轨，去掉以减小体积
        "-c:v", "libx264", "-crf", "23", "-preset", "medium",
        "-pix_fmt", "yuv420p",  # 通用像素格式，保证浏览器与 OpenCV 兼容
        str(tmp),
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=600)
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise ApiError("视频转码超时，请换用更短的视频") from exc
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        detail = result.stderr.decode("utf-8", "ignore")[-300:]
        raise ApiError(f"视频转码失败，已保留原文件：{detail}")
    try:
        path.unlink()
        tmp.replace(path)
    except OSError as exc:  # 替换失败不应丢数据
        raise ApiError("转码成功但替换原文件失败") from exc
    return True
