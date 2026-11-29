from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import current_app

from ..extensions import db
from ..models import DetectionEvent


def snapshot_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not relative or not path.is_relative_to(root.resolve()) or path.suffix.lower() != ".jpg":
        raise ValueError("快照路径无效")
    return path


class EventRecorder:
    def __init__(self, source, cooldown, heartbeat, save_record):
        self.source = source
        self.cooldown = cooldown
        self.heartbeat = heartbeat
        # 是否保存违规记录：关闭=纯观察模式，不写数据库也不存快照；开启=记录与快照一起落库
        self.save_record = save_record
        self.recorded_in_alarm = False
        self.last_saved = float("-inf")
        self.retry_at = float("-inf")

    def observe(self, jpeg, info, model_name, video_time):
        if not self.save_record:
            return None  # 纯观察模式：只看视频检测效果，不产生任何记录
        if not info["is_alarm"]:
            self.recorded_in_alarm = False
            return None
        if not info["boxes"]:
            return None

        now = time.monotonic()
        if now < self.retry_at or now - self.last_saved < self.cooldown:
            return None
        if self.recorded_in_alarm and not self.heartbeat:
            return None

        timestamp = datetime.now()
        # 保存记录即带现场快照（记录与快照绑定，不再产生无快照记录）
        relative = f"{timestamp:%Y-%m-%d}/{uuid4().hex}.jpg"
        path = None
        reason = "heartbeat" if self.recorded_in_alarm else "alarm_start"
        try:
            if relative:
                path = snapshot_path(current_app.config["SNAPSHOT_DIR"], relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(jpeg)
            db.session.add(DetectionEvent(
                event_time=timestamp, source_id=self.source.key, source_type=self.source.kind,
                source_name=self.source.name, frame_index=info["frame_index"], video_time_sec=video_time,
                max_conf=info["max_conf"], vote_sum=info["vote_sum"], vote_window=info["vote_window"],
                model_name=model_name, snapshot_relpath=relative, bbox_json=json.dumps(info["boxes"]),
                reason=reason,
            ))
            db.session.commit()
        except Exception:
            self.retry_at = now + min(self.cooldown, 5.0)
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    current_app.logger.exception("清理未入库的快照失败")
            db.session.rollback()
            raise

        self.recorded_in_alarm = True
        self.last_saved = now
        return timestamp.strftime("%Y-%m-%d %H:%M:%S")
