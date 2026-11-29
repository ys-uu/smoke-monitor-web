import unittest
from types import SimpleNamespace

from webapp.services.event_recorder import EventRecorder

# 报警且带真实烟框的 info，最容易触发落库的场景
ALARM_INFO = {
    "is_alarm": True, "boxes": [{"xyxy": [1, 2, 3, 4], "conf": 0.9}],
    "frame_index": 5, "max_conf": 0.9, "vote_sum": 1, "vote_window": 1,
}


class EventRecorderSwitchTests(unittest.TestCase):
    def _recorder(self, save_record):
        source = SimpleNamespace(key="k", kind="sample", name="n")
        return EventRecorder(source, cooldown=10, heartbeat=True, save_record=save_record)

    def test_record_disabled_returns_none_without_db(self):
        # 纯观察模式：即使报警且有烟框也直接返回 None，不触碰数据库
        self.assertIsNone(self._recorder(False).observe(b"jpeg", ALARM_INFO, "m.pt", 1.0))

    def test_record_enabled_passes_gate(self):
        # 开启记录：不被总开关拦截，继续进入需要运行上下文的落库流程（无上下文会抛异常）
        with self.assertRaises(Exception):
            self._recorder(True).observe(b"jpeg", ALARM_INFO, "m.pt", 1.0)


if __name__ == "__main__":
    unittest.main()
