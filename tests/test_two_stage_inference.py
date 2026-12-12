import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from webapp.services.face_detector import FaceRegion, RoiRatio, face_region
from webapp.services.head_detector import head_region
from webapp.services.infer_engine import InferEngine, InferParams, new_vote_state


class TwoStageInferenceTests(unittest.TestCase):
    def test_face_roi_scales_with_box_and_clips_to_frame(self):
        # 四边统一 0.2 倍：2 宽 20、高 30 的框各扩 4/6 像素，左上被画面裁到 0
        region = face_region((2, 3, 22, 33), track_id=7, width=40, height=40, ratio=RoiRatio.uniform(0.2))
        self.assertEqual(region, FaceRegion((2, 3, 22, 33), (0, 0, 26, 39), 7))
        # 比例 0 时 2×2 小框 ROI 不足 4 像素，应判无效
        self.assertIsNone(face_region((0, 0, 2, 2), track_id=None, width=40, height=40, ratio=RoiRatio.uniform(0)))

    def test_head_roi_scales_with_box_and_clips_to_frame(self):
        # 头部框与人脸框同口径，四边统一 0.2 倍 → ROI (0,0,26,39)
        region = head_region((2, 3, 22, 33), track_id=7, width=40, height=40, ratio=RoiRatio.uniform(0.2))
        self.assertEqual(region, FaceRegion((2, 3, 22, 33), (0, 0, 26, 39), 7))
        # 退化框（x2<=x1）无论比例多少都应判无效
        self.assertIsNone(head_region((5, 5, 5, 5), track_id=None, width=40, height=40, ratio=RoiRatio.uniform(0.2)))

    def test_head_roi_ratio_is_relative_and_can_bias_downward(self):
        # 低头场景：上面收 0.25×高（负值向内）、下面放 0.75×高、左右各扩 0.1×宽
        ratio = RoiRatio(top=-0.25, bottom=0.75, left=0.1, right=0.1)
        region = head_region((10, 10, 30, 30), track_id=None, width=60, height=60, ratio=ratio)
        # x: 10-2=8, 30+2=32；y: 10-(-5)=15, 30+15=45
        self.assertEqual(region.crop, (8, 15, 32, 45))
        # 大框同样比例得到成比例放大的 ROI（左右各 4、上收 10、下放 30），证明随尺度自动缩放
        big = head_region((10, 10, 50, 50), track_id=None, width=90, height=90, ratio=ratio)
        self.assertEqual(big.crop, (6, 20, 54, 80))
        # ROI 被收得过小时退回原始检测框，不能把整颗头裁没
        tight = face_region((10, 10, 30, 30), track_id=None, width=60, height=60,
                            ratio=RoiRatio.uniform(-0.5))
        self.assertEqual(tight.crop, (10, 10, 30, 30))

    def test_infer_params_validates_detector_kind(self):
        head = InferParams(weights_path="cig.pt", detector_kind="head", head_weights_path="h.pt")
        head.validate()  # head 模式参数齐全应通过
        missing = InferParams(weights_path="cig.pt", detector_kind="head")
        with self.assertRaises(ValueError):
            missing.validate()  # head 模式缺权重应报错
        bad = InferParams(weights_path="cig.pt", detector_kind="body")
        with self.assertRaises(ValueError):
            bad.validate()  # 非法 kind 应报错

    def test_infer_params_validates_roi_ratio(self):
        ok_kwargs = dict(weights_path="cig.pt", detector_kind="head", head_weights_path="h.pt")
        InferParams(roi_top=-1.0, roi_bottom=2.0, roi_left=0, roi_right=0.2, **ok_kwargs).validate()
        with self.assertRaises(ValueError):
            InferParams(roi_top=-1.01, **ok_kwargs).validate()
        with self.assertRaises(ValueError):
            InferParams(roi_bottom=2.01, **ok_kwargs).validate()
        with self.assertRaises(ValueError):
            InferParams(roi_left="0.2", **ok_kwargs).validate()

    def test_infer_params_validates_stage1_imgsz(self):
        ok_kwargs = dict(weights_path="cig.pt", detector_kind="head", head_weights_path="h.pt")
        InferParams(stage1_imgsz=320, **ok_kwargs).validate()   # 合法 32 倍数应通过
        InferParams(stage1_imgsz=1280, **ok_kwargs).validate()
        with self.assertRaises(ValueError):
            InferParams(stage1_imgsz=100, **ok_kwargs).validate()   # 非 32 倍数
        with self.assertRaises(ValueError):
            InferParams(stage1_imgsz=16, **ok_kwargs).validate()    # 低于下界
        with self.assertRaises(ValueError):
            InferParams(stage1_imgsz=2048, **ok_kwargs).validate()  # 高于上界

    def test_no_face_skips_cigarette_model_and_clears_votes(self):
        engine = self.make_engine([])
        state = new_vote_state(engine.params)
        state.update([(7, True)])
        state.update([(7, True)])
        frame = np.zeros((100, 120, 3), dtype=np.uint8)

        _, info = engine.process_frame(frame, state, draw=False)
        self.assertEqual(info["face_count"], 0)
        self.assertEqual(info["cig_count"], 0)
        self.assertEqual(info["boxes"], [])
        self.assertFalse(info["is_alarm"])
        self.assertEqual(state.histories, {})
        engine.model.predict.assert_not_called()

    def test_overlapping_crops_map_to_frame_and_deduplicate_cigarettes(self):
        engine = self.make_engine([
            FaceRegion((20, 12, 55, 32), (10, 10, 70, 60), 7),
            FaceRegion((35, 13, 62, 36), (30, 20, 100, 75), 9),
        ])
        first = SimpleNamespace(boxes=[SimpleNamespace(xyxy=np.array([[30, 25, 43, 34]]), conf=[0.91])])
        second = SimpleNamespace(boxes=[SimpleNamespace(xyxy=np.array([[14, 15, 27, 24]]), conf=[0.88])])
        # 整帧所有 ROI 合并成一次 predict：每帧返回一批 Results，顺序与 crops 一致
        engine.model.predict.side_effect = [[first, second], [first, second]]
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        state = new_vote_state(engine.params)
        _, info = engine.process_frame(frame, state, draw=False)

        self.assertEqual(info["face_count"], 2)
        self.assertEqual(info["boxes"], [{"xyxy": [40, 35, 53, 44], "conf": 0.91, "cls_name": "cig"}])
        batches = [call.args[0] for call in engine.model.predict.call_args_list]
        self.assertEqual(len(batches), 1)  # 整帧两个 ROI 只调一次 predict
        self.assertEqual([[crop.shape[:2] for crop in batch] for batch in batches],
                         [[(50, 60), (55, 70)]])
        self.assertTrue(np.all(batches[0][0][0, 0] == 180))
        self.assertFalse(frame.any())
        self.assertEqual(info["vote_sum"], 1)
        self.assertTrue(info["is_alarm"])  # 有烟即报：第一帧就报警，不再等投票攒够
        self.assertEqual(info["alarm_persons"], 2)
        _, second_frame = engine.process_frame(frame, state, draw=False)
        self.assertTrue(second_frame["is_alarm"])
        self.assertEqual(second_frame["alarm_persons"], 2)

    def test_vote_counts_keep_per_person_and_alarm_uses_current_frame(self):
        # 投票只累计画面票数；报警看当前帧原始 has_cig，有烟即报（哪怕投票未过阈值）
        state = new_vote_state(InferParams(use_vote=True, vote_window=4, vote_threshold=2))
        # 第1帧：ID7 当前有烟→立即报警，但票数1<2→投票未确认
        self.assertEqual(state.update([(7, True), (9, False)]),
                         [(1, True, False), (0, False, False)])
        # 第2帧：ID7 当帧无烟但在 hold 保持期内仍报警；ID9 当帧有烟立即报警
        self.assertEqual(state.update([(7, False), (9, True)]),
                         [(1, True, False), (1, True, False)])
        # 第3帧：ID9 累计2票确认；无跟踪 ID 不进历史、当帧有烟即报
        self.assertEqual(state.update([(9, True), (None, True), (None, True)]),
                         [(2, True, True), (1, True, True), (1, True, True)])
        self.assertEqual(set(state.histories), {9})  # ID7 已离开，历史被清理

    def test_vote_disabled_matches_current_frame_only(self):
        # 关闭投票且 hold=0：当前帧有烟即报，下一帧无烟立即退出
        state = new_vote_state(InferParams(alarm_hold_frames=0))
        self.assertEqual(state.update([(7, True), (9, False)]),
                         [(1, True, True), (0, False, False)])
        state.frame_index += 1
        self.assertEqual(state.update([(7, False)]), [(0, False, False)])

    def test_alarm_hold_keeps_red_box_during_short_miss(self):
        # hold=3：第1帧报警，随后漏检在保持期内仍判报警，超过保持帧数才退出
        state = new_vote_state(InferParams(alarm_hold_frames=3))
        self.assertEqual(state.update([(7, True)]), [(1, True, True)])
        for expected in ((0, True, False), (0, True, False), (0, True, False)):
            state.frame_index += 1
            self.assertEqual(state.update([(7, False)]), [expected])
        state.frame_index += 1
        self.assertEqual(state.update([(7, False)]), [(0, False, False)])  # 第5帧差 4>3，退出

    def test_alarm_hold_zero_disables_holding(self):
        state = new_vote_state(InferParams(alarm_hold_frames=0))
        self.assertEqual(state.update([(7, True)]), [(1, True, True)])
        state.frame_index += 1
        self.assertEqual(state.update([(7, False)]), [(0, False, False)])  # 立即退出，不保持

    def test_alarm_hold_ignores_unassigned_detection(self):
        # 无跟踪 ID 不跨帧保持，当帧有烟即报、下一帧立即退出
        state = new_vote_state(InferParams(alarm_hold_frames=5))
        self.assertEqual(state.update([(None, True)]), [(1, True, True)])
        state.frame_index += 1
        self.assertEqual(state.update([(None, False)]), [(0, False, False)])

    @staticmethod
    def make_engine(faces):
        engine = InferEngine.__new__(InferEngine)
        engine.params = InferParams(use_vote=True, vote_window=4, vote_threshold=2)
        engine.device = "cpu"
        engine.face_detector = Mock()
        engine.face_detector.detect.return_value = faces
        engine.model = Mock()
        return engine
