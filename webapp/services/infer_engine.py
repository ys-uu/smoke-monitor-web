# -*- coding: utf-8 -*-
"""Web 推理引擎：检测人脸、在局部区域检测香烟，然后投票和编码 JPEG。"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from ..config import FACE_WEIGHTS
from .face_detector import FaceDetector, FaceRegion, RoiRatio, new_face_tracker
from .head_detector import HeadDetector
from .model_loader import load_yolo

# 首次加载 / CPU 路径时限制 CPU 线程，避免 torch 把笔记本核占满影响其他进程
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

CIG_LABEL = "cig"                    # 检测框标签（沿用 CLI 命名，模型为单类）
COLOR_BOX = (0, 165, 255)            # BGR 橙色检测框
COLOR_ROI = (180, 180, 180)          # BGR 灰色搜索区域
COLOR_FACE_NORMAL = (0, 255, 0)
COLOR_FACE_ALARM = (0, 0, 255)
COLOR_HUD_BG = (20, 20, 20)          # 顶部 HUD 深色背景
COLOR_HUD_TEXT = (235, 235, 235)     # HUD 浅灰字
COLOR_ALARM_BG = (0, 0, 200)         # ALARM 红底（BGR）
ALARM_BOX_WIDTH = 232                # ALARM 角标像素宽，与 CLI 相同
HUD_HEIGHT = 34                      # 顶部 HUD 高度
GLOBAL_NMS_IOU = 0.40
# 二阶段单次 predict 最多合并的 ROI 数：30 人教室也不会把整帧裁剪图一次性堆进显存
CIG_BATCH_LIMIT = 8


# ---------- 参数与运行状态 ----------

@dataclass
class InferParams:
    """一次会话的推理参数（由 M3 start 传入并做范围校验，运行中固定不变）。"""
    weights_path: str = ""    # .pt 绝对路径
    device: str = "auto"      # auto / 0（GPU）/ cpu
    # 二阶段推理尺寸：ROI 裁剪图本身只有百像素级，默认取训练尺寸 640；
    # 用 960 等于把 100×100 的图放大 9 倍去推理，算力全花在插值出来的像素上
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.70
    use_vote: bool = False
    vote_window: int = 1
    vote_threshold: int = 1
    face_weights_path: str = str(FACE_WEIGHTS)
    face_conf: float = 0.35
    # 第一阶段检测器类型：face=人脸（默认，向后兼容）/ head=整个头部（含侧脸、背面）
    detector_kind: str = "face"
    head_weights_path: str = ""   # detector_kind="head" 时使用的头部权重
    head_conf: float = 0.35
    # 第一阶段 ROI 四边相对头框的比例：左右乘头宽、上下乘头高；负值向内收。
    # 用比例而非像素，ROI 随人的远近一起缩放，可把焦点压到下巴/嘴前
    roi_top: float = 0.2
    roi_bottom: float = 0.2
    roi_left: float = 0.2
    roi_right: float = 0.2
    # 第一阶段推理尺寸（人脸/头部），前端下拉可调，默认 640
    stage1_imgsz: int = 640
    # 报警红框保持帧数：报警后短暂漏检仍保持红框，避免逐帧闪烁；0=关闭
    alarm_hold_frames: int = 12

    @property
    def roi_ratio(self) -> RoiRatio:
        return RoiRatio(self.roi_top, self.roi_bottom, self.roi_left, self.roi_right)

    def validate(self) -> None:
        if not (0.01 <= self.conf <= 1.0):
            raise ValueError("conf 应在 [0.01, 1.0] 范围")
        if not (0.0 < self.iou <= 1.0):
            raise ValueError("iou 应在 (0, 1.0] 范围")
        if self.imgsz < 32 or self.imgsz > 1920:
            raise ValueError("imgsz 应在 [32, 1920] 范围")
        if self.vote_window < 1 or self.vote_window > 120:
            raise ValueError("vote_window 应在 [1, 120] 范围")
        if not (1 <= self.vote_threshold <= self.vote_window):
            raise ValueError("vote_threshold 应在 [1, vote_window] 范围")
        if not self.weights_path:
            raise ValueError("weights_path 不能为空")
        if self.detector_kind not in ("face", "head"):
            raise ValueError("detector_kind 只能是 face 或 head")
        if self.detector_kind == "face":
            if not self.face_weights_path:
                raise ValueError("face_weights_path 不能为空")
            if not (0.01 <= self.face_conf <= 1.0):
                raise ValueError("face_conf 应在 [0.01, 1.0] 范围")
        else:
            if not self.head_weights_path:
                raise ValueError("head_weights_path 不能为空")
            if not (0.01 <= self.head_conf <= 1.0):
                raise ValueError("head_conf 应在 [0.01, 1.0] 范围")
        for name in ("roi_top", "roi_bottom", "roi_left", "roi_right"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not -1.0 <= value <= 2.0:
                raise ValueError(f"{name} 应在 [-1.0, 2.0] 范围")
        if self.stage1_imgsz < 32 or self.stage1_imgsz > 1920 or self.stage1_imgsz % 32:
            raise ValueError("一阶段推理尺寸必须是 32 到 1920 之间的 32 的倍数")
        if not (0 <= self.alarm_hold_frames <= 120):
            raise ValueError("alarm_hold_frames 应在 [0, 120] 范围")

    def to_dict(self) -> dict:
        return {
            "weights_path": self.weights_path,
            "model_name": Path(self.weights_path).name,
            "face_weights_path": self.face_weights_path,
            "face_model_name": Path(self.face_weights_path).name,
            "face_conf": self.face_conf,
            "detector_kind": self.detector_kind,
            "head_weights_path": self.head_weights_path,
            "head_model_name": Path(self.head_weights_path).name if self.head_weights_path else "",
            "head_conf": self.head_conf,
            **self.roi_ratio.to_dict(),
            "stage1_imgsz": self.stage1_imgsz,
            "alarm_hold_frames": self.alarm_hold_frames,
            "device": self.device,
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "use_vote": self.use_vote,
            "vote_window": self.vote_window,
            "vote_threshold": self.vote_threshold,
        }


@dataclass
class VoteState:
    """Tracker, votes and frame counters for one video session."""
    use_vote: bool
    window: int
    threshold: int
    tracker: object
    hold_frames: int = 0          # 报警红框保持帧数（0=不保持，回到逐帧判定）
    frame_index: int = 1
    fps_ema: float = 0.0
    histories: dict[int, deque] = field(default_factory=dict)
    alarm_hold: dict[int, int] = field(default_factory=dict)   # track_id -> 最近一次报警帧号

    def update(self, observations: list[tuple[int | None, bool]]) -> list[tuple[int, bool, bool]]:
        """对每个区域分别计算「投票计数/投票确认」与「报警」，二者解耦。

        - 投票（仅画面用途）：启用时按 track_id 在窗口内累计，count 为窗口票数、voted 为是否过阈值；
        - 报警（不看投票）：当前帧原始 has_cig 经 hold 滞回得到 in_alarm，有烟即报、首次不延迟。
        返回 (count, in_alarm, voted)。
        """
        active = set()
        results: list[tuple[int, bool, bool]] = []
        for track_id, has_cig in observations:
            if track_id is not None:
                active.add(track_id)
            if self.use_vote and track_id is not None:
                if track_id not in self.histories:
                    self.histories[track_id] = deque(maxlen=self.window)
                history = self.histories[track_id]
                history.append(int(has_cig))
                count = sum(history)
                voted = count >= self.threshold
            else:
                # 未启用投票或无跟踪 ID：投票确认直接跟随当前帧，保持兼容
                count = int(has_cig)
                voted = bool(has_cig)
            # 报警只看当前帧原始检测，再叠加红框保持；投票结果不参与
            in_alarm = self._apply_hold(track_id, has_cig)
            results.append((count, in_alarm, voted))
        # 已离开画面的跟踪 ID 清理各自的历史与保持状态
        if self.use_vote:
            for track_id in self.histories.keys() - active:
                del self.histories[track_id]
        for track_id in self.alarm_hold.keys() - active:
            del self.alarm_hold[track_id]
        return results

    def _apply_hold(self, track_id: int | None, is_alarm: bool) -> bool:
        # 无跟踪 ID 无法跨帧保持，直接按当前帧判定
        if track_id is None:
            return is_alarm
        if is_alarm:
            self.alarm_hold[track_id] = self.frame_index
            return True
        last_alarm = self.alarm_hold.get(track_id)
        # 保持期内（当前帧与最近报警帧间隔不超过 hold_frames）延续报警，否则退出
        if last_alarm is not None and self.frame_index - last_alarm <= self.hold_frames:
            return True
        self.alarm_hold.pop(track_id, None)
        return False


# ---------- 绘制（只修改传入 frame，不做任何 IO） ----------

def draw_text(img, text: str, org, color=(255, 255, 255), scale: float = 0.55, thickness: int = 2):
    """带黑色描边文字（OpenCV 不支持中文，画面文字统一英文），与 CLI 一致。"""
    x, y = org
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_hud(frame, frame_index: int, n_faces: int, n_cig: int, fps_ema: float, alarm_persons: int) -> None:
    """顶部状态条 + ALARM 角标，布局与训练 CLI 一致（窄帧时裁切角标而不是换行）。"""
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, HUD_HEIGHT), COLOR_HUD_BG, -1)
    hud = (f"[TWO face-ROI] FPS {fps_ema:5.1f} | frame {frame_index} | faces {n_faces} "
           f"| cig boxes {n_cig} | alarm persons {alarm_persons}")
    cv2.putText(frame, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLOR_HUD_TEXT, 2, cv2.LINE_AA)
    if alarm_persons and w > ALARM_BOX_WIDTH + 16:
        cv2.rectangle(frame, (w - ALARM_BOX_WIDTH, 4), (w - 8, 30), COLOR_ALARM_BG, -1)
        cv2.putText(frame, "SMOKING ALARM", (w - 222, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)


def _draw_detections(frame, faces, boxes, votes, state):
    # 投票确认（voted）的区域才画香烟框；未确认的偶发框不显示——投票只管画面，不影响报警与落库
    confirmed_regions = [face.crop for face, (_, _, voted) in zip(faces, votes, strict=True) if voted]
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if not any(left <= cx <= right and top <= cy <= bottom
                   for left, top, right, bottom in confirmed_regions):
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)
        draw_text(frame, f"{CIG_LABEL} {box['conf']:.2f}", (x1, max(15, y1 - 6)), color=COLOR_BOX, scale=0.5)
    for face, (count, in_alarm, _) in zip(faces, votes, strict=True):
        x1, y1, x2, y2 = face.box
        color = COLOR_FACE_ALARM if in_alarm else COLOR_FACE_NORMAL
        track_id = face.track_id if face.track_id is not None else -1
        tag = f"ID{track_id} {'smoking' if in_alarm else 'normal'}"
        if state.use_vote:
            tag += f" {count}/{state.window}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        draw_text(frame, tag, (x1, max(15, y1 - 8)), color=color, scale=0.55)


def _cigarette_in_region(region, boxes) -> bool:
    left, top, right, bottom = region
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        if left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom:
            return True
    return False


# ---------- 模型引擎 ----------

class InferEngine:
    """预热两个 YOLO 模型后，对传入的视频帧执行两阶段推理。

    使用方式（M3 会话线程）：
        engine = InferEngine(InferParams(...))   # 仅此处做一次模型加载
        state = new_vote_state(engine.params)    # 每个新会话/新视频源各建一份
        for frame in frames:
            jpeg, info = engine.process_frame(frame, state)
    """

    def __init__(self, params: InferParams):
        params.validate()
        self.params = params
        self.device = self._resolve_device(params.device)
        weight = Path(params.weights_path).expanduser()
        if not weight.is_file():
            raise FileNotFoundError(f"未找到香烟检测权重: {weight}")
        self.model_name = weight.name
        # 第一阶段：head 模式用整个头部检测器（含侧脸/背面），否则用原人脸检测器
        if params.detector_kind == "head":
            self.face_detector = HeadDetector.build(
                params.head_weights_path, params.head_conf, self.device, params.stage1_imgsz)
        else:
            self.face_detector = FaceDetector(
                params.face_weights_path, params.face_conf, self.device, params.stage1_imgsz)
        self.face_model_name = self.face_detector.model_name
        self.model = load_yolo(weight)
        # 预热一次，避免首帧明显卡顿；M3 加载失败可返回明确错误给前端
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        self.face_detector.predict(dummy)
        self._predict_crops([dummy])

    @staticmethod
    def _resolve_device(device: str) -> str:
        """auto 优先 CUDA，否则 cpu；显式 '0'/'cuda:0' 但 CUDA 不可用时回退 cpu。"""
        d = (device or "auto").strip()
        if d == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if d in ("0", "cuda:0") and not torch.cuda.is_available():
            return "cpu"
        return "cuda:0" if d == "0" else d

    @property
    def device_desc(self) -> str:
        if str(self.device).startswith("cuda"):
            try:
                return f"{self.device} {torch.cuda.get_device_name(0)}"
            except Exception:
                return self.device
        return "CPU"

    def _predict_crops(self, crops: list):
        """一次 predict 处理一批 ROI 裁剪图，返回与 crops 顺序一致的 Results 列表。

        Ultralytics 8.0.200 每次 predict 都会重建 predictor 并跑一次 warmup 前向，
        逐头调用等于每个头都白付一次固定开销；整批传入可把这份开销摊薄。
        """
        p = self.params
        return self.model.predict(crops, imgsz=p.imgsz, conf=p.conf, iou=p.iou,
                                  device=self.device, verbose=False)

    def _detect_cigarettes(self, frame, faces: list[FaceRegion]) -> list[dict]:
        if not faces:
            return []
        crops = []
        rois = []
        for face in faces:
            left, top, right, bottom = face.crop
            cv2.rectangle(frame, (left, top), (right, bottom), COLOR_ROI, 1)
            crops.append(frame[top:bottom, left:right].copy())
            rois.append((left, top, right, bottom))

        candidates = []
        for start in range(0, len(crops), CIG_BATCH_LIMIT):
            chunk = crops[start:start + CIG_BATCH_LIMIT]
            results = self._predict_crops(chunk)
            for (left, top, right, bottom), result in zip(
                    rois[start:start + CIG_BATCH_LIMIT], results, strict=True):
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    x1, y1 = max(left, int(left + x1)), max(top, int(top + y1))
                    x2, y2 = min(right, int(left + x2)), min(bottom, int(top + y2))
                    if x2 > x1 and y2 > y1:
                        candidates.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0])))

        # Neighboring faces can produce overlapping crops and detect the same cigarette twice.
        if not candidates:
            return []
        rectangles, scores = zip(*candidates)
        kept = cv2.dnn.NMSBoxes(rectangles, scores, 0.0, GLOBAL_NMS_IOU)
        boxes = []
        for index in kept:
            x, y, width, height = rectangles[index]
            boxes.append({"xyxy": [x, y, x + width, y + height],
                          "conf": scores[index], "cls_name": CIG_LABEL})
        return boxes

    def process_frame(self, frame, state: VoteState, draw: bool = True):
        """对一帧推理并绘制，返回 (JPEG 字节, info 字典)。

        - frame：OpenCV BGR ndarray，函数内部复制后再绘制，**不会改动调用方持有的原帧**；
        - state：由 new_vote_state 创建并逐帧复用（会话内投票窗口跨帧累计）；
        - draw=False 时仅推理，返回的 JPEG 为原图（仍带检测信息，供未来“无框画面”选项使用）。
        """
        t0 = time.perf_counter()
        faces = self.face_detector.detect(frame, state.tracker, self.params.roi_ratio)
        # The reference script draws each ROI guide before extracting that crop.
        marked = frame.copy() if draw or faces else frame
        boxes = self._detect_cigarettes(marked, faces)
        infer_seconds = time.perf_counter() - t0
        max_conf = max((b["conf"] for b in boxes), default=0.0)
        votes = state.update([(face.track_id, _cigarette_in_region(face.crop, boxes)) for face in faces])
        # 报警按当前帧原始检测（经 hold），不看投票确认
        alarm_persons = sum(in_alarm for _, in_alarm, _ in votes)

        out = marked if draw else frame
        frame_index = state.frame_index
        if draw:
            _draw_detections(out, faces, boxes, votes, state)

        # FPS 指数平滑：沿用 CLI 的 0.9 旧值 + 0.1 当前值
        inst_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        fps_ema = state.fps_ema
        fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps
        state.fps_ema = fps_ema

        if draw:
            _draw_hud(out, frame_index, len(faces), len(boxes), fps_ema, alarm_persons)

        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("JPEG 编码失败")

        info = {
            "frame_index": frame_index,
            "face_count": len(faces),
            "cig_count": len(boxes),
            "alarm_persons": alarm_persons,
            "max_conf": round(max_conf, 4),
            "infer_ms": round(infer_seconds * 1000.0, 2),
            "fps_ema": round(fps_ema, 2),
            "device": self.device_desc,
            "vote_sum": max((count for count, _, _ in votes), default=0),
            "vote_window": state.window if state.use_vote else 1,
            "is_alarm": alarm_persons > 0,
            "boxes": [{**box, "conf": round(box["conf"], 4)} for box in boxes],
        }
        state.frame_index += 1
        return buf.tobytes(), info


def new_vote_state(params: InferParams) -> VoteState:
    """每个会话/视频源创建一份新的投票状态（避免跨会话累计）。"""
    return VoteState(params.use_vote, params.vote_window, params.vote_threshold,
                     new_face_tracker(), hold_frames=params.alarm_hold_frames)
