"""YOLO face boxes and BoT-SORT IDs for each video session."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from ultralytics.utils import ROOT, IterableSimpleNamespace, yaml_load

from .model_loader import load_yolo

Box = tuple[int, int, int, int]
FACE_IMGSZ = 640


@dataclass(frozen=True)
class RoiRatio:
    """ROI 四边相对头框的比例：左右按头宽、上下按头高，正值外扩、负值内收。

    用比例而不是像素，ROI 会随人的远近一起缩放，同一个人走近走远时语义不变。
    四向独立才能做到「上面收、下面放」，把焦点压到下巴/嘴前。
    """
    top: float = -0.2
    bottom: float = 0.2
    left: float = 0.2
    right: float = 0.2

    @classmethod
    def uniform(cls, value: float) -> "RoiRatio":
        return cls(float(value), float(value), float(value), float(value))

    def to_dict(self) -> dict:
        return {"roi_top": self.top, "roi_bottom": self.bottom,
                "roi_left": self.left, "roi_right": self.right}


@dataclass(frozen=True)
class FaceRegion:
    box: Box
    crop: Box
    track_id: int | None = None


def new_face_tracker():
    from ultralytics.trackers.bot_sort import BOTSORT

    config = IterableSimpleNamespace(**yaml_load(ROOT / "cfg/trackers/botsort.yaml"))
    tracker = BOTSORT(args=config, frame_rate=30)
    # GMC 光流默认按 1/2 分辨率估计，1280×720 下单帧要 18 ms 左右，是跟踪的主要开销；
    # 全局位移属于低频信息，降到 1/4 分辨率精度足够，耗时降到约 4 ms。
    tracker.gmc.downscale = 4
    return tracker


class FaceDetector:
    def __init__(self, weights_path: str, confidence: float, device: str, imgsz: int = FACE_IMGSZ):
        weights = Path(weights_path).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f"未找到 YOLO 人脸检测权重：{weights}")
        if find_spec("lap") is None:
            raise RuntimeError("人脸跟踪需要 lapx，请安装 requirements-web.txt 中的依赖")
        self.model_name = weights.name
        self.confidence = confidence
        self.device = device
        self.imgsz = imgsz
        self.model = load_yolo(weights, face=True)

    def predict(self, frame):
        return self.model.predict(frame, imgsz=self.imgsz, conf=self.confidence,
                                  device=self.device, verbose=False)[0].boxes

    def detect(self, frame, tracker, ratio: RoiRatio) -> list[FaceRegion]:
        boxes = self.predict(frame)
        if boxes is None or not len(boxes):
            return []
        detections = boxes.cpu().numpy()

        # Match the result selection of Ultralytics track(persist=True).
        tracks = tracker.update(detections, frame)
        if len(tracks):
            observations = [(row[:4], int(row[4])) for row in tracks]
        else:
            observations = [(box, None) for box in detections.xyxy]

        height, width = frame.shape[:2]
        regions = []
        for coordinates, track_id in observations:
            region = face_region(coordinates, track_id, width, height, ratio)
            if region is not None:
                regions.append(region)
        return regions


def roi_from_box(coordinates, frame_width: int, frame_height: int, ratio: RoiRatio) -> Box | None:
    """按头框比例裁出 ROI 并限制在画面内；左右乘头宽、上下乘头高，负值内收。

    ROI 被收得过小（<8px）时退回原始检测框，避免调参把整个头裁掉、
    导致人数统计凭空少一个；原始框本身无效时才返回 None。
    """
    x1, y1, x2, y2 = map(int, coordinates)
    if x2 <= x1 or y2 <= y1:
        return None
    box_w, box_h = x2 - x1, y2 - y1
    roi = (max(0, x1 - round(ratio.left * box_w)), max(0, y1 - round(ratio.top * box_h)),
           min(frame_width, x2 + round(ratio.right * box_w)),
           min(frame_height, y2 + round(ratio.bottom * box_h)))
    if roi[2] - roi[0] < 8 or roi[3] - roi[1] < 8:
        roi = (max(0, x1), max(0, y1), min(frame_width, x2), min(frame_height, y2))
    if roi[2] - roi[0] < 4 or roi[3] - roi[1] < 4:
        return None
    return roi


def face_region(coordinates, track_id: int | None, width: int, height: int,
                ratio: RoiRatio) -> FaceRegion | None:
    x1, y1, x2, y2 = map(int, coordinates)
    roi = roi_from_box((x1, y1, x2, y2), width, height, ratio)
    if roi is None:
        return None
    return FaceRegion((x1, y1, x2, y2), roi, track_id)
