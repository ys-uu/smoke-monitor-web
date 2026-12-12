"""Load the YOLO checkpoints bundled with the project."""
from contextlib import nullcontext
from pathlib import Path
from threading import RLock

import numpy as np
from numpy.lib import NumpyVersion
import torch
from ultralytics import YOLO
from ultralytics.nn.modules import Bottleneck, C2f, Concat, Conv, Detect, DFL, Pose, SPPF
from ultralytics.nn.tasks import DetectionModel, PoseModel
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner

if NumpyVersion(np.__version__) >= "2.0.0":
    from numpy._core.multiarray import scalar
else:
    from numpy.core.multiarray import scalar

_LOAD_LOCK = RLock()
_HEAD_WEIGHTS = Path(__file__).resolve().parents[2] / "models/stage1/head/head_crowdhuman_best.pt"
# The head checkpoint was saved with NumPy 1.x, before core became _core.
_HEAD_GLOBALS = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype(np.float64))]

CHECKPOINT_CLASSES = [
    torch.nn.SiLU, torch.nn.BatchNorm2d, torch.nn.ModuleList, torch.nn.Sequential,
    torch.nn.Conv2d, torch.nn.BCEWithLogitsLoss, torch.nn.MaxPool2d, torch.nn.Upsample,
    Bottleneck, C2f, Concat, Conv, Detect, DFL, SPPF, DetectionModel,
    IterableSimpleNamespace, BboxLoss, v8DetectionLoss, TaskAlignedAssigner,
]


def _legacy_detect_forward(cls, name):
    # The face checkpoint serialized exactly the unbound Detect.forward method.
    if cls is Detect and name == "forward":
        return Detect.forward
    raise ValueError("Unsupported attribute in the face checkpoint")


LEGACY_FACE_GLOBALS = [
    PoseModel,
    (IterableSimpleNamespace, "ultralytics.yolo.utils.IterableSimpleNamespace"),
    (_legacy_detect_forward, "builtins.getattr"),
    *((cls, f"ultralytics.nn.modules.{cls.__name__}")
      for cls in (Bottleneck, C2f, Concat, Conv, Detect, DFL, Pose, SPPF)),
]


def load_yolo(weights: Path, *, face: bool = False) -> YOLO:
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    classes = CHECKPOINT_CLASSES + LEGACY_FACE_GLOBALS if face else CHECKPOINT_CLASSES
    if Path(weights).resolve() == _HEAD_WEIGHTS:
        classes = classes + _HEAD_GLOBALS
    # PyTorch's temporary allowlist is shared by concurrent model loads.
    with _LOAD_LOCK, safe_globals(classes) if safe_globals else nullcontext():
        return YOLO(str(weights))
