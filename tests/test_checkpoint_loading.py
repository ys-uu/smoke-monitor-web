"""Exercise the bundled checkpoint with PyTorch's restricted unpickler."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from webapp.services.head_detector import HeadDetector


class CheckpointTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"),
                         "Requires PyTorch 2.6+")
    def test_head_predict_with_restricted_loader(self):
        weights = Path(__file__).resolve().parents[1] / "models/stage1/head/head_crowdhuman_best.pt"
        before = set(torch.serialization.get_safe_globals())
        with patch.dict(os.environ, {"TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1"}):
            detector = HeadDetector.build(str(weights), 0.5, "cpu", imgsz=128)
            self.assertEqual(detector.model.names[0], "head")
            self.assertIsNotNone(detector.predict(np.zeros((128, 128, 3), dtype=np.uint8)))
        self.assertEqual(set(torch.serialization.get_safe_globals()), before)
