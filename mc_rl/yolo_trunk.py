"""Optional local YOLO adapter. Importing the normal agent needs no ultralytics."""
import math
from pathlib import Path

import numpy as np


def select_trunk(candidates, threshold=0.25):
    """Select a single aim point using Woodland's centrality and area preference."""
    best, score = None, 0.0
    for u, v, w, h, confidence in candidates:
        if confidence < threshold:
            continue
        area = w * h * 64 * 64
        weight = confidence * min(1., math.sqrt(area / 280)) / (1 + 4*abs(u-.5) + 1.5*abs(v-.5))
        if weight > score:
            score = weight
            centered = abs(u-.5) <= w/2 + 1/64 and abs(v-.5) <= h/2 + 1/64
            best = (u, v, w, h, confidence, centered)
    return best


class YoloTrunk:
    def __init__(self, weights, device='cpu', size=512):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(path)
        from ultralytics import YOLO
        self.model = YOLO(str(path), task='detect')
        self.device = device
        self.size = size

    def candidates(self, pov, threshold=.25):
        # Ultralytics expects BGR when its input is a numpy array.
        result = self.model.predict(source=np.ascontiguousarray(pov[:, :, ::-1]),
                                    device=self.device, imgsz=self.size, conf=threshold,
                                    iou=.7, verbose=False, save=False)[0]
        return [xywh + [confidence] for xywh, confidence in zip(
            result.boxes.xywhn.tolist(), result.boxes.conf.tolist())]

    def detect(self, pov):
        return select_trunk(self.candidates(pov))
