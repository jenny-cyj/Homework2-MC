"""CUDA or CPU inference for fixed 512-square, single-class YOLO exports."""
import os
import warnings

import numpy as np
import torch


def decode(pred, threshold):
    """Apply the same confidence filter, IoU suppression and clipping as training."""
    boxes = pred[:, pred[4] > threshold].T
    if not len(boxes):
        return []
    centers, size = boxes[:, :2], boxes[:, 2:4]
    lo, hi = centers - size / 2, centers + size / 2
    areas = (hi - lo).prod(axis=1)
    order = np.argsort(-boxes[:, 4], kind='stable')
    keep = []
    while len(order) and len(keep) < 300:
        i, rest = order[0], order[1:]
        keep.append(i)
        extent = np.minimum(hi[i], hi[rest]) - np.maximum(lo[i], lo[rest])
        overlap = np.maximum(extent, 0).prod(axis=1)
        union = areas[i] + areas[rest] - overlap
        order = rest[overlap <= .7 * union]
    lo, hi = lo[keep].clip(0, 512), hi[keep].clip(0, 512)
    return np.column_stack(((lo+hi)/1024, (hi-lo)/512, boxes[keep, 4])).tolist()


class DayVision:
    """Load once. An explicit device overrides MC_YOLO_DEVICE (default auto)."""

    def __init__(self, path, device=None):
        self.path = str(path)
        requested = os.environ.get('MC_YOLO_DEVICE', 'auto') if device is None else device
        self.auto = requested == 'auto'
        if self.auto:
            requested = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(requested)
        if self.device.type not in ('cuda', 'cpu'):
            raise ValueError('YOLO device must be auto, cpu, cuda or cuda:N')
        try:
            self.model = self._load()
        except (RuntimeError, torch.jit.Error) as exc:
            self._fallback(exc)

    def _load(self):
        return torch.jit.load(self.path, map_location=self.device).eval()

    def _fallback(self, exc):
        if not self.auto or self.device.type != 'cuda':
            raise exc
        self.device = torch.device('cpu')
        self.model = self._load()
        warnings.warn(f'YOLO switched to CPU for {self.path}: {exc}', RuntimeWarning)

    def _predict(self, image):
        # Transfer uint8 first. Keep normalization and the model in FP32.
        tensor = image.to(self.device).float().div_(255.)
        return self.model(tensor)[0].cpu().numpy()

    @torch.inference_mode()
    def candidates(self, pov, threshold=.25):
        if pov.shape != (512, 512, 3):
            raise ValueError(f'Expected 512x512 RGB, got {pov.shape}')
        rgb = np.ascontiguousarray(pov.transpose(2, 0, 1))
        image = torch.from_numpy(rgb).unsqueeze(0)
        try:
            pred = self._predict(image)
        except (RuntimeError, torch.jit.Error) as exc:
            self._fallback(exc)
            pred = self._predict(image)
        return decode(pred, threshold)
