"""CPU inference for fixed 512-square, single-class YOLO exports."""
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
    def __init__(self, path):
        self.model = torch.jit.load(str(path), map_location='cpu').eval()

    @torch.inference_mode()
    def candidates(self, pov, threshold=.25):
        if pov.shape != (512, 512, 3):
            raise ValueError(f'Expected 512x512 RGB, got {pov.shape}')
        image = np.ascontiguousarray(pov.transpose(2, 0, 1))
        tensor = torch.from_numpy(image).unsqueeze(0).float().div_(255.)
        return decode(self.model(tensor)[0].numpy(), threshold)
