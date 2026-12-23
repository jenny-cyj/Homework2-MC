"""Export the two local fine-tuned YOLO models. Only the exporter needs Ultralytics."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.day_vision import DayVision
from mc_rl.wood_runs import YOLO, PREY
from mc_rl.yolo_trunk import YoloTrunk


@torch.no_grad()
def export(checkpoint, name, threshold):
    source = YoloTrunk(checkpoint)
    model = source.model.model.float().eval().fuse(verbose=False)
    head = model.model[-1]
    assert head.nc == 1
    head.export, head.format = True, 'torchscript'
    example = torch.zeros((1,3,512,512))
    model(example)  # cache anchor geometry before tracing
    script = torch.jit.trace(model, example)
    path = ROOT / 'weights' / (name + '.torchscript')
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.jit.save(script, str(temp))
    detector = DayVision(temp, device='cpu')
    # Separate reference instance to avoid relying on modified export flags.
    reference = YoloTrunk(checkpoint)
    reference.candidates(np.zeros((512, 512, 3), dtype=np.uint8))
    torch.set_num_threads(1)
    tested = hits = 0
    for replay in sorted((ROOT/'runs/route4/p0/control_eat/replays').glob('eat_*.npz')):
        with np.load(replay, allow_pickle=False) as data:
            frames = data['frames']
        for frame in frames[::max(1, len(frames)//24)]:
            expected = reference.candidates(frame, threshold)
            actual = detector.candidates(frame, threshold)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            tested += 1
            hits += len(actual)
    temp.replace(path)
    print(name, path.stat().st_size, 'bytes verified frames:', tested, 'boxes:', hits)


if __name__ == '__main__':
    torch.set_num_threads(1)
    export(YOLO, 'trunk', .10)
    export(PREY, 'prey', .16)
