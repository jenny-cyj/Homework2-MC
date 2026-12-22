"""Freeze 10 distinct-looking replay views per development seed, before inference."""
import csv
import json
import cv2
import numpy as np
from train_trunk_yolo import D, OUT, ROOT


def main():
    folder = OUT / 'field'
    folder.mkdir(exist_ok=True)
    index = []
    thumbnails = []
    for seed in range(7502, 7508):
        with np.load(D / 'p0/control_v3/replays' / f'wood_{seed}.npz') as data:
            frames = data['frames']
            trace = json.loads(data['meta'].item())['trace']
        unique, previews = [], []
        for i, frame in enumerate(frames):
            small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            if all(np.abs(small - x).mean() >= 6 for x in previews):
                unique.append(i)
                previews.append(small)
        assert len(unique) >= 10
        print(seed, len(frames), len(unique))
        for j in np.linspace(0, len(unique) - 1, 10).round().astype(int):
            i = unique[j]
            n = len(index)
            bgr = frames[i, :, :, ::-1]
            assert cv2.imwrite(str(folder / f'{n:03}.png'), bgr)
            index.append({'seed':seed, 'frame':i, 'ticks':trace[i]['ticks']})
            thumb = cv2.resize(bgr, (216,216), interpolation=cv2.INTER_AREA)
            card = cv2.copyMakeBorder(thumb, 0, 18, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(card, str(n), (3,230), 0, .45, (255,255,255))
            thumbnails.append(card)
    with (ROOT / 'annotations/wood_eval_frames.csv').open() as stream:
        expected = [dict(seed=int(r['seed']),frame=int(r['frame']),ticks=float(r['ticks']))
                    for r in csv.DictReader(stream)]
    if index != expected:
        raise ValueError('These replays differ from the labeled set. Re-annotate before scoring.')
    (folder/'index.json').write_text(json.dumps(index, indent=2))
    for i in range(0,60,20):
        grid = np.vstack([np.hstack(thumbnails[j:j+5]) for j in range(i, i+20, 5)])
        cv2.imwrite(str(folder/f'sheet{i}.png'), grid)


if __name__ == '__main__':
    main()
