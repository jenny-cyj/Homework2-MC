"""Score opt-in prey review from raw RGB plus saved proposals or original weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from mc_rl.field_review import Proposal, prey_proposals, review_prey
from mc_rl.prey_occlusion import review_occlusion
from scripts.field_review_audit import metrics, report


def paired(row, rgb, proposals):
    """Before and primary are scored YOLO boxes. Hints have no confidence."""
    proposals = tuple(proposals)
    old = review_prey(rgb, proposals)
    result = review_occlusion(rgb, proposals)
    before = [d.proposal.box for d in old if d.keep]
    primary = [p.box for p in result.primary]
    after = primary + [h.box for h in result.hints]
    arms = dict(before=before, primary=primary, after=after)
    return dict(row, proposals=proposals, decisions=old, terrain=result.terrain,
                hints=result.hints, **arms,
                metrics={key: metrics(row, boxes) for key, boxes in arms.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, help='rerun TorchScript instead of cached proposals')
    parser.add_argument('--commit', default='local')
    args = parser.parse_args()
    if args.weights:
        import torch
        from mc_rl.day_vision import DayVision
        from mc_rl.prey_verify import VerifiedPrey
        torch.set_num_threads(3)
        model = DayVision(args.weights / 'prey.torchscript', device='cpu')
        verifier = VerifiedPrey(model, args.weights / 'prey_verify.npz')
    else:
        cache = json.loads((args.data / 'proposals.json').read_text(encoding='utf-8'))
    labels = json.loads((args.data / 'labels.json').read_text(encoding='utf-8'))
    results = []
    seen = {}
    cv2.setNumThreads(1)
    for row in labels:
        key = row['name']
        phase = row['phase']
        if seen.setdefault(row['seed'], phase) != phase:
            raise ValueError('Seed reused across splits')
        data = (args.data / 'images' / (key + '.png')).read_bytes()
        if sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Mismatched image: ' + key)
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), 1), cv2.COLOR_BGR2RGB)
        if args.weights:
            proposals = prey_proposals(rgb, model, verifier)
        else:
            proposals = [Proposal(name, tuple(box), score, wolf)
                         for name, box, score, wolf in cache[key]]
        results.append(paired(row, rgb, proposals))
    args.out.mkdir(parents=True, exist_ok=False)
    report(results, args.out, args.commit)


if __name__ == '__main__':
    main()
