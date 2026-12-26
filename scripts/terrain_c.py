"""Check the C weights or run an offline agent smoke test with no game client."""
import argparse
import json
from pathlib import Path

from mc_rl.terrain_c import VARIANTS, WEIGHTS, build_agent, manifest, verify


def smoke(variant, weights, controller):
    import numpy as np
    from mc_rl.day_navigation import Step
    from mc_rl.features import snapshot
    from mc_rl.graded_agent import grade

    agent = build_agent(variant, weights=weights, controller=controller)
    agent.reset()
    state = dict(snapshot({}), ticks=0, y=64., pitch=0., yaw=0., air=300.)
    pose = Step.here(state)
    frame = np.full((512, 512, 3), (70, 105, 42), np.uint8)
    # Probe depth independently. A hard lava veto would skip it.
    depth = agent.depth_gate.check(frame, pose, 'forward', 'clear', None)
    if depth['status'] != 'call' or depth['height'] is None:
        raise RuntimeError(f'No depth estimate for {variant}')
    frame[330:350, 200:290] = (208, 82, 14)
    terrain = agent.sensor(frame, state, pose, None, agent.water_state, 1.8)
    if grade(terrain, pose) != ('emergency', 'lava') or terrain.segmented != (variant == 'S3_DA'):
        raise RuntimeError(f'Unexpected heat response for {variant}')
    agent.reset()
    if agent.depth_gate.last is not None:
        raise RuntimeError('Depth history survived reset')
    return dict(controller=controller, variant=variant, depth=depth['height'],
                heat=terrain.heat_source, segmented=terrain.segmented)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=tuple(VARIANTS) + ('all',), default='all')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--controller', choices=('U1', 'U2'), default='U1')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    variants = VARIANTS if args.variant == 'all' else [args.variant]
    if args.verify_only:
        files = {k: v for item in variants for k, v in manifest(item).items()}
        verify(args.weights, files)
        print(f'SHA-256 OK ({len(files)} files)')
        return
    import torch
    torch.set_num_threads(1)
    for item in variants:
        print(json.dumps(smoke(item, args.weights, args.controller)), flush=True)


if __name__ == '__main__':
    main()
