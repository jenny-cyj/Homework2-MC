"""Inputs a local pursuit policy can obtain at decision time."""
import numpy as np

from mc_rl.day_safety import GroundView

ACTIONS = ('forward', 'forward_jump', 'turn_left', 'turn_right',
           'look_up', 'look_down', 'look_level', 'attack')
FEATURES = ('u', 'v', 'width', 'height', 'confidence', 'pitch_90', 'stuck_8',
            'water_path', 'lava', 'ground_detail')


def chase_features(pov, s, target):
    view = GroundView(pov)
    return np.array([*target[:5], s['pitch']/90, min(s['stuck']/8, 4),
                     view.water_path(), view.lava(), view.detail(pov)], dtype=np.float32)
