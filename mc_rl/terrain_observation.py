"""Public observation -> terrain evidence. No access to goals or agent controls."""
from dataclasses import dataclass, replace

from mc_rl.day_navigation import fraction, landing_water, route_score
from mc_rl.day_safety import GroundView
from mc_rl.forager import water_ahead
from mc_rl.side_path import side_clear
from mc_rl.woodland_v2 import exposed_drop


@dataclass(frozen=True)
class Terrain:
    mode: str = 'land'
    hot: bool = False
    wide: bool = False
    path: bool = False
    landing: float = 0.
    escape_wet: float = 0.
    edge: bool = False
    detail: float = 0.
    left: bool = False
    right: bool = False
    clearer: str = 'right'
    score: float = None
    lanes: tuple = ()

    def clear(self, side):
        return self.left if side == 'left' else self.right


def observe(pov, s, pose, previous, water_state, distance):
    """Update B's immersion history once. Keep route estimates on the observation."""
    view = GroundView(pov)
    wide = bool(water_ahead(pov))
    mode = water_state.update(pose, view, wide, s['air'], previous)
    sample = replace(pose)
    score = route_score(view, pov, sample, mode == 'water')
    mid = pov.shape[1]//2
    return Terrain(
        mode=mode, hot=bool(view.lava()), wide=wide, path=bool(view.water_path()),
        landing=max(landing_water(view, pose.pitch, distance),
                    landing_water(view, pose.pitch, 1.75), fraction(view,.77,1,.36,.64)),
        escape_wet=max(fraction(view,.52,.98), landing_water(view,pose.pitch,1.75)),
        edge=bool(exposed_drop(pov)), detail=float(view.detail(pov)),
        left=side_clear(pov[:,:mid],s), right=side_clear(pov[:,mid:],s),
        clearer='left' if view.turn()=='turn_left_big' else 'right',
        score=score, lanes=sample.side_lanes)
