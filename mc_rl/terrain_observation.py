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
    open_below: bool = False
    open_side: bool = False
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
    heat_source: str = ''
    fire: bool = False
    temporal_heat: bool = False
    sky_fraction: float = 0.
    segmented: bool = False
    semantic_heat: str = ''
    semantic_confidence: float = 0.

    def clear(self, side):
        return self.left if side == 'left' else self.right


def blue_evidence(pov, view):
    """Refine the original water mask, keeping low pale sky as a separate hazard.

    RGB on the same grid as GroundView. Integer ratios avoid division in dark
    pixels. Do not infer a safe landing just because the blue is unsaturated.
    """
    step = max(1, len(pov)//128)
    r,g,b = pov[::step,::step].astype('int16').transpose(2,0,1)
    pale = view.water & (4*g >= 3*b)
    view.water &= ~pale
    wide = view.water & (b > r+36) & (b > g+24)
    # Low central sky can indicate missing ground. Far or lateral sky alone
    # must not interrupt a chase. Keep the conservative lateral checks.
    gap = (view.region(pale,.60,.87,.45,.55).mean() > .12 or
           view.region(pale,.77,1,.45,.55).mean() > .12)
    side = view.region(pale,.77,1,.36,.64).mean() > .12
    return bool(view.region(wide,.625,.875,.25,.75).mean() > .18), bool(gap), bool(side)


def observe(pov, s, pose, previous, water_state, distance, *, rgb=False, lava_rgb=False):
    """Update B's immersion history once. Keep route estimates on the observation."""
    view = GroundView(pov, lava_rgb=lava_rgb)
    if rgb:
        wide, gap, side = blue_evidence(pov,view)
    else:
        wide, gap, side = bool(water_ahead(pov)), False, False
    return finish_observation(pov, s, pose, previous, water_state, distance, view, wide, gap, side)


def finish_observation(pov, s, pose, previous, water_state, distance, view, wide, gap, side):
    """Common stateful tail for the baseline and the optional C sensor."""
    mode = water_state.update(pose, view, wide, s['air'], previous)
    sample = replace(pose)
    score = route_score(view, pov, sample, mode == 'water')
    mid = pov.shape[1]//2
    return Terrain(
        mode=mode, open_below=gap, open_side=side, hot=bool(view.lava()), wide=wide, path=bool(view.water_path()),
        landing=max(landing_water(view, pose.pitch, distance),
                    landing_water(view, pose.pitch, 1.75), fraction(view,.77,1,.36,.64)),
        escape_wet=max(fraction(view,.52,.98), landing_water(view,pose.pitch,1.75)),
        edge=bool(exposed_drop(pov)), detail=float(view.detail(pov)),
        left=side_clear(pov[:,:mid],s), right=side_clear(pov[:,mid:],s),
        clearer='left' if view.turn()=='turn_left_big' else 'right',
        score=None if gap else score, lanes=() if gap else sample.side_lanes)
