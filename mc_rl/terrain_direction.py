"""Single-frame Route 4 observations. All lengths in blocks, angles in degrees.

Project ground footprints into one virtual camera. Unknown fields are None,
including geometry beyond the source image or behind a foreground obstacle.
"""
from functools import lru_cache
from math import cos, isfinite, radians, sin, tan
from time import perf_counter

import cv2
import numpy as np

from mc_rl.day_safety import GroundView
from mc_rl.terrain_review import sky_mask

EYE = 1.62
DIRECTIONS = (('left_front', -30), ('front', 0), ('right_front', 30))
ACTIONS = ('forward', 'forward_jump', 'sprint_jump')
FIELDS = ('drop_blocks', 'step_up_blocks', 'wall_blocked', 'headroom_blocks',
          'low_ceiling', 'water_risk', 'lava_risk', *ACTIONS, 'confidence', 'coverage')
# Rows start near the feet, columns span the body and 0.15 blocks of margin.
DIST = np.array([1.05, 1.2, 1.35, 1.5, 1.65, 1.8, 2., 2.25, 2.5, 2.75,
                 3., 3.25, 3.5, 3.75, 4., 4.25, 4.5, 4.75, 5.])
WIDTH = np.linspace(-.45, .45, 9)
LANDING = dict(forward=1.65, forward_jump=2.25, sprint_jump=4.0)
TILT = 25.
FOCAL = 256 / tan(radians(35))


@lru_cache(maxsize=1)
def _default_sensor():
    from mc_rl.terrain_c import load_direction_sensor
    return load_direction_sensor()


def observe_directions(pov, *, yaw, pitch, tick):
    """Lazy, stateless interface. The default local weights are shared across calls."""
    return _default_sensor().observe_directions(pov, yaw=yaw, pitch=pitch, tick=tick)


def encode_directions(observation):
    """B's fixed order, with separate masks so a valid zero stays distinct."""
    lanes = observation['directions']
    if tuple(d['name'] for d in lanes) != tuple(n for n, _ in DIRECTIONS):
        raise ValueError('Unexpected direction order')
    values = [[(d['by_action'] if k in ACTIONS else d)[k] for k in FIELDS] for d in lanes]
    mask = np.array([[v is not None for v in row] for row in values], dtype=bool)
    return np.where(mask, np.asarray(values, np.float32), 0.), mask


def _project(forward, right, down, pitch, focal):
    a = radians(pitch)
    axial = forward*cos(a) + down*sin(a)
    safe = np.maximum(axial, 1e-6)
    u = 255.5 + focal*right/safe
    v = 255.5 + focal*(down*cos(a)-forward*sin(a))/safe
    visible = (axial > 0) & (u >= 0) & (v >= 0) & (u <= 511) & (v <= 511)
    return u, v, axial, visible


def _rotate(forward, right, yaw):
    a = radians(yaw)
    return forward*cos(a)-right*sin(a), forward*sin(a)+right*cos(a)


@lru_cache(maxsize=6)
def _remap(pitch, pan, focal):
    q = (np.arange(512, dtype=np.float32)-255.5)/FOCAL
    a = radians(TILT)
    y = q[:, None]
    f, x = _rotate(cos(a)-y*sin(a), q[None, :], pan)
    u, v, _, valid = _project(f, x, sin(a)+y*cos(a), pitch, focal)
    return u, v, valid


def _index(x):
    return np.clip(np.rint(x).astype(np.int32), 0, 511)


def _samples(z, angle, height=0.):
    f, r = _rotate(DIST[:, None], WIDTH, angle)
    u, v, expected, inside = _project(f, r, EYE-height, TILT, FOCAL)
    depth = z[_index(v), _index(u)]
    return np.where(inside & np.isfinite(depth) & (depth > 0), depth/expected, np.nan)


def _percentile(values, q=75, minimum=.5):
    good = values[np.isfinite(values)]
    if not len(good) or len(good) < values.size*minimum:
        return None
    return float(np.percentile(good, q))


def _material_masks(rgb):
    view = GroundView(rgb)
    sky = sky_mask(rgb, view)
    r, g, b = rgb[::4, ::4].astype(np.int16).transpose(2, 0, 1)
    water = view.water & (4*g < 3*b) & ~sky
    # Do not let scattered orange wood pixels restore a heat veto.
    strong = view.hot & (r >= 193) & (5*b < r)
    _, components, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8))
    lava = strong & (stats[components, 4] >= 5)
    return water, lava, sky


def _material(masks, angle, pitch, focal, end):
    # Project the footprint on the RGB itself, including the strip below the
    # depth view. Count distinct pixels, not several samples of the same one.
    f, x = _rotate(np.linspace(.75, end, 64)[:, None], np.linspace(-.45, .45, 25), angle)
    u, v, _, ok = _project(f, x, EYE, pitch, focal)
    if ok.mean() < .4:
        return None, None, False
    idx = np.unique((_index(v[ok])//4)*128 + _index(u[ok])//4)
    wet, hot, sky = [m.ravel()[idx] for m in masks]
    gap = bool(sky.mean() > .12)
    return (min(1., float(wet.mean()/.15)) if wet.any() or not gap else None,
            min(1., float(hot.sum()/5)) if hot.any() or not gap else None, gap)


def _obstacles(z, angle):
    """Test rays at torso and head height. A closer head hit needs free space below."""
    def reach(height):
        ratios = _samples(z, angle, height)[2:8, 2:7]
        return _percentile(ratios*DIST[2:8, None], 50)

    chest, head = reach(1.15), reach(1.80)
    if chest is None or head is None:
        return None, None, None
    if chest < 1.55 and head < 1.7:
        return True, None, None
    if chest > 1.9 and head < 1.55:
        # Only an actual overhead intersection can supply a numeric clearance.
        hits = _samples(z, angle, 1.80)[2:8, 2:7]
        top = _percentile(EYE+hits*(1.8-EYE), 50)
        return False, True, top
    return (False if chest > 1.8 else None), (False if head > 1.9 else None), None


def _water_screen(water, angle, pitch, focal):
    """A water curtain occupies both torso and head rays, unlike a shoreline."""
    f, x = _rotate(np.linspace(1.1, 3., 20)[:, None], np.linspace(-.3, .3, 11), angle)
    for height in (1.15, 1.80):
        u, v, _, ok = _project(f, x, EYE-height, pitch, focal)
        if ok.mean() < .5 or water[_index(v[ok])//4, _index(u[ok])//4].mean() < .7:
            return False
    return True


def _profile(z, angle):
    # Convert axial depth to vertical displacement relative to the hypothesized
    # flat floor. Preserve signed raw estimates even for model disagreement.
    return (_samples(z, angle)-1)*EYE


def _evidence(fast, full, landing, lift):
    """Examine independent near, landing and lateral strips of a single view."""
    window = DIST <= max(3., landing+.55)
    zone = abs(DIST-landing) <= .50
    foot = DIST <= 1.5
    a, b = fast[window], full[window]
    left, right = (_percentile(b[:, s], 80) for s in (slice(0, 2), slice(-2, None)))
    raw_a, raw_b = _percentile(a), _percentile(b)
    conflict = None if raw_a is None or raw_b is None else (raw_a >= 2) != (raw_b >= 2)
    landing_h = _percentile(full[zone])
    near_h = _percentile(full[foot])
    # Relative jumps are less sensitive to the two resolutions' different
    # metric scales. A full-width discontinuity is stronger than an outlier.
    ratios = (a[1:]+EYE)/np.maximum(.1, a[:-1]+EYE)
    valid = np.sum(ratios >= 2.15, axis=1)
    cliff = bool((valid >= 5).any())
    side = (left is not None and right is not None and max(left, right)-lift >= 2
            and abs(left-right) >= 1.5)
    return dict(da224_raw=raw_a, da476_raw=raw_b, conflict=conflict,
                coverage=float(np.isfinite(b).mean()), near_raw=near_h,
                left_raw=left, right_raw=right, landing_raw=landing_h,
                landing_distance=landing, side_drop=side, discontinuity=cliff)


def _decision(e, hazards, gap, lift, recheck):
    a, b = e['da224_raw'], e['da476_raw']
    reasons = []
    if e['conflict']:
        reasons.append('depth_conflict')
    if hazards:
        return 'danger', reasons + ['visible_hazard']
    if gap:
        return 'inspect', reasons + ['missing_ground']
    if a is None or b is None or e['coverage'] < .65:
        return 'unknown', reasons + ['insufficient_coverage']
    if e['side_drop']:
        hazards.append('side_drop')
    if e['discontinuity'] and a >= 2 and b >= .5:
        hazards.append('gap')
    if b-lift >= 2 and a >= 2:
        hazards.append('drop')
    if hazards:
        return 'danger', reasons + ['support_lost']
    if e['near_raw'] is None or e['landing_raw'] is None:
        return 'unknown', reasons + ['landing_not_visible']
    if b-lift >= 2 or e['landing_raw']-lift >= 2 or e['near_raw']-lift >= 2:
        return 'inspect', reasons + ['unconfirmed_drop']
    if e['conflict']:
        if not recheck:
            # A single shallow step has support across the whole landing.
            # Require a consistent plateau, not just a low centre estimate.
            left, right = e['left_raw'], e['right_raw']
            shallow = (left is not None and right is not None and .45 <= b <= 1.15
                       and abs(left-right) < .35 and abs(e['landing_raw']-b) < .35
                       and -.45 < e['near_raw'] < .45 and a < 4 and not e['discontinuity'])
            if shallow:
                reasons.append('supported_descent')
            elif lift > .5 and b < 1.25 and a < 4.5:
                reasons.append('jump_height')
            else:
                return 'inspect', reasons
        if b-lift > 1.25 or a > 4.5+2*lift:
            return 'unknown', reasons + ['unresolved_conflict']
        if recheck:
            reasons.append('checked_support')
    return 'pass', reasons + ['continuous_support']


def _lane(name, yaw, geometry, masks, pitch, focal, *, landing, lift, recheck, action):
    fast, full, (wall, low, room) = geometry
    wet, hot, sky = _material(masks, yaw, pitch, focal, landing+.5)
    curtain = wet is not None and wet >= .7 and _water_screen(masks[0], yaw, pitch, focal)
    if curtain:
        wall = low = room = None
    hazards = [label for label, hit in (
        ('water', wet is not None and wet >= .7), ('lava', hot is not None and hot >= .8),
        ('wall', wall), ('low_ceiling', low)) if hit]
    e = _evidence(fast, full, landing, lift)
    state, reasons = _decision(e, hazards, sky, lift, recheck)
    if curtain:
        reasons.append('water_occlusion')
    known = state in ('pass', 'danger')
    # A ray hitting a nearby wall says nothing about the floor behind it.
    clear = known and not (wall or low or curtain or sky or e['side_drop'] or e['discontinuity'])
    drop = step = None
    if clear and e['da476_raw'] is not None and (not e['conflict'] or state == 'pass'):
        h = e['da476_raw']-lift
        drop = max(0., h)
        surface = _percentile(full[abs(DIST-landing) <= .5], 50)
        if surface is not None and wall is False:
            step = -surface if surface < -.45 else 0.
    if step is not None and step > (.6 if action == 'forward' else 1.1) and state == 'pass':
        hazards.append('step')
        state = 'danger'
        reasons = ['step_requires_jump']
    if wall or low or curtain or e['coverage'] < .65:
        wet = wet or None
        hot = hot or None
    score = {'pass': .85, 'danger': .05}.get(state)
    return dict(name=name, relative_yaw_deg=yaw, state=state, reasons=reasons,
                hazards=hazards, valid=known or e['da476_raw'] is not None or sky,
                drop_blocks=drop, step_up_blocks=step, wall_blocked=wall,
                low_ceiling=low, headroom_blocks=room, water_risk=wet, lava_risk=hot,
                confidence=round(e['coverage']*(.6 if e['conflict'] else .85), 3) if known else None,
                score=score, **e)


class DirectionalSensor:
    """Inject a local DA predictor returning axial depth at 512x512."""
    def __init__(self, predict, *, fov=130.):
        if not 0 < fov < 180:
            raise ValueError('Bad source field of view')
        self.focal = 256/tan(radians(fov/2))
        self.predict = predict

    def _maps(self, pov, pitch, pan):
        from PIL import Image
        u, v, valid = _remap(pitch, pan, self.focal)
        if valid.mean() < .40 or pov.max() < 4:
            empty = np.full((512, 512), np.nan)
            return (empty, empty), {}
        frame = cv2.remap(pov, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        image = Image.fromarray(frame)
        maps, times = [], {}
        for side in (224, 476):
            start = perf_counter()
            z = self.predict(image, input_side=side)
            times[str(side)] = round(1000*(perf_counter()-start), 2)
            if z is None:
                z = np.full(valid.shape, np.nan)
            if z.shape != valid.shape:
                raise ValueError('Expected 512x512 axial depth')
            maps.append(np.where(valid, z, np.nan))
        return maps, times

    def observe_directions(self, pov, *, yaw, pitch, tick):
        return self.measure(pov, yaw=yaw, pitch=pitch, tick=tick)

    def measure(self, pov, *, yaw, pitch, tick, stride=None, action='forward',
                pan=0., lift=0., recheck=False):
        if pov.shape != (512, 512, 3) or pov.dtype != np.uint8:
            raise ValueError('Expected uint8 512x512 RGB')
        if not all(map(isfinite, (yaw, pitch, tick))) or not -90 <= pitch <= 90:
            raise ValueError('Invalid camera pose or time')
        maps, times = self._maps(pov, float(pitch), pan)
        masks = _material_masks(pov)
        # Cache the projection per ray direction only within this frame.
        profiles = {}

        def geometry(angle):
            if angle not in profiles:
                profiles[angle] = (_profile(maps[0], angle), _profile(maps[1], angle),
                                   _obstacles(maps[1], angle))
            return profiles[angle]

        lanes = []
        for name, offset in DIRECTIONS:
            profile = geometry(offset-pan)
            d = _lane(name, offset, profile, masks, pitch, self.focal,
                      landing=LANDING['forward'], lift=0., recheck=False, action='forward')
            d['depth_status'] = {s: 'skipped' if s not in times else
                                 'invalid' if d['da'+s+'_raw'] is None else 'call'
                                 for s in ('224', '476')}
            d['passability'] = d.pop('score')
            d['by_action'] = dict(forward=d['passability'])
            # The nearest safe foothold can be just short of a lava pool.
            # Keep the evidence for each longer stride without extra inference.
            d['jump_details'] = {}
            for key in ACTIONS[1:]:
                jump = _lane(name, offset, profile, masks, pitch, self.focal,
                             landing=LANDING[key], lift=0., recheck=False, action=key)
                d['by_action'][key] = jump['score']
                d['jump_details'][key] = {k: jump[k] for k in (
                    'state', 'hazards', 'reasons', 'landing_distance', 'landing_raw',
                    'water_risk', 'lava_risk', 'confidence')}
            lanes.append(d)
        result = dict(version='terrain_direction_v1', tick=int(tick), yaw_deg=float(yaw),
                      pitch_deg=float(pitch), score_kind='heuristic', directions=lanes,
                      view_pitch=TILT, view_yaw=pan, inference_ms=times)
        if stride is not None:
            target = _lane('stride', pan, geometry(0.), masks, pitch, self.focal,
                           landing=stride, lift=lift, recheck=recheck, action=action)
            # A short ray into the opposite wall can hide a near gap. A side
            # ledge alone is not a veto while walking parallel to the edge.
            flank_gap = any(abs(d['relative_yaw_deg']-pan) <= 35
                            and d['near_raw'] is not None and d['near_raw']-lift >= 2.
                            and any(k in d['hazards'] for k in ('drop', 'gap', 'side_drop'))
                            for d in lanes)
            if (target['conflict'] and flank_gap and target['state'] != 'danger'
                    and target['landing_raw'] is not None and target['near_raw'] is not None
                    and target['near_raw']-target['landing_raw'] > .75):
                target.update(state='unknown' if recheck else 'inspect',
                              confidence=None, score=None, step_up_blocks=None, drop_blocks=None)
                target['reasons'] = ['depth_conflict', 'occluded_landing']
                target['hazards'].append('side_drop')
            result['stride'] = target
        return result
