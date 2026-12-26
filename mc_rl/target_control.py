"""Optional goal-conditioned control for visible targets. No environment access."""
from dataclasses import asdict, dataclass
import math
from typing import Optional, Tuple

import numpy as np

from mc_rl.terrain_observation import Terrain


SKILLS = ('hunt', 'wood', 'mine')
HEADS = ('move', 'camera', 'attack')
# Side steps always have a forward component. No blind reverse.
MOVES = ('keep', 'stay', 'forward', 'forward_jump', 'left', 'right', 'left_jump', 'right_jump')
ANGLES = (-2., -1., 0., 1., 2.)
ATTACKS = (None, False, True)
FEATURES = (
    *SKILLS, 'cx', 'cy', 'width', 'height', 'confidence', 'bearing_rate', 'pitch',
    'life', 'food', 'air', 'stuck', 'cooldown', 'duration', 'left_clear', 'right_clear',
    'water_path', 'wide_water', 'landing_water', 'edge', 'open_below', 'open_side',
    'detail', 'caution', 'can_attack', 'rule_forward', 'rule_jump', 'rule_pitch',
    'rule_yaw', 'rule_attack', *('allow_' + move for move in MOVES),
)


@dataclass(frozen=True)
class Command:
    """Omitted heads preserve the rule command. Camera order is pitch, yaw in degrees/tick."""
    move: str = 'keep'
    camera: Optional[Tuple[float, float]] = None
    attack: Optional[bool] = None


@dataclass(frozen=True)
class TargetFrame:
    skill: str
    phase: str
    tick: int
    lock: Optional[int]
    box: tuple                 # normalized cx, cy, w, h, confidence
    terrain: Terrain
    level: str
    pitch: float
    life: float
    food: float
    air: float
    stuck: float
    speed: float                # target angular speed, zero for static objects
    cooldown: float
    rule: Command
    can_attack: bool
    duration: int

    @property
    def legal_moves(self):
        if self.level != 'clear' or self.phase in ('strike', 'cooldown'):
            return ('keep', 'stay')
        choices = list(MOVES[:4])
        if abs(self.pitch) <= 12:
            for side in ('left', 'right'):
                if self.terrain.clear(side):
                    choices.extend((side, side + '_jump'))
        return tuple(choices)

    def vector(self):
        """Fixed float32 features. Neither absolute coordinates nor lock IDs are model inputs."""
        t, legal = self.terrain, self.legal_moves
        return np.asarray([
            *(self.skill == k for k in SKILLS), *self.box, self.speed / 3,
            self.pitch / 90, self.life / 20, self.food / 20, self.air / 300,
            min(1., self.stuck / 8), self.cooldown / 16, self.duration / 8,
            t.left, t.right, t.path, t.wide, t.landing, t.edge, t.open_below, t.open_side,
            t.detail, self.level == 'caution', self.can_attack,
            self.rule.move == 'forward', self.rule.move == 'forward_jump',
            self.rule.camera[0] / 8, self.rule.camera[1] / 8, self.rule.attack,
            *(m in legal for m in MOVES)
        ], dtype=np.float32)


class TargetControl:
    """One per agent. Predictors can implement reset() for per-track memory."""

    def __init__(self, mode='rule', predictor=None, *, skills=('hunt',), heads=HEADS, shadow=False):
        if mode not in ('rule', 'direct', 'residual'):
            raise ValueError('Expected rule, direct or residual')
        if mode != 'rule' and not callable(predictor):
            raise ValueError('Supply a predictor for direct/residual control')
        skills, heads = frozenset(skills), frozenset(heads)
        if not skills or not skills.issubset(SKILLS) or not heads or not heads.issubset(HEADS):
            raise ValueError('Unknown or empty skills/heads')
        if mode == 'rule' and (predictor is not None or shadow):
            raise ValueError('Rule mode does not use a predictor or shadow')
        self.mode, self.predictor, self.shadow = mode, predictor, shadow
        self.skills, self.heads = skills, heads
        self.key = None

    def reset(self):
        self.key = None
        reset = getattr(self.predictor, 'reset', None)
        if reset is not None:
            reset()

    def select(self, frame, log):
        key = frame.skill, frame.lock
        if self.key != key:
            self.reset()
            self.key = key
        trace = log['control'] = dict(mode=self.mode, shadow=self.shadow, skill=frame.skill,
                                      phase=frame.phase, rule=asdict(frame.rule),
                                      features=frame.vector().tolist(), lock=frame.lock)
        if self.mode == 'rule':
            return Command()
        request = self.predictor(frame)
        if request is None:
            trace['fallback'] = 'abstain'
            return Command()
        if not isinstance(request, Command):
            raise TypeError('Predictor must return Command or None')
        move = request.move if 'move' in self.heads else 'keep'
        camera = request.camera if 'camera' in self.heads else None
        attack = request.attack if 'attack' in self.heads else None
        if move not in frame.legal_moves or (attack is not None and type(attack) is not bool):
            trace['fallback'] = 'invalid_action'
            return Command()
        if camera is not None:
            if (not isinstance(camera, (list, tuple, np.ndarray)) or np.shape(camera) != (2,)
                    or not all(isinstance(x, (int, float, np.number)) and math.isfinite(x) for x in camera)):
                trace['fallback'] = 'invalid_camera'
                return Command()
            camera = tuple(map(float, camera))
        trace['requested'] = asdict(Command(move, camera, attack))
        if attack and not frame.can_attack:
            trace['masked'] = 'attack'
            attack = None
        if camera is not None:
            dp, dy = camera
            if self.mode == 'residual':
                dp += frame.rule.camera[0]
                dy += frame.rule.camera[1]
            # Bound the complete pulse, even when a static skill holds it for eight ticks.
            n = frame.duration
            pitch = max((-60-frame.pitch)/n, min((75-frame.pitch)/n, max(-3., min(3., dp))))
            yaw_limit = min(8., 16. / n)
            camera = (pitch, max(-yaw_limit, min(yaw_limit, dy)))
        if self.shadow:
            return Command()
        return Command(move, camera, attack)


class TorchHeads:
    """Deterministic BC/PPO inference. The model returns four batches of logits."""
    def __init__(self, model, device='cpu'):
        self.model = model.to(device).eval()
        self.device = device

    def reset(self):
        reset = getattr(self.model, 'reset', None)
        if reset is not None:
            reset()

    def __call__(self, frame):
        import torch
        with torch.inference_mode():
            x = torch.as_tensor(frame.vector(), device=self.device).unsqueeze(0)
            outputs = self.model(x)
            if len(outputs) != 4:
                raise ValueError('Expected move, pitch, yaw and attack logits')
            choices = (MOVES, ANGLES, ANGLES, ATTACKS)
            for logits, options in zip(outputs, choices):
                if tuple(logits.shape) != (1, len(options)):
                    raise ValueError('Unexpected target-control head size')
            values = torch.cat(outputs, dim=-1)[0].tolist()
        if not all(math.isfinite(x) for x in values):
            return None
        selected = []
        masks = (frame.legal_moves, ANGLES, ANGLES, ATTACKS if frame.can_attack else ATTACKS[:2])
        for options, legal in zip(choices, masks):
            selected.append(max(legal, key=lambda v: values[options.index(v)]))
            values = values[len(options):]
        move, pitch, yaw, attack = selected
        return Command(move, (pitch, yaw), attack)
