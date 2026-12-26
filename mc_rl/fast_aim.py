"""Optional repeat-one pursuit controller. Search and all other skills stay at 8 ticks."""
import math

import numpy as np

from mc_rl.agents import TRAIN_REPEAT
from mc_rl.features import EpisodeMemory
from mc_rl.local_chase import PursuitDay

STEP = 2
TURN_RATE = 15.0 / TRAIN_REPEAT
COOLDOWN = 16


def correction(offset, limit=TURN_RATE):
    """Estimate angular error for the square view and limit each tick's slew."""
    degrees = math.degrees(math.atan(1.4 * offset))
    return max(-limit, min(limit, .8 * degrees / STEP))


class TimedMemory(EpisodeMemory):
    """Keep damage decay and stuck checks on their original time scale."""
    def reset(self):
        super().reset()
        self.last_sample = self.last_motion = 0

    def observe(self,state):
        recent, hp = self.damage_recent, self.last_life
        pos, stuck = self.last_pos, self.stuck
        super().observe(state)
        dt = self.ticks - self.last_sample
        if 0 < dt < TRAIN_REPEAT:
            self.damage_recent = recent * (.8 ** (dt / TRAIN_REPEAT)) + max(0,hp-state['life'])
        if pos is not None and self.ticks-self.last_motion < TRAIN_REPEAT:
            self.last_pos, self.stuck = pos, stuck
        else:
            self.last_motion = self.ticks
        self.last_sample = self.ticks


class FastAim(PursuitDay):
    """H1 reconsiders the current command every two ticks. H2 also centers the box."""
    def __init__(self, trunk, prey, fine=False, moving=False):
        if moving and not fine:
            raise ValueError('Moving pursuit requires fine aim')
        self.fine = fine
        self.moving = moving
        super().__init__(trunk,prey)

    def reset(self):
        super().reset()
        self.mem = TimedMemory()
        self.last_attack = -COOLDOWN
        self.last_check = None
        self.aim_camera = None

    def forget(self):
        super().forget()
        self.motion_start = None
        self.motion_ticks = 0

    def __call__(self, observation, env):
        if getattr(env,'action_repeat',1) != 1:
            raise ValueError('FastAim needs action_repeat=1')
        return super().__call__(observation,env)

    def decide(self,pov,s):
        self.aim_camera = None
        self.proposed_move = None
        now = s['ticks']
        if self.last_check is not None and self.dark_steps:
            # GuardedDay will add one for the current observation.
            self.dark_steps -= 1 - min(1,(now-self.last_check)/TRAIN_REPEAT)
        self.last_check = now
        action = super().decide(pov,s)
        if self.phase != 'close_in':
            self.motion_start = None
            self.motion_ticks = 0
        return action

    yaw_correction = staticmethod(correction)
    # Fractions of the box size. Subclasses may narrow the dead zone for
    # close targets where the detected rectangle includes empty corners.
    aim_tolerance = .18
    swing_tolerance = .32
    vertical_bias = 0.

    def pursuit_step(self,box):
        return STEP

    def choose_pursuit(self,s,box):
        # Hunter added one visible decision. Charge only the planned visible ticks.
        self.tracking -= 1 - self.pursuit_step(box)/TRAIN_REPEAT
        u,v,w,h = box[:4]
        dx,dy = u-.5,v-.5
        if self.fine:
            near = max(w,h)>=.20 or (s['pitch']>=14 and max(w,h)>=.125)
            if near:
                dy += self.vertical_bias * h
            yaw = self.yaw_correction(dx) if abs(dx)>max(.018,self.aim_tolerance*w) else 0.
            pitch = 0.
            if (near or abs(dy)>.24) and abs(dy)>max(.018,self.aim_tolerance*h):
                pitch = correction(dy)
                pitch = min(max(0,(75-s['pitch'])/STEP),
                            max(min(0,(-60-s['pitch'])/STEP),pitch))
            # A moving pig can cross the reticle between two fine corrections.
            # Keep centering during the swing, still using Hunter's normal
            # range, strike count and cooldown gates below.
            in_reach = (near and getattr(self.prey,'small_prey',False) is True
                        and self.strikes < 2 and abs(dx) <= self.swing_tolerance*w
                        and abs(dy) <= self.swing_tolerance*h)
            if in_reach:
                self.aim_camera = np.array([pitch,yaw],dtype=np.float32)
            elif yaw or pitch:
                self.phase = 'track'
                self.aim_camera = np.array([pitch,yaw],dtype=np.float32)
                # Request the same guarded movement as a centered distant box.
                # Never inject forward after the parent has checked the terrain.
                if (self.moving and not near and abs(dx)<=.16 and abs(dy)<=.24
                        and -12<=s['pitch']<=50 and box[4]>=.30):
                    self.phase = 'close_in'
                    self.chase_pos = s['x'],s['z']
                    self.proposed_move = ('forward_jump' if self.blocked or max(w,h)<.12
                                          else 'forward')
                    return self._advance(s,self.proposed_move,self.strikes)
                if abs(yaw)>=abs(pitch):
                    return 'turn_right' if yaw>0 else 'turn_left'
                return 'look_down' if pitch>0 else 'look_up'
        strikes, pickup = self.strikes, self.pickup
        action = super().choose_pursuit(s,box)
        cooling = s['ticks']-self.last_attack < COOLDOWN
        if action == 'attack':
            if cooling:
                self.strikes, self.pickup = strikes,pickup
                self.phase = 'cooldown'
                return 'noop'
            self.last_attack = s['ticks']
        elif self.phase == 'close_in':
            return self._advance(s,action,strikes)
        return action

    def _advance(self,s,action,strikes):
        # Count movement and turning together as one step.
        if s['ticks']-self.last_attack < COOLDOWN and strikes >= 2:
            self.chase_pos = None
            self.strikes = strikes
            self.phase = 'cooldown'
            return 'noop'
        self.strikes = 0
        if self.motion_start is None:
            self.motion_start = self.chase_pos
        self.chase_pos = None
        self.motion_ticks += self.pursuit_step(self.target)
        if self.motion_ticks >= TRAIN_REPEAT:
            self.chase_pos = self.motion_start
            self.motion_start = None
            self.motion_ticks = 0
        return action

    def _emit(self,steps,repeat):
        actions = super()._emit(steps,repeat)
        if self.stage!='hunt' or self.phase not in ('track','close_in','strike','cooldown'):
            return actions
        # MacroAgent has already credited the entire queue to its clock.
        duration = self.pursuit_step(self.target)
        self.mem.ticks -= len(actions)-duration
        tick = self.mem.ticks-duration
        clip = []
        for i,base in enumerate(actions[:duration]):
            cmd = dict(base)
            if self.aim_camera is not None:
                cmd['camera'] = self.aim_camera.copy()
            # Preserve the press/release waveform while the prey remains visible.
            # A lost lock or safety override releases immediately.
            if tick+i-self.last_attack < TRAIN_REPEAT:
                cmd['attack'] = 1
            clip.append(cmd)
        return clip
