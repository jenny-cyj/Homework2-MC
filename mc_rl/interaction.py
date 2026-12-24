"""H4: bounded RGB combat feedback on top of the frozen H3 controller."""
import math

import cv2
import numpy as np

from mc_rl.fast_aim import STEP, TURN_RATE
from mc_rl.prey_track import TrackedAim, direction
from mc_rl.woodland_v4 import angle


def redness(pov, box):
    """Mean red excess inside the box. Compare to pre-swing colour, even for pigs."""
    x,y,w,h = box[:4]
    height,width = pov.shape[:2]
    crop = pov[max(0,int((y-.4*h)*height)):int((y+.4*h)*height):2,
               max(0,int((x-.4*w)*width)):int((x+.4*w)*width):2]
    if not crop.size:
        return 0.
    return float(crop[:,:,0].mean()-crop[:,:,1].mean())


def drop_hint(pov, u):
    """Small red/pink patch near the last hit, never proof of loot or a kill."""
    r,g,b = pov[::2,::2].astype(np.int16).transpose(2,0,1)
    mask = (r>95)&(r>g+42)&(r>b+28)&(abs(g-b)<32)
    _,_,stats,centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    h,w = mask.shape
    possible = [(abs(x/w-u), x/w) for (_,_,a,b,n),(x,y) in zip(stats[1:],centres[1:])
                if .42<y/h<.94 and abs(x/w-u)<.18 and 12<=n<=600
                and 4<=a<=32 and 4<=b<=32 and .4<a/b<2.5]
    return float(min(possible)[1]) if possible else None


def anchor(s, yaw, size):
    # Rough horizontal position from apparent size, used only during a short gap.
    radius = min(3.,max(.8,.56/max(.1,size)))
    theta = math.radians(yaw)
    return s['x']-radius*math.sin(theta), s['z']+radius*math.cos(theta)


class FeedbackAim(TrackedAim):
    """All movement proposals still go through DayController and SafetyDay."""

    def forget(self):
        super().forget()
        self.holding_attack = False
        self.seen = self.swing_sample = self.impact = None
        self.extensions = 0
        self.engagement_strike = None
        self.pick_until = None

    def decide(self,pov,s):
        self.feedback = []
        self.recovery_camera = None
        now = s['ticks']
        if self.seen:
            tick,box,yaw,pitch,speed = self.seen
            if self.swing_sample:
                start,base = self.swing_sample
                if 2<=now-start<=10:
                    red = redness(pov,box)
                    if red>=30 and red-base>=22:
                        self.impact = (now,anchor(s,yaw,max(box[2:4])))
                        self.feedback.append('red_flash')
                        self.swing_sample = None
                elif now-start>10:
                    self.swing_sample = None
            # Use H3's guarded forward proposal. Only shorten or cancel it below.
            # Let the detector retry every 2 ticks until the bounded search expires.
            self.pickup = 0
            if now-tick<=24 and self.bearing is not None:
                self.misses = 0
            elif now-tick>24:
                self.forget()
                self.scan_left = 6
                self.feedback.append('search_expired')
        action = super().decide(pov,s)
        if self.stage!='hunt' or self.retired or self.hazard:
            return action
        if self.target and self.phase in ('track','close_in','strike','cooldown'):
            box = self.target
            if self.seen and now-self.seen[0]>self.pursuit_step(self.seen[1]):
                self.feedback.append('relocked')
            yaw,pitch = direction(box,s)
            self.seen = (now,box,yaw,pitch,self.prey.speed)
            self.pick_until = None
            if self.phase=='strike':
                self.engagement_strike = now
                self.swing_sample = (now,redness(pov,box))
            if self.impact and now-self.impact[0]<=8:
                # Follow knockback only while the visible box still agrees.
                if abs(angle(yaw-s['yaw']))<20:
                    self.impact = (self.impact[0],anchor(s,yaw,max(box[2:4])))
            if self.tracking>=30 and self.extensions<2 and box[4]>=.30 and (
                    self.engagement_strike is not None and now-self.engagement_strike<=64 or
                    self.impact and now-self.impact[0]<=80):
                self.tracking -= 15  # 120 additional visible ticks per extension
                self.extensions += 1
                self.feedback.append('extend')
        elif self.phase=='pursue' and self.seen and action in ('forward','forward_jump'):
            action = self.recover(pov,s,action)
        return action

    def recovery_yaw_limit(self, box, edge, dt):
        return TURN_RATE

    def recover(self,pov,s,action):
        tick,box,yaw,pitch,speed = self.seen
        now = s['ticks']
        dt = now-tick
        u,v,w,h = box[:4]
        edge = abs(u-.5)+w*.5>.46 or abs(v-.5)+h*.5>.48
        heading = angle(yaw+speed*min(6,dt)-s['yaw'])
        tilt = max(-18,min(18,pitch))-s['pitch']
        self.phase = 'recover_target'
        if self.impact and now-self.impact[0]<=32 and not edge:
            time,(x,z) = self.impact
            a = angle(math.degrees(math.atan2(s['x']-x,z-s['z']))-s['yaw'])
            hint = drop_hint(pov,u)
            if hint is not None:
                self.feedback.append('drop_hint')
            if self.pick_until is None and (hint is not None or
                    (now-time<=16 and abs(heading)<16 and dt>=4)):
                self.pick_until = now+16
                self.feedback.append('possible_kill')
            if self.pick_until and now<self.pick_until and abs(a)<45:
                self.phase = 'seek_drop'
                heading = math.degrees(math.atan(1.4*(hint-.5))) if hint is not None else a
                tilt = 0
                action = 'forward'
        if self.phase=='recover_target':
            if edge:
                self.feedback.append('edge_search')
                # Keep turning toward the last visible side even as it passes behind.
                if dt<=12 and abs(u-.5)>.25:
                    heading = angle(yaw+math.copysign(14,u-.5)-s['yaw'])
            if abs(heading)>12 or edge or (dt>10 and abs(speed)>.5):
                action = 'turn_right' if heading>=0 else 'turn_left'
            else:
                action = 'forward'
        yaw_limit = self.recovery_yaw_limit(box,edge,dt)
        limits = np.array([TURN_RATE,yaw_limit],dtype=np.float32)
        self.recovery_camera = np.clip(np.array([tilt,heading],dtype=np.float32)/STEP,
                                       -limits,limits)
        return action

    def _emit(self,steps,repeat):
        actions = super()._emit(steps,repeat)
        # FastAim holds the attack for up to eight ticks. Recovery can now
        # release and relock within that window. Never resume a released press.
        if self.phase in ('track','close_in','cooldown') and not self.holding_attack:
            actions = [dict(a,attack=0) for a in actions]
        self.holding_attack = bool(actions[-1].get('attack',0))
        if self.recovery_camera is None:
            return actions
        self.mem.ticks -= len(actions)-STEP
        return [dict(a,camera=self.recovery_camera.copy()) for a in actions[:STEP]]
