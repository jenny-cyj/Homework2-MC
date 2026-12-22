"""Single-target association for H3. Only RGB boxes and public camera angles."""
import math

import numpy as np

from mc_rl.fast_aim import FastAim
from mc_rl.hunter import choose_prey
from mc_rl.woodland_v4 import angle


def direction(box, state):
    offsets = [math.degrees(math.atan(1.4*(v-.5))) for v in box[:2]]
    return angle(state['yaw']+offsets[0]), state['pitch']+offsets[1]


def appearance(pov,box):
    # Centre patch avoids most background. Colour is a soft cue (damage turns mobs red).
    u,v,w,h = box[:4]
    height,width = pov.shape[:2]
    x0,x1 = np.clip(np.rint([(u-.25*w)*width,(u+.25*w)*width]),0,width).astype(int)
    y0,y1 = np.clip(np.rint([(v-.25*h)*height,(v+.25*h)*height]),0,height).astype(int)
    patch = pov[y0:y1:2,x0:x1:2]
    return patch.mean(axis=(0,1))/255 if patch.size else np.zeros(3)


class MotionPrey:
    """Filter candidates before Hunter's existing aiming, attack and safety checks."""
    def __init__(self, detector):
        self.detector = detector
        self.clear()

    def clear(self):
        self.last = None
        self.speed = 0.

    def candidates(self,pov,threshold):
        boxes = self.detector.candidates(pov,threshold)
        state = self.state
        ordinary = choose_prey(boxes,state['yaw'],self.bearing)
        if self.last is not None and not 0 < state['ticks']-self.last[0] <= 12:
            self.clear()
        if self.last is None:
            selected = ordinary if ordinary and ordinary[4]>=.30 else None
            method = 'start' if selected else 'none'
        else:
            selected = self.match(boxes,pov,state)
            method = ('weak' if selected[4]<.30 else 'match') if selected else 'missing'
        # Suppress empty survey records, but retain misses and competing detections.
        if boxes or self.last is not None:
            self.event = dict(method=method,boxes=boxes,ordinary=ordinary,
                              changed=(list(selected[:5]) if selected else None) !=
                                      (list(ordinary[:5]) if ordinary else None))
        if selected is None:
            return []
        box = list(selected[:5])
        yaw,pitch = direction(box,state)
        size = math.sqrt(box[2]*box[3])
        color = appearance(pov,box)
        if self.last is not None:
            t,y,prev_pitch,prev_size,old = self.last
            measured = angle(yaw-y)/(state['ticks']-t)
            self.speed = .45*self.speed+.55*max(-3.,min(3.,measured))
            # Stabilize noisy centre/scale estimates but follow large jump changes.
            if abs(pitch-prev_pitch)<4:
                pitch = .60*prev_pitch+.40*pitch
            size = .5*prev_size+.5*size
            color = .8*old+.2*color
        self.last = state['ticks'],yaw,pitch,size,color
        return [box]

    def match(self,boxes,pov,state):
        tick,yaw,pitch,size,color = self.last
        dt = state['ticks']-tick
        predicted = yaw + self.speed*min(dt,6)
        best = None
        cost = float('inf')
        for b in boxes:
            if b[4]<.17 or min(b[2:4])<.018 or max(b[2:4])<.04:
                continue
            y,p = direction(b,state)
            dx,dy = abs(angle(y-predicted)),abs(p-pitch)
            scale = abs(math.log(math.sqrt(b[2]*b[3])/size))
            weak = b[4]<.30
            # Allow a larger angular jump at close range, or after a short gap.
            radius = 5+min(14,48*size)+min(8,dt-2)
            if weak:
                radius *= .70
            if dx>radius or dy>radius+5 or scale>(.72 if weak else 1.18):
                continue
            color_gap = float(np.mean(abs(appearance(pov,b)-color)))
            # An animal can reverse after a strike. Keep the last bearing as
            # a second hypothesis and avoid switching on confidence alone.
            lateral = .75*dx+.25*abs(angle(y-yaw))
            score = ((lateral+1.6*dy)/radius+.30*scale+1.2*color_gap+.075*(1-b[4]))
            if score<cost:
                best,cost = b,score
        return best


class TrackedAim(FastAim):
    def __init__(self,trunk,prey):
        super().__init__(trunk,MotionPrey(prey),fine=True,moving=True)

    def forget(self):
        super().forget()
        self.prey.clear()

    def decide(self,pov,s):
        self.prey.state = s
        self.prey.bearing = self.bearing
        self.prey.event = None
        action = super().decide(pov,s)
        self.association = self.prey.event
        return action
