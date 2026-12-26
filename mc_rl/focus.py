"""H5. One active visual track and short, guarded movement around obstacles."""
import math
import numpy as np

from mc_rl.day_safety import GroundView
from mc_rl.fast_aim import STEP, correction
from mc_rl.hunter import choose_prey, prey_size_ok
from mc_rl.interaction import FeedbackAim
from mc_rl.prey_track import MotionPrey, appearance, direction
from mc_rl.woodland_v4 import angle

GAP = 24


class FocusPrey(MotionPrey):
    """Use angular motion, size and a slow colour reference across brief gaps."""

    @property
    def small_prey(self):
        return getattr(self.detector,'small_prey',False) is True

    def clear(self):
        super().clear()
        self.handoff = None
        self.last_width = None
        self.neighbours = []
        self.reference = None
        self.level = None

    def candidates(self, pov, threshold):
        s = self.state
        now = s['ticks']
        if self.last is not None and not 0 < now-self.last[0] <= GAP:
            self.clear()
        if self.last is None and getattr(self.detector, 'acquire_at', None) == .30:
            # Use the same discovery path as Explore until a track exists.
            threshold = .30
        boxes = [b for b in self.detector.candidates(pov,threshold)
                 if b[4]>=.17 and prey_size_ok(b[2],b[3],self.small_prey)]
        box,method = self.select(boxes,pov,s)
        self.event = dict(method=method,competing=len(boxes)>1,
                          rejected=bool(boxes and box is None and self.last is not None))
        if box is None:
            return []
        yaw,pitch = direction(box,s)
        size = math.sqrt(box[2]*box[3])
        colour = appearance(pov,box)
        if self.last is None:
            self.reference = colour
            self.level = pitch
        else:
            tick,y,p,old_size,old_colour = self.last
            if abs(pitch-self.level)>4:
                self.level = pitch
            else:
                self.level = .82*self.level+.18*pitch
            rate = angle(yaw-y)/(now-tick)
            self.speed = .5*self.speed+.5*max(-3.,min(3.,rate))
            size = .50*old_size+.50*size
            # Do not train the coat reference on the red damage overlay.
            if not self.flashing(colour):
                self.reference = .94*self.reference+.06*colour
            else:
                colour = old_colour
            colour = .8*old_colour+.2*colour
        self.neighbours = [direction(b,s) for b in boxes if list(b[:5])!=box and b[4]>=.30]
        self.last_width = box[2]
        self.last = now,yaw,pitch,size,colour
        return [box]

    def select(self, boxes, pov, s):
        hint,self.handoff = self.handoff,None
        if self.last is None and hint is not None and hint[0]==s['ticks']:
            # Explore and the first tracking decision use the very same RGB frame.
            for candidate in boxes:
                if math.dist(candidate[:4],hint[1][:4]) < .005:
                    return list(candidate[:5]),'start'
            return None,'missing'
        ordinary = choose_prey(boxes,s['yaw'],None,small=self.small_prey)
        if self.last is None:
            box = list(ordinary[:5]) if ordinary else None
            method = 'start' if box else 'none'
        else:
            box,method = self.associate(boxes,pov,s)
        return box,method

    def flashing(self, colour):
        return (self.state['ticks']-self.strike<=14 and
                colour[0]-colour[1]>.13 and
                colour[0]-colour[1] > self.reference[0]-self.reference[1]+.07)

    def associate(self, boxes, pov, s):
        tick,yaw,pitch,size,colour = self.last
        gap = s['ticks']-tick
        predicted = yaw+self.speed*min(gap,5)
        radius = 5+min(15,50*size)+min(12,gap-2)
        choices = []
        for b in boxes:
            y,p = direction(b,s)
            dx = min(abs(angle(y-predicted)),abs(angle(y-yaw))+.25*radius)
            dy = abs(p-pitch)
            scale = abs(math.log(math.sqrt(b[2]*b[3])/size))
            weak = b[4]<.30
            gate = radius*(.7 if weak else 1.)
            if dx>gate or dy>gate+5 or scale>(.65 if weak else 1.0):
                continue
            patch = appearance(pov,b)
            flash = self.flashing(patch)
            diff = .7*np.mean(abs(patch-self.reference))+.3*np.mean(abs(patch-colour))
            if not flash and diff>(.31 if gap>4 or weak else .40):
                continue
            # A second animal already visible beside the target must not inherit
            # the lock simply because the target disappears for a few frames.
            old_dist = math.hypot(abs(angle(y-yaw)),dy)
            if self.small_prey and gap<=12 and not flash and self.neighbours:
                # A wide merged box spanning both animals must not update the
                # reference appearance, even if its centre is near the lock.
                if self.last_width and b[2] > 1.55*self.last_width:
                    half = math.degrees(math.atan(.7*b[2]))
                    if abs(angle(y-yaw))<=half and any(
                            abs(angle(y-a))<=half and abs(p-bp)<=half+2
                            for a,bp in self.neighbours):
                        continue
                if any(math.hypot(angle(y-a),p-bp)+1.5 < min(old_dist,math.hypot(dx,dy))
                       for a,bp in self.neighbours):
                    continue
            if gap<=6 and not flash and any(
                    math.hypot(angle(y-a),p-bp)+4 < min(old_dist,math.hypot(dx,dy))
                    for a,bp in self.neighbours):
                continue
            score = (dx+1.35*dy)/radius + .45*scale + (.03 if flash else 1.9*diff)
            if score>(1.30 if weak else 1.85):
                continue
            # If the other animal alone remains at a crossing, wait instead
            # of updating the reference with an unverified overlapping box.
            if (len(boxes)==1 and not flash and gap<=4 and
                    any(math.hypot(angle(y-a),p-bp)<4 and
                        math.hypot(angle(yaw-a),pitch-bp)<6 for a,bp in self.neighbours)):
                continue
            # A slowly changing elevation helps disambiguate side-by-side animals.
            rank = ((dx+.35*dy+2.5*min(4,abs(p-self.level)))/radius
                    +.20*scale+(.03 if flash else 2.3*diff)+.05*(1-b[4]))
            choices.append((rank,list(b[:5])))
        if not choices:
            return None,'missing'
        choices.sort(key=lambda a:a[0])
        if len(choices)>1 and choices[1][0]-choices[0][0]<.07:
            first,second = choices[0][1],choices[1][1]
            if math.dist(first[:2],second[:2])>.065:
                return None,'ambiguous'
        selected = choices[0][1]
        return selected,('weak' if selected[4]<.30 else 'match')


class FocusedAim(FeedbackAim):
    def __init__(self,trunk,prey):
        super().__init__(trunk,prey)
        self.prey = FocusPrey(prey)

    def reset(self):
        super().reset()
        self.serial = 0

    def forget(self):
        super().forget()
        self.lock = None
        self.rise_until = self.side_until = self.climb_until = -1
        self.climbs = 0
        self.flank = None

    def decide(self,pov,s):
        self.prey.strike = self.last_attack
        self.side = None
        self.frame = pov
        previous = self.lock
        try:
            action = super().decide(pov,s)
        finally:
            self.frame = None
        if self.association:
            if self.association['rejected']:
                self.feedback.append('reject_other')
            if self.association['method']=='ambiguous':
                self.feedback.append('ambiguous')
        if self.stage=='hunt' and self.phase=='check_ground' and self.lock is not None:
            self.rise_until = s['ticks']+16
        if previous is not None and self.lock!=previous:
            self.feedback.append('released')
        if self.phase!='close_in' or self.hazard or action not in ('forward','forward_jump'):
            self.side = None
        elif self.side:
            self.feedback.append('flank')
        return action

    def chase(self,s,box):
        # Hunter calls this before DayController, SafetyDay and MemoryDay vetoes.
        if self.lock is None:
            self.serial += 1
            self.lock = self.serial
            self.feedback.append('acquire')
        elevated = box[1]<.40 and abs(box[0]-.5)<.145 and box[4]>=.30
        if (self.previous=='look_level' and s['ticks']<=self.rise_until and
                elevated and abs(s['pitch'])<=10 and self.climbs<2):
            self.climbs += 1
            self.sightings.clear()
            self.rise_until = -1
            self.feedback.append('climb_try')
            self.climb_until = s['ticks']+8
        return super().chase(s,box)

    def choose_pursuit(self,s,box):
        if (self.climbs and s['ticks']<self.climb_until and abs(s['pitch'])<=10
                and abs(box[0]-.5)<.18 and box[1]<.44 and box[4]>=.30):
            self.tracking -= 1-STEP/8
            self.phase = 'close_in'
            self.aim_camera = np.array([0.,correction(box[0]-.5)],dtype=np.float32)
            self.chase_pos = s['x'],s['z']
            self.proposed_move = 'forward_jump'
            return self._advance(s,self.proposed_move,self.strikes)
        action = super().choose_pursuit(s,box)
        if (self.phase!='close_in' or action not in ('forward','forward_jump')
                or abs(s['pitch'])>10 or box[4]<.30):
            return action
        # First try the normal single step jump. If it failed twice, try one
        # short diagonal before the existing four-blocked-steps cutoff.
        if self.blocked>=2 and self.flank is None:
            self.flank = 'left' if box[0]<.5 else 'right'
            self.side_until = s['ticks']+8
        if self.flank and s['ticks']<self.side_until:
            half = self.frame.shape[1]//2
            sector = self.frame[:,:half] if self.flank=='left' else self.frame[:,half:]
            side = GroundView(sector)
            if (not side.danger(sector,s) and not side.water[side.water.shape[0]//2:].any()
                    and not side.hot[side.hot.shape[0]//2:].any()):
                self.side = self.flank
        return action

    def _emit(self,steps,repeat):
        actions = super()._emit(steps,repeat)
        if self.side and all(a.get('forward') for a in actions):
            for a in actions:
                a[self.side] = 1
        return actions
