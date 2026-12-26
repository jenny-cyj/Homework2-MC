"""Optional terrestrial escape. Standard RGB, location, inventory and issued actions only."""
from collections import deque
from math import hypot
from pathlib import Path

import numpy as np
import torch

from mc_rl.day_safety import GroundView
from mc_rl.features import snapshot
from mc_rl.woodland_v2 import exposed_drop


def angle(goal, actual):
    return (goal - actual + 180) % 360 - 180


def opening(rgb):
    # Elevation of the skyline through the middle of a level 130 degree view.
    return sky_score(rgb[144:267,237:275])


def sky_score(patch):
    r,g,b = patch.astype(np.int16).transpose(2,0,1)
    sky = ((b > r+24) & (b > g+12) & (g > 133)) | ((r > 206) & (g > 214) & (b > 226))
    rows = np.flatnonzero(sky.mean(1) > .55)
    if not len(rows):
        return .18
    horizon = rows[-1]+144
    return float(np.clip((horizon-184)/70,0,1))


def passage(rgb):
    """A lit, horizontal lip under an elevated skyline is a plausible step."""
    sky = opening(rgb)
    if not .43 < sky < .94:
        return sky
    offset = 72-70*sky
    a,b = int(256+1.64*offset),int(256+2.38*offset)
    profile = rgb[:,240:272].mean((1,2))
    ledge = profile[a:b].mean()-max(profile[a-12:a-3].mean(),profile[b+3:b+13].mean())
    return 1. if ledge>16 else sky


class EscapeWalk:
    """Use auto in deployment. Forced mode is for a separate ability diagnostic."""
    def __init__(self, base, model=None, *, forced=False, duration=9, revision=3):
        self.base = base
        self.model = torch.jit.load(str(Path(model)),map_location='cpu').eval() if model else None
        self.forced = forced
        self.duration = duration
        self.revision = revision
        self.reset()

    def reset(self):
        self.t = self.stalls = self.age = self.active_ticks = self.remaining = 0
        self.trigger = self.release = self.origin = self.prev = self.last = None
        self.trace = {}
        self.moves = deque(maxlen=8)
        self.attempts = deque(maxlen=26)
        self.feats = np.zeros((4,7),np.float32)
        self.visited = []
        self.scan = deque()
        self.active = self.walking = False
        self.picked = None
        self.veto = np.zeros(4,bool)
        self.start = None
        self.low = 0
        self.surround = deque(maxlen=64)
        self.water_seen = None
        self.last_work = -60
        self.reason = ''
        self.forward_count = 0

    def _before(self,s,rgb):
        if self.prev is not None and self.walking:
            self.moves.append(hypot(s['x']-self.prev['x'],s['z']-self.prev['z']))
            self.attempts.append((s['x'],s['z']))
        else:
            self.moves.clear()
        if self.start is None:
            self.start = s
        stalled = len(self.moves)==8 and sum(self.moves)<.25
        local = (len(self.attempts)==26 and
                 max(hypot(s['x']-x,s['z']-z) for x,z in self.attempts)<2.1)
        safe = s['air']==300 and s['life']>=self.start['life']
        allowed = getattr(self.base,'stage','start') in ('start','explore','search','wood','idle')
        confined = False
        if self.trigger is None and self.t%4==0 and abs(s['pitch'])<2:
            # Revision 5 only limits the passive trigger. A true stall or a
            # looping trajectory still activates the same dry escape policy.
            if self.revision>=5 and GroundView(rgb).water_path():
                self.water_seen=(self.t,s['x'],s['z'])
            # Each sample covers three bearings using the 130 degree sensor.
            for shift in (-136,0,136):
                value = sky_score(rgb[144:267,237+shift:275+shift])
                self.surround.append((self.t,s['x'],s['z'],s['yaw']+shift*.36,value))
            recent=[(y,v) for t,x,z,y,v in self.surround
                    if self.t-t<=40 and hypot(x-s['x'],z-s['z'])<1.75]
            walled=[y for y,v in recent if v<.936]
            confined=(self.t>=32 and self.t-self.last_work>32 and len(walled)>=12 and
                      len(walled)>.78*len(recent) and
                      any(abs(angle(a,b))>129 for a in walled for b in walled))
        if self.water_seen is not None and confined:
            tick,x,z=self.water_seen
            if self.t-tick<=40 and hypot(s['x']-x,s['z']-z)<1.75:
                self.trace['near_water_veto']=True
                confined=False
        if self.trigger is None and safe and (self.forced or (allowed and (stalled or local or confined))):
            self.trigger = self.t
            self.reason = 'forced' if self.forced else ('stalled' if stalled else ('loop' if local else 'enclosed_scan'))
            self.origin = s
            self.active = True
            self.scan.extend(range(4))
            self.low = s['y']
        if self.active:
            self.low = min(self.low,s['y'])
            if not safe:
                self.stop('water_or_damage')
            elif self.active_ticks>=156:
                self.stop('budget')
            elif self.forward_count>=4 or (self.forward_count>=2 and s['y']>=self.low+1.85
                                            and abs(s['y']-round(s['y']))<.02):
                self.stop('motion_recovered')

    def stop(self,why):
        self.active = False
        self.release = self.t
        self.trace['handoff'] = why

    def choose(self,s):
        for i,(dx,dz) in enumerate(((0,1),(-1,0),(0,-1),(1,0))):
            self.feats[i,5] = float(any(hypot(s['x']+dx*1.4-x,s['z']+dz*1.4-z)<.87
                                       for x,z in self.visited))
        if self.model is not None:
            with torch.no_grad():
                logits = self.model(torch.from_numpy(self.feats.copy())[None])[0][0].numpy()
        else:
            f = self.feats
            logits = f[:,0]*.9 - f[:,2]*1.5 + .35*f[:,3] - .45*f[:,5]
        raw = int(logits.argmax())
        mask = self.veto | ((self.feats[:,2]>.71) & (self.revision>=3))
        if mask.all():
            mask = self.veto
        allowed = np.where(mask,-np.inf,logits)
        selected = int(allowed.argmax()) if not self.veto.all() else None
        self.trace.update(repeated_block=bool(mask[raw] and not self.veto[raw]),decision=True, proposed=raw, executed=selected, veto=selected!=raw,
                          mask=mask.tolist(), features=self.feats.tolist(), logits=logits.tolist())
        return selected

    def _bank_drop(self,s,rgb):
        if self.revision<6 or self.water_seen is None or abs(s['pitch'])>2:
            return False
        # Only extend the existing ledge check during a local shoreline escape.
        tick,x,z=self.water_seen
        return (self.t-tick<200 and hypot(s['x']-x,s['z']-z)<10 and
                s['y']>=self.start['y']+.9 and exposed_drop(rgb))

    def _special(self,s,obs,view):
        a = view.action_space.no_op()
        self.active_ticks += 1
        rgb = obs['pov']
        if self.remaining==0 and self.last is not None:
            prev = self.last
            d = hypot(s['x']-prev['x'],s['z']-prev['z'])
            self.feats[:,1] *= .75
            self.feats[:,2] *= .74
            self.feats[self.picked,2] = float(d<.65)
            self.feats[:,3] = np.arange(4)==self.picked
            self.feats[:,4] = np.arange(4)==(self.picked+2)%4
            self.feats[:,6] = float(s['y']-prev['y']>.6)
            self.forward_count = self.forward_count+1 if d>1.25 else 0
            self.visited.append((prev['x'],prev['z']))
            self.last = None
            if d<.65:
                self.stalls += 1
                self.scan.extend((self.picked+j)%4 for j in range(4))
        if self.scan:
            k = self.scan[0]
            if abs(angle(90*k,s['yaw']))<1.5 and abs(s['pitch'])<1.5:
                self.feats[k,0:2] = (passage(rgb) if self.revision>=4 else opening(rgb)),1.
                terrain = GroundView(rgb)
                ledge=self._bank_drop(s,rgb)
                self.veto[k] = terrain.water_path() or terrain.lava() or ledge
                if ledge:
                    self.trace['bank_drop']=k
                self.scan.popleft()
            if self.scan:
                a['camera'] = [-s['pitch'],angle(self.scan[0]*90,s['yaw'])]
                self.trace.update(phase='inspect', toward=self.scan[0])
                return a
        if not self.remaining:
            self.picked = self.choose(s)
            if self.picked is None:
                self.stop('all_unsafe')
                return a
            self.last = s
            self.remaining = self.duration
        turn = angle(self.picked*90,s['yaw'])
        self.trace.update(phase='walk', toward=self.picked)
        if abs(turn)>1. or abs(s['pitch'])>1.:
            a['camera'] = [-s['pitch'],turn]
            return a
        terrain = GroundView(rgb)
        ledge=self._bank_drop(s,rgb)
        if ledge:
            self.trace['bank_drop']=self.picked
        if terrain.lava() or terrain.water_path() or ledge:
            self.trace.update(veto=True, executed=None)
            self.veto[self.picked] = True
            self.remaining = 0
            self.last = None
            return a
        a['forward'] = a['jump'] = 1
        self.remaining -= 1
        return a

    def __call__(self,obs,view):
        s = snapshot(obs)
        self.trace = dict(phase='base',decision=False,veto=False)
        self._before(s,obs['pov'])
        if self.active:
            a = self._special(s,obs,view)
        else:
            a = self.base(obs,view)
            self.trace.update(base_phase=getattr(self.base,'phase',''),stage=getattr(self.base,'stage',''))
        self.trace.update(trigger=self.trigger,release=self.release,reason=self.reason,
                          active=self.active,active_ticks=self.active_ticks)
        if a.get('attack') or a.get('use'):
            self.last_work = self.t
        self.prev = s
        self.walking = any(a.get(k) for k in ('forward','back','left','right'))
        self.t += 1
        return a
