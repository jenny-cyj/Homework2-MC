"""Optional RGB action filter. Only accepts public observations and the proposed action."""
import math
import numpy as np
from mc_rl.day_safety import GroundView
from mc_rl.woodland_v2 import exposed_drop

def wrap(v):
    return (v+180)%360-180

def entry(rgb):
    # Check for an unlit opening with darker ground, not a dim sky alone.
    v=rgb[::5,::5].mean(2)
    mid=v[38:68,38:65]
    near=v[68:88,39:65]
    return bool(np.mean(mid<30)>.68 and np.mean(near<42)>.5 and v.std()>3)

def blank(rgb):
    return float(rgb[280::6,50:455:6].astype(float).std(axis=(0,1)).mean())<2

def cover_side(rgb):
    # Look for a tall, opaque flank instead of running directly at the shooter.
    side=[]
    for x in (slice(0,156),slice(356,None)):
        patch=rgb[60:318:4,x,:].astype(float)
        sky=(patch[:,:,2]>patch[:,:,0]+25)
        solid=(~sky & (patch.mean(2)>18)).mean()
        side.append(solid)
    return (-1 if side[0]>=side[1] else 1),[round(float(i),3) for i in side]

def floor_check(rgb,s):
    if blank(rgb):return "unseen"
    if not 3<=s['pitch']<=16:return "pitch"
    view=GroundView(rgb,lava_rgb=True)
    hazard=view.danger(rgb,s)
    if hazard:return hazard
    if exposed_drop(rgb):return 'ledge'
    patch=rgb[334:490:5,185:320:5].astype(float)
    if patch.mean()<16 or (patch.mean(2)<9).mean()>.35:return "dark_drop"
    if (patch[:,:,2]>patch[:,:,0]+22).mean()>.17:return "blue_gap"
    return "clear"

class Manager:
    def __init__(self,detector,*,interval=6,terrain=None,enabled=True,
                 monsters=True,wolf=True,damage=True,caves=True,bow=None,mining_check=False):
        self.mining_check=mining_check
        self.bow=bow
        self.det=detector
        self.interval=max(1,interval)
        self.terrain=terrain
        self.enabled=enabled
        self.monsters,self.wolf,self.damage,self.caves=monsters,wolf,damage,caves
        self.reset()
    def reset(self):
        if self.bow is not None:self.bow.reset()
        self.hp=None
        self.tick=-1
        self.until=-1
        self.mode=None
        self.cool=-1
        self.next_scan=0
        self.last_visible=-999
        self.ore_review=-99
        self.prev=None
        self.still=0
        self.fail=0
        self.dark=0
        self.hold=-1
    def step(self,rgb,s,cmd,stage,*,emergency=False):
        self.tick+=1
        t=self.tick
        hit=self.hp is not None and s["life"]<self.hp
        self.hp=s["life"]
        log=dict(t=t,enabled=self.enabled,hit=bool(hit),stage=stage,observed=False,
                 detections=[],takeover=False,reason=None,exit=None,safety=None)
        if not self.enabled:return cmd,log
        bow_risk=bool(self.monsters and self.bow is not None and
                      self.bow.check(t,rgb,s,log,emergency or s['air']<300))
        # Never fight the existing air, water, lava or tunnel recovery.
        if emergency or s["air"]<300:
            if self.mode:log["exit"]="water_or_priority"
            self.mode=None
            log["reason"]="defer_recovery"
            if cmd.get("attack"):return dict(cmd,attack=0),log
            return cmd,log
        if self.mode and t>=self.until:
            log["exit"]="no_safe_route" if self.fail>=4 else "recheck"
            self.mode=None
            self.next_scan=t
        closing=bool(cmd.get("forward") and stage not in ("shelter","water","craft","bore"))
        self.dark=self.dark+1 if self.caves and closing and entry(rgb) else 0
        # With focus enabled, inspect the last forward view before the cave turn.
        check_entry=(getattr(self.det,'focus',False) and self.dark==2 and
                     t>=self.cool and not self.mode)
        visible=None
        if self.monsters and (hit or t>=self.next_scan or check_entry) and not blank(rgb):
            if check_entry:log['entry_scan']=True
            boxes=self.det.hostiles(rgb)
            log.update(observed=True,detections=boxes)
            if getattr(self.det,"extra",None):log["dim_rescue"]=self.det.extra
            if getattr(self.det,"fragments",None):log["side_fragments"]=self.det.fragments
            self.next_scan=t+self.interval
            eligible=[(k,q,b) for k,q,b in boxes if k in ("creeper","skeleton","zombie","spider")
                      and q>=.60 and b[3]>=.043 and (k=="skeleton" or b[3]>=.068)]
            # A grayscale ore wall clipped at the top can look like a close skeleton.
            # Only this ambiguous case can wait one tick. Damage, other mobs and
            # exceptionally clear sights keep their usual priority.
            if (self.mining_check and eligible and not hit and not bow_risk and
                    stage in ('bore','coal') and cmd.get('attack') and s['pitch']>=40 and
                    all(k=='skeleton' and q<.80 and b[3]>=.30 and b[1]-.5*b[3]<=.025
                        for k,q,b in eligible) and (np.ptp(rgb[::8,::8],axis=2)<10).mean()>.90):
                if t==self.ore_review+1:
                    log['mining_check']='repeat'
                    self.ore_review=-99
                else:
                    log['mining_check']='pending'
                    self.ore_review=t
                    self.next_scan=t+1
                    eligible=[]
            if eligible:
                visible=max(eligible,key=lambda o:(o[0]=="creeper",o[2][3]*o[1]))
                self.last_visible=t
        threat=visible[0] if visible else ("first_hit" if hit and self.damage else None)
        if not visible and bow_risk:threat="bow_risk"
        if not threat and self.dark>=2 and t>=self.cool:threat="unlit_entry"
        if threat and (not self.mode or (threat=="creeper" and self.mode!="creeper")):
            self.mode=threat
            side,scores=cover_side(rgb)
            log['flank_solidity']=scores
            self.turn=side
            # Positive camera yaw turns right. Move across the line of sight toward cover.
            delta=side*103 if threat in ("skeleton","bow_risk") else side*164
            self.goal=wrap(s["yaw"]+delta)
            self.until=t+({"creeper":49,"zombie":43,"skeleton":39,"bow_risk":39,"unlit_entry":14}.get(threat,26))
            self.prev=None
            self.still=self.fail=0
            self.cool=self.until+45
            log["enter"]=threat
        if self.mode:
            log.update(takeover=True,reason=self.mode)
            dy=wrap(self.goal-s["yaw"])
            dp=9-s["pitch"]
            if abs(dy)>6 or abs(dp)>5:
                log["safety"]="inspect"
                return {"camera":[max(-45,min(45,dp)),max(-67,min(67,dy))],"sneak":1},log
            safety=floor_check(rgb,s)
            if self.terrain is not None:
                # Optional C callback. A clear local view is necessary, never overridden.
                report=self.terrain(rgb,{k:s[k] for k in ('yaw','pitch','air','life')})
                ok=report.get('forward') is True
                log['c_forward']=ok
                if not ok:safety="c_veto"
            pos=(s['x'],s['z'])
            if self.prev:
                self.still=self.still+1 if math.hypot(pos[0]-self.prev[0],pos[1]-self.prev[1])<.045 else 0
            self.prev=pos
            if self.still>=4:safety="blocked"
            log["safety"]=safety
            if safety!="clear":
                self.fail+=1
                self.prev=None
                self.still=0
                self.goal=wrap(s["yaw"]+self.turn*42)
                if self.fail>=4:
                    # Never blindly advance when all views were unsafe.
                    self.until=min(self.until,t+1)
                    return {"sneak":1},log
                return {"camera":[0,self.turn*42],"sneak":1},log
            self.fail=0
            return {"forward":1,"sprint":1},log
        if self.wolf and stage=="hunt" and cmd.get('attack'):
            invalid=blank(rgb)
            wolves=[] if invalid else self.det.wolves(rgb,[(.5,.5,w,w,1.) for w in (.26,.44,.62)])
            log["nonprey"]=wolves
            veto=next((k for k,q,(x,y,w,h) in wolves
                    if q>=.88 and abs(x-.5)<=w*.5+.055 and abs(y-.5)<=h*.5+.055),None)
            if invalid or veto:
                log.update(reason="unseen" if invalid else veto+"_veto",takeover=True)
                return dict(cmd,attack=0),log
        return cmd,log
