"""Attach per-instance only. Keep the original day planner and frozen weights."""
from contextlib import contextmanager
import json
import numpy as np

def _plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))

@contextmanager
def attach(agent,manager,stream):
    """Enter after enabling V5.1, before the evaluated call. Leave before agent.close()."""
    day=getattr(agent,'_day',agent)
    original=day._next
    saved=vars(day).get('_next')
    if getattr(original,'threat_hook',False):raise RuntimeError('duplicate manager')
    def filtered(obs,env,s):
        if s['ticks']==0:manager.reset()
        terrain=getattr(day,'terrain',None)
        priority=(day.swimming or day.tunnel_exit is not None or s['air']<300 or
                  getattr(terrain,'mode',None)=='water' or bool(getattr(terrain,'hot',False)))
        # Let the primary scheduler respond to emergencies. Do not advance an
        # interrupted child or consume more of its open-loop action sequence.
        active=manager.enabled and manager.mode and manager.tick+1<manager.until and not priority
        if active:
            day.floor_lamp=False
            requested={}
        else:
            requested=original(obs,env,s)
        stage=day.stage
        issued,log=manager.step(obs['pov'],s,requested,stage,emergency=bool(priority))
        if log['takeover'] and manager.mode:
            if 'enter' in log:day._interrupt('threat_'+log['enter'])
            day._stage('threat',manager.mode)
            day.pending='forward' if issued.get('forward') else 'sneak'
            day.floor_lamp=False
        elif requested.get('attack') and not issued.get('attack'):
            day.pending='noop'
        day.trace['threat']=log
        stream.write(json.dumps(dict(t=s['ticks'],hp=s['life'],air=s['air'],stage=stage,
            requested=requested,issued=issued,gate=log),default=_plain,separators=(',',':'))+'\n')
        if log['takeover'] or s['ticks']%100==0:stream.flush()
        return issued
    filtered.threat_hook=True
    day._next=filtered
    try:yield agent
    finally:
        if saved is None:del day._next
        else:day._next=saved
        stream.flush()
