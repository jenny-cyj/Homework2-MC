"""Tabulate full traces with evidence and explicit unknown-screen vetoes."""
import hashlib,csv,sys,json
from collections import Counter
from pathlib import Path
def analyze(folder):
    read=lambda name:json.loads((folder/name).read_text())
    report=read('summary.json')
    rows=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
    assert len(rows)==report['ticks'] and all(x['t']==i and (folder/f'{i:05}.jpg').is_file() for i,x in enumerate(rows))
    assert all(x['after']==y['hp'] for x,y in zip(rows,rows[1:]))
    assert sum(x['hp']>x['after'] for x in rows)==report['hit_ticks']
    assert min(x['after'] for x in rows)==report['min_hp']
    assert all(not x['issued'].get('forward') or x['gate'].get('safety')=='clear' or not x['gate'].get('takeover') for x in rows if x['gate'].get('reason') in ('skeleton','first_hit','bow_risk','creeper','zombie','unlit_entry'))
    take=[x for x in rows if x['gate'].get('takeover')]
    assert len(take)==report['takeovers']
    ask=[x for x in rows if x['requested'].get('attack')]
    denied=[x for x in ask if not x['issued'].get('attack')]
    assert len(denied)==report['attacks_blocked']
    blocked=Counter(x['gate'].get('reason') for x in denied)
    def first(f):
        return next((x['t'] for x in rows if f(x)),'')
    report.pop('end_xyz')
    report.update(suite=folder.parent.parent.name,first_hit=first(lambda x:x['hp']>x['after']),
        first_intervention=take[0]['t'] if take else '',reason=take[0]['gate']['reason'] if take else '',
        skeleton=first(lambda x:any(k=='skeleton' and q>=.60 and b[3]>=.043 for k,q,b in x['gate'].get('detections',[]))),
        first_dim=first(lambda x:x['gate'].get('dim_rescue')),defer=sum(x['gate'].get('reason')=='defer_recovery' for x in rows),
        bow_hint=first(lambda x:x['gate'].get('bow_hints')),
        safe_forward=sum(bool(x['issued'].get('forward')) and x['gate'].get('safety')=='clear' for x in rows),
        requested=len(ask),unseen=blocked['unseen'],near=blocked['near_nonprey'],wolf=blocked['wolf_veto']+blocked['wolf_pilot'],
        hold=blocked['wolf_hold'],muzzle=blocked['muzzle_veto'],tilted=blocked['tilted_veto'],profile=blocked['profile_veto'],oblique=blocked['oblique_veto'],digest=hashlib.sha256((folder/'trace.jsonl').read_bytes()).hexdigest())
    return report,rows
def main():
    root=Path(sys.argv[1])
    writer=None
    for suite in sys.argv[2:]:
        for scene in sorted((root/suite).glob('*')):
            if not scene.is_dir():continue
            runs=[analyze(scene/m) for m in ('off','on') if (scene/m/'summary.json').exists()]
            same=False
            if len(runs)==2:
                a,b=(r[1] for r in runs)
                same=all(a[0][k]==b[0][k] for k in ('xyz','air','hp','pitch','yaw'))
                assert all(x['requested']==y['requested'] for x,y in zip(a,b))
            for report,rows in runs:
                report['same_start']=int(same)
                if not writer:
                    writer=csv.DictWriter(sys.stdout,fieldnames=list(report),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(report)
if __name__=='__main__':main()
