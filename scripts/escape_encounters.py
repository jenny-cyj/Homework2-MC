"""Separate exposure, response and escape. Never infer an attack from a spawn command."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import argparse
import json
from math import atan2, degrees, hypot

from scripts.escape_brief import rows
from scripts.escape_report import write_csv


def encounter_table(folder):
    entries=rows(folder/'episodes.csv')
    cases=defaultdict(list)
    for row in entries:
        cases[row['case']].append(row)
    results=[]
    summary=defaultdict(list)
    for case,group in sorted(cases.items()):
        complete={r['arm'] for r in group}=={'u2','rule','ppo'}
        strict=complete and all(r['review']=='False' for r in group)
        all_hit=strict and all(r['first_hit'] for r in group)
        for r in group:
            p=folder/r['path']
            job=json.loads((p/'spec.json').read_text())
            raw=json.loads((p/'result.json').read_text())
            seq=[json.loads(line) for line in (p/'trace.jsonl').read_text().splitlines()]+[raw['end']]
            hits=[t for t in range(1,len(seq)) if seq[t]['life']<seq[t-1]['life']]
            assert len(hits)==int(r['hits'])
            t=hits[0] if hits else None
            angle=None
            if t:
                a,b=seq[t-1],seq[t]
                dx,dz=b['x']-a['x'],b['z']-a['z']
                if hypot(dx,dz)>.06:
                    angle=round((degrees(atan2(-dx,dz))-a['yaw']+180)%360-180,1)
            category={'sealed':'sealed','off':'off'}.get(job['lane'],'exit')
            if job['kind'] in ('plain','align'):
                category=job['kind']
            after=sum(tick>raw['release'] for tick in hits) if raw['release'] is not None else 0
            item=dict(case=case,arm=r['arm'],seed=r['seed'],group=r['group'],lane=r['lane'],
                      category=category,strict=int(strict),all_hit=int(all_hit),reused=r['reused'],
                      first_hit=t,hit_ticks=' '.join(map(str,hits)),push_relative_yaw=angle,
                      hp_min=raw['min_hp'],trigger=raw['trigger'],hits=len(hits),secondary=max(0,len(hits)-1),
                      hits_after_release=after,stable=raw['stable'],survived=int(raw['alive']),
                      recovery_delay=raw['recovered']-t if raw['recovered'] is not None else None,
                      exit_delay=raw['stable']-t if t and raw['stable'] else None)
            results.append(item)
            if complete:
                for cohort in ['complete']+(['strict'] if strict else [])+(['all_hit'] if all_hit else []):
                    summary[r['group'],category,cohort,r['arm']].append(item)
    write_csv(folder/'encounters.csv',results)
    table=[]
    for (group,category,cohort,arm),sample in sorted(summary.items()):
        exposed=[a for a in sample if a['hits']]
        recovered=[a['recovery_delay'] for a in exposed if a['recovery_delay'] is not None]
        table.append(dict(group=group,category=category,cohort=cohort,arm=arm,n=len(sample),
                          survived=sum(a['survived'] for a in sample),exposed=len(exposed),
                          no_contact_exit=sum(bool(a['stable']) and not a['hits'] and category in ('exit','plain','align') for a in sample),
                          safe_after_hit=sum(bool(a['stable']) for a in exposed),
                          hit_again=sum(a['secondary']>0 for a in exposed),
                          secondary=sum(a['secondary'] for a in exposed),
                          after_release=sum(a['hits_after_release'] for a in exposed),
                          recovered=len(recovered),mean_recovery=round(mean(recovered),1) if recovered else None,
                          low=min(a['hp_min']for a in sample)))
    write_csv(folder/'encounters_summary.csv',table)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    encounter_table(p.parse_args().folder)
