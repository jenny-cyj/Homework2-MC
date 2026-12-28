"""Offline integrity checks. Requires only Python's standard library."""
import csv
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
rows=read("episodes")
by={(x["arm"],x["seed"]):x for x in rows}
assert len(rows)==len(by)
for r in read("../u3c_v51/episodes"):
    x=by["Full",r["seed"]]
    assert x["steps"]==r["survival_steps"] and x["day"]==r["completed_day"]
    assert x["meat"]==r["first_meat"]
    for k in ("log","wooden_sword","wooden_pickaxe","cobblestone","coal","torch","torch_placed","cooked","frames"):
        assert x[k]==r[k],(k,x,r)
dur={}
for r in read("skills"):
    k=r["arm"],r["seed"]
    dur[k]=dur.get(k,0)+int(r["ticks"])
assert dur=={k:int(x["observed"]) for k,x in by.items()}
for a in read("totals"):
    games=[x for x in rows if x["arm"]==a["arm"]]
    assert len(games)==int(a["completed"])
    if games:assert median(int(x["steps"]) for x in games)==float(a["median_steps"])
    assert sum(int(x["day"]) for x in games)==int(a["days"])
    assert sum(int(x["hp_drop_ticks"]) for x in games)==int(a["hp_drop_ticks"])
    for k in ("log","wooden_sword","wooden_pickaxe","meat","cobblestone","coal","torch","torch_placed","cooked"):
        assert sum(x[k]!="" for x in games)==int(a[k])
for r in read("pairs"):
    a,b=(by[r[k],r["seed"]] for k in ("left","right"))
    for k in ("steps","day","hp_drop_ticks"):assert int(a[k])-int(b[k])==int(r[k])
    for k in ("meat","log","coal","torch","wooden_pickaxe"):assert (a[k]!="")-(b[k]!="")==int(r[k])
    assert float(r["spawn_distance"])==round(sum((float(a["spawn_"+k])-float(b["spawn_"+k]))**2 for k in 'xyz')**.5,2)
probes=read("public_boxes")
for r in probes:
    assert int(r["pred"])==int(r["match"])+int(r["fp"])
    assert int(r["boxes"])==int(r["match"])+int(r["miss"])
for view in ("public","tiles"):
    assert sum(int(r["boxes"]) for r in probes if r["view"]==view)==59
assert len(read("wolf_probe"))==8
assert len(read("local_probe"))==60
arena=read("arena")
for scene in set(r["scene"] for r in arena):
    pair=[r for r in arena if r["scene"]==scene]
    assert sorted(r["mode"] for r in pair)==["off","on"]
    for r in pair:
        assert int(r["safe_move_ticks"])<=int(r["takeovers"])<=int(r["ticks"])
        assert len(r["trace_sha256"])==64
print(len(rows),"episodes,",len(arena)//2,"controlled pairs, 28 public images, 30 local probes OK")
pilots={r['scene']:r for r in read("wolf_pilot")}
assert int(pilots['pack']['blocked'])==6 and int(pilots['control']['blocked'])==0
assert all(int(r['requests'])==6 and float(r['hp_min'])==20 and len(r['trace_sha256'])==64 for r in pilots.values())
veto=read('wolf_replay')
for target,n,blocked in [('pack',18,18),('control',18,0),('pig',28,0),('chicken',3,0),
                         ('sheep',9,0),('cow',27,0),('horse',9,0),('scenery',40,0)]:
    sample=[r for r in veto if r['target']==target]
    assert len(sample)==n and sum(int(r['blocked']) for r in sample)==blocked
assert sum(r['request_tick']==r['replay_tick'] and r['target'] in {'cow','sheep','pig','chicken'} for r in veto)==45
bows=read('bow_eval')
assert len(bows)==len({r['tick'] for r in bows})==36
assert sum(bool(r['reference_bow_x']) for r in bows)==27
assert sum(int(r['hint_in_band']) for r in bows)==20
for r in bows:
    assert not int(r['y8_trigger'])
    if r['bow_x']:assert abs(int(r['reference_bow_x'])-int(r['bow_x']))<=52
    assert bool(r['bow_x'])==bool(int(r['hint_in_band']))
print("2 pilot trials, 152 veto probes, 36 dim observations OK")
extra=read('bow_final')
assert [list(r.values())[:7] for r in extra]==[list(r.values()) for r in bows]
assert {int(r['tick']) for r in extra if r['extra_score']}=={8686,8687,8784,8790}
assert all(r['reference_bow_x'] and float(r['extra_score'])>=.60 for r in extra if r['extra_score'])
low=read('low')
sample=[r for r in low if not r['source'].startswith('shade/')]
assert len(sample)==101 and len({r['source'] for r in sample})==21
assert not any(r['extra'] for r in sample)
trials=read('arena2')
runs={(r['suite'],r['scene'],r['mode']):r for r in trials}
assert len(runs)==len(trials)
for r in trials:
    assert len(r['digest'])==64
    assert int(r['safe_forward'])<=int(r['takeovers'])<=int(r['ticks'])
    assert int(r['attacks_blocked'])<=int(r['requested'])
    if r['mode']=='off':assert not int(r['takeovers'])
for suite,hits in [('stress',(2,1)),('ready',(1,0)),('shade',(2,1)),('night',(2,0))]:
    pair=[runs[suite,'archer',k] for k in ('off','on')]
    assert tuple(int(x['hit_ticks']) for x in pair)==hits
    assert all(int(x['ticks'])==144 and int(x['same_start'])==1 for x in pair)
assert runs['night','archer','on']['first_dim']=='5'
assert runs['shade','archer','on']['skeleton']=='89'
assert runs['stress','close','on']['unseen']=='6'
assert runs['trial','close','on']['muzzle']=='1'
assert runs['trial','close','on']['hold']=='5'
assert all(runs[s,'ewe','on']['attacks_blocked']=='0' for s in ('ready','trial','angled'))
print(len(trials),'additional arena runs and',len(low),'low-light probes OK')
more=read('arena3')
bycase={(r['suite'],r['scene']):r for r in more}
assert len(more)==len(bycase)==8
for name in ('tilt','reverse'):
    a,b=[bycase[name,k] for k in ('close','ewe')]
    assert int(a['requested'])==int(b['requested'])==6
    assert a['first_intervention']=='15' and a['tilted']=='1' and a['hold']=='5'
    assert a['attacks_blocked']=='6' and b['attacks_blocked']=='0'
ticks=read('archer_ticks')
assert len(ticks)==1728
for r in trials+more:
    if r['scene']!='archer':continue
    q=[v for v in ticks if v['suite']==r['suite'] and v['mode']==r['mode']]
    assert [int(v['t']) for v in q]==list(range(144))
    assert sum(float(v['hp'])>float(v['after']) for v in q)==int(r['hit_ticks'])
    assert min(float(v['after']) for v in q)==float(r['min_hp'])
    assert next((v['t'] for v in q if v['dim_view']),'')==r['first_dim']
print('8 additional stress runs and 1728 archer ticks OK')

# Match every seed, duration and observed inventory transition.
assert len(rows)==30 and len(by)==30
seeds={'11','23','47','83','149','211','307','401','503','607'}
arms=['Full','Rule','Heuristic']
assert set(by)=={(a,b) for a in arms for b in seeds}
assert {(r['left'],r['right'],r['seed']) for r in read("pairs")}=={
    (a,b,s) for i,a in enumerate(arms) for b in arms[i+1:] for s in seeds}
elapsed={}
for r in read('skills'):
    k=r['arm'],r['seed'],r['stage']
    elapsed[k]=elapsed.get(k,0)+int(r['ticks'])
def index_records(table):
    records=read(table)
    idx={(r['arm'],r['seed']):r for r in records}
    assert len(idx)==len(records)
    return idx
hunt=index_records('huntlog')
incidents=index_records('incidents')
assert hunt.keys()==by.keys()
assert incidents.keys()=={k for k,r in by.items() if int(r['hp_drop_ticks']) or not int(r['day'])}
for k,r in by.items():
    q=hunt[k]
    assert q['meat_tick']==r['meat']
    assert int(q['bursts'])<=int(q['attacks'])<=int(q['hunt_ticks'])
    for stage in ('hunt','water','rescue'):
        assert int(q[stage+'_ticks'])==elapsed.get((*k,stage),0)
    if q['previous_hunt_attack']:
        assert int(q['meat_tick'])-int(q['previous_hunt_attack'])==int(q['ticks_since_attack'])>0
    if k in incidents:
        i=incidents[k]
        assert i['hp_drop_ticks']==r['hp_drop_ticks'] and len(i['log_sha256'])==64
        assert bool(i['death'])==bool(1-int(r['day']))
print('30 hunt summaries, skill durations and',len(incidents),'damage records OK')
for name in ('veto_checks','profile_replay'):
    data=read(name)
    assert len(data)==len(set((x['source'],x['subject'],x['request_tick']) for x in data))
    crops=[r for r in data if r['subject'] in ('cow','pig','chicken','sheep')]
    assert len(crops)==67 and sum(r['request_tick']==r['saved_tick'] for r in crops)==45
    assert all(r['new_denied']=='0' for r in crops)
    assert all(r['new_denied']=='0' for r in data if r['subject']=='ewe')
    key='stress_off' if name=='veto_checks' else 'oblique_on'
    trial=[r for r in data if r['source']==key and r['subject']=='close']
    assert len(trial)==6 and trial[0]['old_denied']=='0' and all(r['new_denied']=='1' for r in trial)
a=read('face_audit')
assert sum(int(r['images']) for r in a)==5665
assert all(int(r['proposed'])==len(r['ticks'].split()) for r in a+read('face_scenes'))
mine=read('mine_scan')
assert len(mine)==154 and sum(x['arm']!='Pilot' for x in mine)==149
assert sum(float(x['top_score'])>=.6 for x in mine)==1
assert all(len(x['sha256'])==64 for x in mine)
compare=read('review10')
pilot=[x for x in compare if x['source']=='Pilot' and x['tick']=='2022'][0]
assert pilot['mining_check']=='pending' and pilot['off_reason']=='skeleton'
assert pilot['action']==pilot['followup']=='1'
assert {x['tick'] for x in compare if x['edge_score']}=={'9142','9144'}
assert {x['tick'] for x in compare if x['extra']=='water_gray'}=={'8802','9070'}
assert not any(x['extra'] for x in compare if x['source']=='607control')
print('Wolf first strikes, dim skeleton cues and ore regression OK')
for r in read('arena4'):
    assert r['mode']=='on'
    if r['scene']=='archer':
        tt=[t for t in read('focus_ticks') if r['suite']==t['suite']]
        assert [int(t['t']) for t in tt]==list(range(144))
        assert int(r['hit_ticks'])==sum(float(t['after'])<float(t['hp']) for t in tt)
        assert float(r['min_hp'])==min(float(t['after']) for t in tt)
        assert r['first_dim']==next((t['t'] for t in tt if t['dim_view']),'')
    else:
        assert int(r['requested'])==6 and not int(r['unseen'])
        assert int(r['attacks_blocked'])==sum(int(r[key]) for key in ('near','wolf','hold','muzzle','tilted','profile','oblique'))
print(len(read('arena4')),'final fixtures verified')

a4=read('arena4')
assert len(a4)==len({(x['suite'],x['scene']) for x in a4})==14
assert len(read('focus_ticks'))==864
for r in read('durations'):
    values=[elapsed.get((r['arm'],s,r['stage']),0) for s in seeds]
    assert sum(values)==int(r['ticks']) and int(r['all_games'])==10
    assert median(values)==float(r['median_including_zeros'])
    nonzero=[v for v in values if v]
    assert len(nonzero)==int(r['active_games'])
    if nonzero:assert median(nonzero)==float(r['median_active'])
for x in read("review9"):
    y=next(row for row in compare if all(row[k]==x[k] for k in ('source','tick')))
    if y['edge_score']:
        assert x['score']==y['edge_score'] and x['extra']=='stretch'
    else:assert x['score']==y['score']
print("14 additional fixtures, 864 trajectory rows, all stage summaries OK")

rule=read("rule_probes")
assert len(rule)==sum(int(q["attacks"]) for q in hunt.values() if q["arm"]=="Rule")
assert sum(int(r['first']) for r in rule)==18 and all(r['denied']=='0' for r in rule)
assert sum(r['tick']==r['frame'] for r in rule)==7
assert all(abs(int(r['tick'])-int(r['frame']))<=3 for r in rule)
rgb=read('rgb_comparison')
for fixture in read('rgb_scenes'):
    scans=[r for r in rgb if r['suite']==fixture['suite']]
    assert len(scans)==len({r['tick'] for r in scans})>0
    assert all(len(r['png_sha256'])==64 and abs(float(r['logged'])-float(r['focus']))<.0001 for r in scans)
    assert next((r['tick'] for r in scans if float(r['logged'])>=.6),'')==fixture['skeleton']
print(len(rule),'Rule attack steps and',len(rgb),'lossless inputs OK')
