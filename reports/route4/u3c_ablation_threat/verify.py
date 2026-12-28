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
