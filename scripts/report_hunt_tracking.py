"""Build a synchronised local review page for annotated RGB tracking probes."""
import csv
import json
import os
import shutil
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.cache_hunt_detections import CACHE, trials, read
from scripts.score_hunt_tracking import HERDS


def main():
    paths = {p.name:p for p,_ in trials()}
    paths.update({Path(name).name:CACHE.parent.parent/'aim'/name for name,*_ in HERDS})
    data = []
    for table in ('losses','herd'):
        with (CACHE/(table+'.csv')).open(encoding='utf-8-sig') as source:
            for item in csv.DictReader(source):
                name = item['trial']
                frames = read(CACHE/(name+'.tracks.json'))
                tick = int(item['t'])
                window = [r for r in frames if abs(r['t']-tick)<=16]
                folder = paths[name]
                # Herd clips live outside the nav HTTP root. Export only the
                # short reviewed windows, never expose the whole aim directory.
                dest = CACHE/'herds'/name if table=='herd' else folder
                dest.mkdir(exist_ok=True,parents=True)
                for frame in window:
                    path = folder/(str(frame['t'])+'.png')
                    if not path.is_file():
                        raise FileNotFoundError((name,frame['t']))
                    if dest!=folder:
                        shutil.copyfile(path,dest/path.name)
                data.append(dict(item,frames=window,folder=os.path.relpath(dest,CACHE)))
    if len(data)!=38+sum(len(marks) for _,_,marks in HERDS):
        raise ValueError('Incomplete probe data')
    template = Path(__file__).with_name('hunt_tracking.html').read_text()
    (CACHE/'index.html').write_text(template.replace('/*DATA*/',json.dumps(data).replace('<',r'\u003c')))


if __name__=='__main__':
    main()
