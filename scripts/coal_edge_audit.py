"""Offline exploration hint only. Never submit these boxes to the mining skill."""
import cv2,sys,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mc_rl.coal_vision import _candidate,detect_filtered

from mc_rl.coal_scan import edge_hint as hint

def run(root):
    cv2.setNumThreads(1)
    paths=[root/row['frame'].replace(chr(92),'/') for row in csv.DictReader((root/'scores.csv').open())
           if row['frame'].startswith('tools_') and .5<=float(row['peak'])<.8]
    for folder in ('controlled/gravel','holdout/bare'):
        paths.extend((root/folder).glob('*.png'))
    for group in ('crack_live','crack_near'):
        for mat in ('gravel','stone'):
            paths.extend((root.parent/group/mat).glob('*.png'))
    results={}
    for path in paths:
        hit=hint(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB))
        if hit:
            results[path.relative_to(root.parent).as_posix()]=hit
    (root/'edge.json').write_text(json.dumps(results,indent=2))
    print(results)

if __name__=='__main__':
    run(Path(sys.argv[1]))
