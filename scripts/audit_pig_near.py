"""Compare tracking-only pigment proposals. No YOLO or track assignment."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import sys

import numpy as np

from mc_rl.prey_pig import pig_boxes
from scripts.pig_external import external, local, samples
from scripts.prey_u1_eval import match


def audit(frames, table):
    totals = defaultdict(Counter)
    for group, rgb, gt in frames:
        before = pig_boxes(rgb,table,tracking=True)
        after = pig_boxes(rgb,table,tracking=True,follow_near=True)
        row = totals[group]
        row.update(frames=1, targets=len(gt), old=len(before), new=len(after),
                   old_hits=len(gt)-len(match(before,gt)),
                   new_hits=len(gt)-len(match(after,gt)),
                   lost=sum(b not in after for b in before))
    return totals


if __name__ == '__main__':
    data, palette, root = map(Path,sys.argv[1:])
    table = np.load(palette,allow_pickle=False)
    frames = (r for r in external(samples(data)) if r[0].endswith('512'))
    fields = 'group frames targets old new old_hits new_hits lost'.split()
    writer = csv.DictWriter(sys.stdout,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for source in (frames,local(root)):
        for name,counts in sorted(audit(source,table).items()):
            writer.writerow(dict(counts,group=name))
