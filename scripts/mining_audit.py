"""Audit torch demonstrations without mixing teacher results with autonomous runs."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'runs/teacher_v2/ready/manifest.json'
OUT = ROOT/'runs/route4/mining'
KEYS = ('pickaxe','cobble','coal','torch','light')


def audit():
    for demo in json.loads(SOURCE.read_text())['episodes']:
        if '_torch_' not in demo['tag']:
            continue
        source = ROOT / demo['source']
        rows = json.loads((source.parents[1]/'summary.json').read_text())
        row, = [r for r in rows if r['tag'] == source.name]
        stages = row['milestones']
        assert row['task'] == 'torch' and demo['success'] == ('torch' in stages)
        yield dict(tag=demo['tag'], seed=row['seed'], split=demo['split'],
                   **{k: stages.get(k) for k in KEYS}, full=all(k in stages for k in KEYS),
                   stop=row['stop'], life=row['life'], dig_down=row['actions'].get('dig_down', 0),
                   chop=row['actions'].get('chop', 0), source=demo['source'])


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    rows = list(audit())
    with (OUT/'teacher.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'episodes on', len(set(r['seed'] for r in rows)), 'seeds')
    print({k:sum(bool(r[k]) for r in rows) for k in KEYS+('full',)})
