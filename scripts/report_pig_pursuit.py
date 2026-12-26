"""Summarize controlled MineRL runs without inferring kills from swings."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def summarize(path):
    record = json.loads(path.read_text(encoding='utf-8'))
    rows = record['decisions']
    if (record['scene'] != path.stem or record['success'] != (record['pork'] > 0)
            or any(b['tick'] <= a['tick'] for a,b in zip(rows, rows[1:]))):
        raise ValueError(f'Inconsistent trial: {path}')
    hunt = [r for r in rows if r['stage'] == 'hunt']
    phases = Counter(r['phase'] for r in hunt)
    events = Counter(e for r in hunt for e in r.get('feedback', []))
    strikes = [r['tick'] for r in hunt if r['phase'] == 'strike']
    return [path.parent.name, path.stem, record['hunt_start'], record['ticks'],
            record['pork'], int(record['success']), len(strikes),
            strikes[0] if strikes else '', phases['recover_target'],
            phases['pickup'], *(events[e] if hunt and 'feedback' in hunt[0] else ''
                                for e in ('brake','relocked','red_flash'))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folders', type=Path, nargs='+')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('run scene hunt_start ticks pork success strikes first_strike recovery_steps pickup_steps brakes relocks flashes'.split())
    for folder in args.folders:
        paths = sorted(folder.glob('*.json'))
        if not paths:
            raise ValueError(f'No trials: {folder}')
        for trial in paths:
            writer.writerow(summarize(trial))
