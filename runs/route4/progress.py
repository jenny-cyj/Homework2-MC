"""Summarize only completed episodes, even after a machine restart."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
B=D.parent/'bc_512/teacher_v2_trial/games/trained'
lines=['# 已落盘的路线四对照回放','','相同地图种子下出生点可能不同。空位表示尚无完整记录。','','| 任务 | 地图 | BC | 路线四 |','|---|---|---|---|']
for task in ('wood','craft','tools','shelter','survive_day'):
    for seed in [7402,7403]:
        parts=[task,str(seed)]
        for folder in [B if task in ('wood','craft') else D/'bc',D/'prototype']:
            f=folder/f'{task}_{seed}.json'
            if not f.exists():
                parts.append('—')
                continue
            r=json.loads(f.read_text())
            label='成功' if r['success'] else '未达标'
            url=(folder/'replays'/f'{f.stem}.html').relative_to(D.parent)
            parts.append(f"[{label} · {r['score']} 分 · {r['survival_steps']} 刻](../{url})")
        lines.append('| '+' | '.join(parts)+' |')
(D/'progress.md').write_text('\n'.join(lines)+'\n')
