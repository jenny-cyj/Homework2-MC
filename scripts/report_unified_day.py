"""Read-only rollup of the A/B/C queue. Show live ticks separately from finished trials."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

NAMES = {'A':'原版 guard','B':'U1 关闭采矿','C':'U1 规则采矿','U':'U2 动态调度'}
STAGES = {'wood':'采木','craft':'合成','hunt':'狩猎','explore':'探索','site':'选址',
          'mine':'采矿','eat':'进食','shelter':'庇护','surface':'上浮','rescue':'脱险','inside':'已封顶'}
METRICS = {'log':'原木', 'crafting_table':'工作台','tools':'两件工具','meat':'获肉','ate':'进食',
           'coal':'煤','torch':'火把','torch_placed':'照明','sealed':'封顶'}


def read(file):
    return json.loads(file.read_text())


def report(dest):
    plan = read(dest/'plan.json')
    running = read(dest/'running.json')
    current = {(x['arm'],x['seed']):x for x in running['jobs']}
    rows, final = [], []
    for seed in plan['seeds']:
        for arm in plan['arms']:
            folder = dest/f'{arm}_{seed}'
            data = {}
            if (folder/'result.json').exists():
                data = read(folder/'result.json')
                status = '生存全天' if data['completed'] else ('死亡' if not data['alive'] or data['life']<=0 else '提前结束')
                final.append((arm,data))
            elif (arm,seed) in current:
                progress = folder/current[arm,seed]['attempt']/'progress.json'
                if progress.exists():
                    data = read(progress)
                    status = '运行中' if time.time()-progress.stat().st_mtime < 120 else '等待进度'
                else:
                    status = '启动中'
                if time.time()-running['updated']>60:
                    status = '队列心跳超时'
            else:
                status = '异常退出' if (folder/'failed').exists() else '排队'
            first = data.get('first',{})
            stage = data.get('stage','—')
            stage = '已封顶' if data.get('phase')=='inside' else STAGES.get(stage,stage)
            achieved = '、'.join(label for k,label in METRICS.items() if k in first)
            rows.append(f"| {seed} | {arm} | {status} | {data.get('ticks','—')} | {stage} | "
                        f"{data.get('life','—')} | {data.get('min_hp','—')} | {achieved or '—'} |")
    lines = ['# 自然地图全天生存对照', '',
             f"已结束 **{len(final)}/{len(rows)}** 局。更新时间 {datetime.now():%Y-%m-%d %H:%M:%S}。", '',
             '各组均为空手出生，使用 512 × 512 画面，每刻执行一次动作，无专家接管。生存全天要求达到 23800 刻，结束时仍存活且生命大于零。','',
             '## 已结束的局','',
             '| 组别 | 完成局数 | 生存全天 | 最低生命均值 | '+' | '.join(METRICS.values())+' |',
             '|---|'+'---:|'*(3+len(METRICS))]
    for arm in plan['arms']:
        group = [r for a,r in final if a==arm]
        n = len(group)
        counts = [str(sum(r['completed'] for r in group)),f"{sum(r['min_hp'] for r in group)/max(1,n):.1f}"]
        counts += [str(sum(k in r['first'] for r in group)) for k in METRICS]
        lines.append(f'| {arm} {NAMES[arm]} | {n} | '+' | '.join(counts if n else ['—']*len(counts))+' |')
    lines += ['', '技能列为完成该项的局数。各组在同一种子上的出生坐标可能不同，详见 [逐局数据](results.csv)。',
              '', '## 逐局进度','', '| 种子 | 组别 | 状态 | 游戏刻 | 当前或结束阶段 | 生命 | 最低生命 | 已完成 |',
              '|---|---|---|---:|---|---:|---:|---|', *rows, '',
              '技能完成以背包、进食、放置事件和竖井封顶观测为准。死亡分类为推测。避险次数按可识别的干预决策计，各版本频率和日志不同，不能直接对比次数。']
    with (dest/'results.tmp').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['arm','version','seed','x','y','z','ticks','completed','min_hp','life','food','death_estimate',
                         'day_task_score',*['first_'+k for k in METRICS],'stage_ticks','safety_decisions'])
        for a,r in final:
            writer.writerow([a,r['version'],r['seed'],*r['spawn'],r['ticks'],r['completed'],r['min_hp'],r['life'],
                             r['food'],r['death_estimate'],r['score'],*[r['first'].get(k,'') for k in METRICS],
                             json.dumps(r['stage_ticks']),json.dumps(r['safety_decisions'])])
    (dest/'results.tmp').replace(dest/'results.csv')
    (dest/'STATUS.tmp').write_text('\n'.join(lines)+'\n')
    (dest/'STATUS.tmp').replace(dest/'STATUS.md')
    return len(final)==len(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    while not report(args.dest) and args.watch and not (args.dest/'batch.exit').exists():
        if time.time()-(args.dest/'running.json').stat().st_mtime > 600:
            break
        time.sleep(15)
