"""Curate verified skill demonstrations and report train/validation action coverage."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mc_rl.macros import MACROS
from mc_rl.imitation import load_demos
from survive_day.constants import EVAL_SEEDS
from mc_rl.tasks import get_task
from scripts.collect_key_demos import atomic_npz

CORE=('vec','pov','mask','labels','groups')
CRITICAL=('chop','craft_planks','craft_stick','craft_table','place_table','craft_sword',
          'craft_pickaxe','equip_sword','equip_pickaxe','attack','equip_meat','eat',
          'dig_down','seal_above','craft_torch','place_torch')


def select_samples(data, result):
    n=len(data['labels'])
    if result['goal_met']:
        return np.ones(n,dtype=bool), []
    # Retain a short real-state context around confirmed primitive effects,
    # never the full wandering/stuck tail of a failed episode.
    keep=np.zeros(n,dtype=bool)
    important=np.isin(data['labels'],[MACROS.index(k) for k in CRITICAL
                                     if k not in ('chop','attack','dig_down','seal_above')])
    for i in np.flatnonzero(data['effects'] & important):
        keep[max(0,i-12):min(n,i+5)]=True
    # Also preserve demonstrated recovery from low oxygen, if the teacher
    # then moved >=3 horizontal blocks (distance lower bound) or rose >=2
    # vertical blocks and maintained normal air for six decision states.
    recoveries=[]; start=None
    for i,v in enumerate(data['vec']):
        if start is None and v[3] < 290/300:
            start=i
        if start is not None and i>=start+6 and np.all(data['vec'][i-5:i+1,3]>=290/300):
            moved=abs(float(v[10]-data['vec'][start,10]))*32>=3
            rose=float(v[9]-data['vec'][start,9])*8>=2
            if (moved or rose) and v[0]>0:
                keep[max(0,start-3):i+1]=True
                recoveries.append({'start':start,'end':i})
                start=None
    # Never label the fatal or major-fall transition as a useful primitive.
    # Digging alone is also insufficient evidence of a safe shelter: failed
    # shelter episodes require a verified recovery, not just downward motion.
    life=data['vec'][:,0]
    final_life=float(result.get('life',life[-1]*20))/20
    next_life=np.r_[life[1:],final_life]
    keep &= (next_life>0) & (life-next_life<3/20)
    return keep,recoveries


def split_counts(data):
    return {name:dict(Counter(MACROS[int(i)] for i in data['labels'][sel]))
            for name,sel in [('train',data['groups']%20!=1),('validation',data['groups']%20==1)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='runs/demo_key_actions')
    p.add_argument('--base',default='runs/demo_bc_ready/demo.npz')
    p.add_argument('--out',default='runs/demo_key_actions_ready')
    args=p.parse_args();source=Path(args.source);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];parts=[];sources=[];effects=defaultdict(Counter)
    for meta in sorted((source/'episodes').glob('*.json')):
        row=json.loads(meta.read_text());path=source/row['data']
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        assert len(data['labels'])==row['samples']
        keep,recoveries=select_samples(data,row)
        valid=(data['labels']>=0)&(data['labels']<len(MACROS))
        assert valid.all() and data['mask'][np.arange(len(valid)),data['labels']].all()
        assert (data['groups']==row['seed']).all()
        if keep.any():parts.append({k:data[k][keep] for k in CORE})
        for split,sel in [('train',data['groups']%20!=1),('validation',data['groups']%20==1)]:
            effects[split].update(MACROS[int(i)] for i in data['labels'][keep & sel & data['effects']])
        rows.append({**row,'kept_samples':int(keep.sum()),'recovery_segments':recoveries})
        sources.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if not parts:
        print('No verified skill samples yet. Raw collection is preserved.');return
    new={k:np.concatenate([d[k] for d in parts]) for k in CORE}
    base=load_demos([args.base])
    merged={k:np.concatenate([base[k],new[k]]) for k in CORE}
    assert np.isfinite(merged['vec']).all()
    assert not set(merged['groups']) & (set(EVAL_SEEDS)|{3001,3002})
    assert set(merged['groups'][merged['groups']%20==1]).isdisjoint(set(merged['groups'][merged['groups']%20!=1]))
    atomic_npz(out/'new_verified.npz',new);atomic_npz(out/'demo.npz',merged)
    config=json.loads((source/'collection_config.json').read_text())
    report={'base_samples':len(base['labels']),'new_samples':len(new['labels']),'merged_samples':len(merged['labels']),
            'episodes_finished':len(rows),'episodes_planned':len(config['jobs']),
            'goals_met':sum(r['goal_met'] for r in rows),'before':split_counts(base),'after':split_counts(merged),
            'new_effective_actions':{k:dict(v) for k,v in effects.items()},'episodes':rows,
            'sources':sources,'base_source':{'path':args.base,'sha256':hashlib.sha256(Path(args.base).read_bytes()).hexdigest()},
            'verified_recoveries':sum(len(r['recovery_segments']) for r in rows)}
    report['missing_training_actions']=[k for k in CRITICAL if not report['after']['train'].get(k)]
    report['missing_validation_actions']=[k for k in CRITICAL if not report['after']['validation'].get(k)]
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    lines=['# 关键动作补采','',f"已完成 {len(rows)}/{len(config['jobs'])} 局，达到收集目标 {report['goals_met']} 局。",
           f"新增可用真实示范 {report['new_samples']} 条；与原数据合并为 **{report['merged_samples']} 条**。",
           '数据：`demo.npz`（合并），`new_verified.npz`（仅新增）；本次尚未重新训练 BC。','',
           '## 动作覆盖','', '| 动作 | 补采前训练 | 补采后训练 | 补采前验证 | 补采后验证 | 新增确认效果：训练/验证 |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for k in CRITICAL:
        lines.append(f"| {k} | {report['before']['train'].get(k,0)} | {report['after']['train'].get(k,0)} | {report['before']['validation'].get(k,0)} | {report['after']['validation'].get(k,0)} | {effects['train'][k]}/{effects['validation'][k]} |")
    lines+=['','动作样本数包括合理尝试与等待；“确认效果”由真实背包、装备、进食事件、挖掘位移和封顶状态变化判定，不把按键次数等同成功次数。',
            '未达整局目标的轨迹仅保留确认关键动作前后的短片段及验证过的脱困片段，其余失败帧单独保留。没有复制样本来增加计数。',
            '训练/验证仍按世界种子固定划分，未使用正式评测种子或真实验证种子 3001、3002。','',
            '## 逐局证据','', '| 任务 | 种子 | 划分 | 达到收集目标 | 得分 | 采集时限 | 保留样本 | 回放 |',
            '| --- | ---: | --- | --- | ---: | ---: | ---: | --- |']
    for r in rows:
        tag=Path(r['data']).stem
        replay=Path('..')/source.name/'replays'/f'{tag}.html'
        horizon=r.get('collection_horizon',get_task(r['task']).horizon)
        lines.append(f"| {r['task']} | {r['seed']} | {r['split']} | {r['goal_met']} | {r['score']:g} | {horizon} | {r['kept_samples']} | [查看]({replay}) |")
    lines+=['','## 采集方式与边界','',
            '使用真实生存环境，从自然出生和空背包开始；没有赠送物品、关闭饥饿、关闭怪物或修改 survive_day/、tasks.py。',
            '短轨迹完成所需里程碑后停止；工具轨迹额外记录真实装备木镐的一步。这里的短任务成功不代表已生存完整一天。',
            '如表中的采集时限延长，仅用于等待老师完成训练示范；不能把其得分作为原任务时限下的评测成绩。',
            '示范仅存标准学生观测与老师动作；特权信息只供训练老师决策。',
            f"仍缺训练标签的关键动作：{', '.join(report['missing_training_actions']) or '无'}。",
            f"仍缺验证标签的关键动作：{', '.join(report['missing_validation_actions']) or '无'}。",'',
            '后续重训命令（使用新的输出目录保留原 BC）：','', '```bash',
            f'python scripts/mcrl.py bc --run runs/bc_route3_key_actions --demos {out}/demo.npz --epochs 80 --balance 0.5 --device auto',
            '```','', '清单、效果计数、来源 SHA-256 和失败局记录见 `manifest.json`。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:report[k] for k in ('episodes_finished','episodes_planned','goals_met','new_samples','merged_samples','new_effective_actions','missing_training_actions','missing_validation_actions')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
