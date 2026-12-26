"""Prepare exact, auditable stage tables and frame links from private output."""
import csv
import argparse
from pathlib import Path
from urllib.parse import urlencode

from scripts.escape_report import write_csv


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def build(p):
    pack=rows(p/'unique.csv')
    if not pack:
        raise ValueError('No results')
    task=pack[0]['task']
    assert all(v['task']==task for v in pack)
    text=['# '+task+' 逐局核验','',
          f'本页去重后有 {len(pack)} 局实机，其中 {sum(v["alive"]=="True"for v in pack)} 局存活。'
          '重复使用的对照仅出现在配对总表。时间按游戏刻计，横线表示没有观测到该事件。',
          '', '三臂结果、分组分母及严格筛选详见同目录的 comparison 表。严格核验不计开局状态不一致、'
          '未按请求落点出生或首帧差异过大的整组，未达标和死亡按预算耗时保留。','']
    names={
        'first_view':'见出口','after_view':'见到后耗时','trigger':'触发','release':'交回','stable':'稳定',
        'min_hp':'最低生命','attack_ticks':'挖掘刻数','breach':'破口','dig_no_confirm':'未确认破口',
        'underfoot_risk':'俯角风险','retreat_ticks':'后退','place_attempts':'放置','spent':'耗材',
        'falls':'跌落','empty_places':'空放','first_hit':'首伤','secondary_hits':'二次受击',
        'loss':'生命损失','recovered':'恢复','hits':'受击次数','handoff':'退出原因'}
    fields={'E2':['first_view','after_view'],'E3':['attack_ticks','breach','dig_no_confirm','underfoot_risk','retreat_ticks'],
            'E4':['place_attempts','spent','empty_places','falls','handoff'],
            'E5':['first_hit','hits','secondary_hits','loss','recovered']}[task]
    fields=['trigger']+fields+['release','stable','min_hp']
    text+=['|分组|场景|策略|'+'|'.join(names[k]for k in fields)+'|状态|复核|','|'+('---|'*(len(fields)+5))]
    events=[]
    for v in pack:
        key=v['case']
        tick=next((int(v[k]) for k in ('first_hit','breach','trigger','first_view','first_exit') if v.get(k)),0)
        arm=v['arm']
        query=urlencode(dict(scene=key,left='rule' if arm=='ppo' else 'u2',
                             right=arm if arm!='u2' else 'ppo',t=max(0,tick-3)))
        link='index.html#'+query
        cause=v['cause']
        if v.get('handoff')=='budget' and not v['stable']:
            cause+='，接管到期'
        text.append('|'+v['group']+'|['+v['lane']+']('+link+')|'+arm+'|'+
                    '|'.join((v.get(k) or '—')for k in fields)+'|'+cause+'|'+('待核' if v['review']=='True' else '通过')+'|')
        events.append(dict(case=key,arm=arm,seed=v['seed'],cause=cause,review=v['review'],link=link,
                           **{k:v.get(k) for k in fields}))
    text+=['','出入口可见时间是评测端使用观察方向、几何通视与画面颜色的估计。'
          '破口和耗材由标准观测确认，未确认破口不能等同于每一击落空。'
          'E5 未遇袭单列，在场并不保证蜘蛛每一局都发起攻击。','']
    (p/'review.md').write_text('\n'.join(text))
    write_csv(p/'events.csv',events)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    build(p.parse_args().root)
