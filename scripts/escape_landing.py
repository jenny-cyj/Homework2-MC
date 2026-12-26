"""Build a self-contained overview next to escape/index.html. No remote scripts or assets."""
import argparse
import csv
from html import escape
from pathlib import Path
from urllib.parse import urlencode


def load(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def landing(root):
    groups=[]
    for file in sorted(root.glob('*/episodes.csv'),key=lambda p: (p.parent.name!='escape',p.parent.name)):
        folder=file.parent
        rows=load(file)
        if not rows:
            continue
        task=rows[0]['task']
        subtitle='自然岸边补测' if folder.name=='bank_view' else ''
        summary=[]
        for p in sorted(folder.glob('*_comparison.csv')):
            for r in load(p):
                if r['strict']!='1' or r['arm'] not in ('u2','rule','ppo') or r['kind']=='negative':
                    continue
                if 'penalty' in r['group']:
                    continue
                summary.append(r)
        summary.sort(key=lambda r: (r['group'] not in ('hold','field'),r['group'],r['kind']))
        main='<div class="scroll"><table><thead><tr>'+''.join(f'<th>{field}</th>' for field in
            ['分组','策略','存活','稳定','平均刻数','停滞','最低生命','接管','回看'])+'</tr></thead><tbody>'
        last=None
        for r in summary:
            key=(r['batch'],r['group'],r['kind'])
            prefix=' '.join((r['group'],r['kind']))
            cls=' class="first"' if last!=key else ''
            last=key
            entries=[x for x in rows if (x['batch'],x['group'],x['kind'])==key and x['arm']==r['arm']]
            link=''
            for success in [False,True]:
                sample=next((x for x in entries if bool(x['stable'])==success and x['review']=='False'),None)
                if sample:
                    params=urlencode(dict(scene=sample['case'],left='rule' if r['arm']=='ppo' else 'u2',
                        right=r['arm'] if r['arm']!='u2' else 'ppo',t=max(0,int(sample['trigger'] or 0)-3)))
                    link+=f'<a href="{folder.name}/index.html#{escape(params)}">'+('成功' if success else '失败')+'</a> '
            main+=f'<tr{cls}><td>{escape(prefix) if cls else ""}</td><td>'+{'u2':'U2','rule':'规则','ppo':'PPO'}[r['arm']]+'</td>'
            main+=('<td>{survived}/{n}</td><td><b>{stable}/{n}</b></td><td>{cost:.1f}</td>'+
                   '<td>{stalls:.2f}</td><td>{min_hp}</td><td>{triggers}</td>').format(
                       cost=float(r['mean_cost']),stalls=float(r['mean_stalls']),**r)
            main+='<td>'+link+'</td></tr>'
        main+='</tbody></table></div>'
        if (folder/'review.md').is_file():
            main+=f'<p><a href="{folder.name}/review.md">逐局复核</a>　<a href="{folder.name}/events.csv">关键时刻表</a></p>'
        if task=='E4':
            main+='<p>fault 为测试端丢弃首次放置请求的故障试验。recheck 为修改仰视后重新验证的开发起点。负例见逐局复核。</p>'
        if task=='E5':
            main+='<p>遭遇由真实生命下降确认。攻击布局也可能未受击，封闭布局不能走出。上表混合不同遭遇，不能当作遇袭后脱险率。</p>'
            if (folder/'encounters.csv').is_file():
                main+=f'<p><a href="{folder.name}/encounters_summary.csv">按遭遇和出口分组</a>　<a href="{folder.name}/encounters.csv">受击与交回记录</a>　<a href="e5_pilot/index.html">受击复现实验</a></p>'
        total=sum(r['reused']=='False' for r in rows)
        groups.append(f'<section><div class="line"><h2>{task}　'+
                      dict(E1='陆地受困'+subtitle,E2='洞穴与边坡',E3='挖台阶',E4='垫块与缺口',E5='遇袭与封顶').get(task,'')+
                      f'</h2><a class="button" href="{folder.name}/index.html">打开同步回放 →</a></div>'+
                      f'<p>完整实机记录 {total} 局，含开发与复核。表内只列三臂齐全、严格配对的自动触发样本。</p>'+main+
                      f'<p><a href="{folder.name}/lanes.csv">分地形</a>　<a href="{folder.name}/pairs.csv">配对差值</a>　'+
                      f'<a href="{folder.name}/unique.csv">逐局去重记录</a></p></section>')
    html="""<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Route 4 · B 组实机验收</title>
<style>
*{box-sizing:border-box}body{background:#11191a;color:#dfebeb;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1150px;margin:auto;padding:44px 4vw}small{letter-spacing:2px;color:#93c9b5}h1{font-size:clamp(28px,4vw,42px);margin:6px 0}h2{font-size:22px;margin:0}
section{background:#192628;border:1px solid #304344;padding:21px;border-radius:12px;margin:22px 0}p{color:#b5c8c9;margin:9px 0}
.line{display:flex;flex-wrap:wrap;justify-content:space-between;gap:9px;align-items:center}
a{color:#8fe2bf;text-decoration:none}a:hover{text-decoration:underline}.button{background:#96e1c3;color:#12251d;border-radius:7px;padding:7px 15px;font-weight:650}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
th{color:#97b2b1;font-weight:500}td,th{padding:7px 10px}td:first-child,th:first-child{text-align:left}.first td{border-top:1px solid #405457}b{color:#ffd193}
@media(max-width:640px){section{padding:14px}main{padding:24px 3vw}td,th{padding:6px}}
</style><main><small>MINECRAFT　 /　 ROUTE 4　 /　 B</small>
<h1>脱困与地形实机对照</h1>
<p>基线 791ead5　·　独立候选　·　512 × 512　·　每臂重新开局</p>
<p>失败按完整预算计时。dev 为开发，valid 为选型验证，hold 为未参与调参的受控留出，field 为自然地形迁移。高亮数字是稳定脱险局数。</p>"""
    if (root/'terrain.html').is_file():
        html+="""<section><div class="line"><h2>C　危险地形</h2><a class="button" href="terrain.html">打开三臂回放 →</a></div>
<p>受控回归 12/12 通过。五个自然起点共 15 局，三臂没有动作差异。在岩沟中三臂均两次掉血。</p>
<a href="terrain.html#scene=c_natural01%2Fdrop&t=48">岩沟首次通行判断</a>　<a href="terrain.html#scene=c_natural01%2Fdrop&t=119">第二次跌落</a>　<a href="terrain.html#scene=c_natural01%2Fheat&t=88">岩浆露出</a></section>"""
    (root/'index.html').write_text(html+''.join(groups)+'</main></html>')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    landing(p.parse_args().root)
