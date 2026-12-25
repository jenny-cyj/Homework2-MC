"""Create a local HTML index and CSV for torch experiments under runs/route4."""
import csv
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'runs/route4'
OUT = ROOT / 'mining'
STAGES = ('pickaxe', 'cobble', 'coal', 'torch', 'light')


def results():
    folders = sorted(OUT.glob('course*')) + sorted((ROOT/'p0').glob('control_mine*'))
    for folder in folders:
        if not folder.is_dir():
            continue
        for record in sorted(folder.glob('*.json')):
            r = json.loads(record.read_text())
            if r.get('task') != 'torch':
                continue
            replay = folder/'replays'/(record.stem+'.html')
            name = r.get('scene', str(r['seed']))
            controlled = r.get('controlled', False)
            yield dict(group='固定场景' if controlled else '自然出生',
                       run=folder.name, case=name, ticks=r['survival_steps'],
                       **{k:r['milestones'].get(k) for k in STAGES},
                       full=int(r['full_chain']), life=r['life'],
                       stop=('生命归零' if r['life'] <= 0 else '') or r.get('stop_reason') or r.get('reason') or r.get('death_cause')
                       or ('完成' if r['full_chain'] else '到时'),
                       replay=('../'+replay.relative_to(ROOT).as_posix()) if replay.exists() else '')


def main():
    rows = list(results())
    if not rows:
        raise SystemExit('No completed runs found')
    with (OUT/'trials.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    html = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>路线四 · 采矿与照明</title>
<style>body{font:16px/1.6 system-ui,sans-serif;margin:4%;color:#203229}
table{border-collapse:collapse}td,th{white-space:nowrap;border-bottom:1px solid #cad9d2;padding:10px;text-align:right}
th{background:#e8f0ec}a{color:#00634c}small{color:#586c63}</style>
<h1>采矿与照明</h1>
<p>点每行的回放查看第一视角。里程碑列给出首次完成的游戏刻，空缺表示未达成。</p>
<p>自然出生按 12,000 刻上限运行，固定场景预设了树、岩壁或地下煤层，检查上限为 3,200 刻。两组分别解读。</p>
<table><thead><tr>''']
    for col in '起点 批次 地图 总刻数 木镐 圆石 煤炭 合成 放置 全链 生命 结束原因 回放'.split():
        html.append('<th>'+col+'</th>')
    html.append('</tr></thead><tbody>')
    for row in rows:
        html.append('<tr>')
        for k,v in row.items():
            cell = escape(str(v)) if v is not None else '—'
            if k == 'replay' and v:
                cell = '<a href="'+cell+'">打开</a>'
            html.append('<td>'+cell+'</td>')
        html.append('</tr>')
    html.append('</tbody></table><p><a href="trials.csv">逐局数据</a> · '
                '<a href="teacher.csv">专家示范单独统计</a></p></html>')
    (OUT/'index.html').write_text(''.join(html), encoding='utf8')


if __name__ == '__main__':
    main()
