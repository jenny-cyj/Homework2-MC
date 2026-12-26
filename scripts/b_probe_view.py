"""Build a local HTML contact sheet or trajectory viewer alongside the PNGs."""
import json
from pathlib import Path
import sys


def render(out, title, rows, note):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps([title, rows, note], ensure_ascii=False).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("__RECORDS__", payload), encoding="utf-8")


def main(out):
    args = json.loads((out / "config.json").read_text())
    title = f"{args['seed']} · {args['task']} / {args['arm'] or 'RGB'}"
    if args["task"] == "scout":
        rows = [json.loads(r) for r in (out / "views.jsonl").read_text().splitlines()]
        note = "按方向查看原图。先完成人工标注再打开检测叠层。青色为 U2，黄色为 B 的首个结果。"
    else:
        trace = json.loads((out / "trace.json").read_text())
        rows = [dict(row, frame=f"{row['t']}.png") for row in trace["rows"] if row["t"] % 2 == 0]
        s = trace["summary"]
        rows.append(dict(trace["end"], t=s["ticks"], frame=f"{s['ticks']}.png", phase=s["stop"]))
        note = (f"{s['ticks']} 刻 · 累计转向 {s['turn']}° · 停滞 {s['stuck_events']} 次 · "
                f"最低生命 {s['min_hp']} · 最低氧气 {s['min_air']} · 结束原因 {s['stop']}")
    render(out, title, rows, note)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        main(Path(path))
