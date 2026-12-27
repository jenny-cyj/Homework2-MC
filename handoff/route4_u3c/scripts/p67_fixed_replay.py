"""Optional observation recorder for diagnostic runs only. No action overrides."""

import csv
import html
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ITEMS = (
    "log",
    "wooden_sword",
    "wooden_pickaxe",
    "meat",
    "cobblestone",
    "coal",
    "torch",
    "cooked",
)
EVENTS = ITEMS + ("torch_placed", "ate", "sealed", "indoor_lit", "damage")


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, text):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(text, encoding="utf8")
    temp.replace(path)


def file_hash(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plain(value):
    """Copy small diagnostics to strict JSON without changing the policy trace."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        if value.size > 128:
            return {"shape": list(value.shape), "dtype": str(value.dtype)}
        return _plain(value.tolist())
    if isinstance(value, (list, tuple, deque)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return None


class _ControlTrace:
    """Sparse index into rows.jsonl. Read the completed call's trace only."""

    # A continuing macro can copy the previous decision's fields verbatim.
    # The hunt guard can also veto a jump *between* decisions.
    pulses = (
        "precision",
        "jump_veto",
        "retry_reason",
        "retry",
        "probe",
        "fall_check",
        "damage",
        "search_start",
        "exit_reason",
        "stop",
        "released",
        "handoff",
        "acquired",
        "red_flash",
        "vision_recovery",
        "bank_warning",
        "timber_heading",
    )
    state = (
        "source",
        "level",
        "risk",
        "band",
        "retreat",
        "terrain_mode",
        "probe_until",
        "retry_used",
    )

    def __init__(self):
        self.previous = {}
        self.signature = None
        self.last = -80
        self.photos = {}
        self.remaining = 64

    def sample(self, t, agent, row, camera, raw, damage):
        trace = getattr(agent, "trace", None) or {}
        stage, phase = row[8:10]
        keys, extra = row[-3:-1]
        decision = trace.get("decision", False)
        events = {k: _plain(trace[k]) for k in self.pulses if trace.get(k) is not None}
        stale = set()
        if not decision:
            stale = {k for k, v in events.items() if self.previous.get(k) == v}
        self.previous = events
        if damage > 0:
            events["damage"] = damage
            stale.discard("damage")
        if "precision" in stale:
            stale.update(("fine_ticks", "last_direct_age"))
        if "exit_reason" in stale:
            stale.add("previous_skill")
        vision = trace.get("bvision") or {}
        # B reports per-call counts, not cumulative counters. Consecutive
        # nonempty calls with the same numbers both matter for the audit.
        review = any(vision.get(k) for k in ("calls", "raw", "scored", "kept"))
        signature = (stage, phase, keys, *(trace.get(k) for k in self.state))
        changed = self.signature != signature
        self.signature = signature
        planning = "planner" in trace or "exploration" in trace
        target = decision and (
            trace.get("box") is not None or trace.get("request_tick") == 0
        )
        interval = 80 if stage == "shelter" and agent.inside else 24
        fresh = events.keys() - stale
        if not (
            raw
            or changed
            or fresh
            or review
            or planning
            or target
            or extra
            or t - self.last >= interval
        ):
            return None, False
        self.last = t
        skip = stale.union(("features", "logits", "hidden_in", "rejected_policy"))
        nav = {k: v for k, v in trace.items() if k not in skip}
        if damage > 0:
            nav["damage"] = damage
        record = {
            "t": t,
            "ticks": agent.last_state.get("ticks", t),
            "stage": stage,
            "phase": phase,
            "macro": getattr(agent, "pending", None),
            "keys": keys,
            "extra": extra,
            "camera": camera,
            "nav": nav,
        }
        # Keep injury and recovery evidence even after the optional PNG budget
        # is spent. Long close approaches and repeated detections are common.
        photo = bool(fresh & {"damage", "fall_check", "probe"}) or (
            "retry_reason" in fresh and changed
        )
        if not raw and not photo and self.remaining:
            reasons = fresh.intersection(
                (
                    "precision",
                    "jump_veto",
                    "retry_reason",
                    "stop",
                    "released",
                    "acquired",
                    "search_start",
                    "bank_warning",
                    "exit_reason",
                )
            )
            if review:
                reasons.add("bvision")
            if "planner" in trace:
                reasons.add("planner")
            if "exploration" in trace and stage == "explore":
                reasons.add("exploration")
            if any(t - self.photos.get(k, -32) >= 32 for k in reasons):
                self.photos.update(dict.fromkeys(reasons, t))
                self.remaining -= 1
                photo = True
        return record, photo


class Observer:
    def __init__(self, agent, folder, stream):
        self.agent = agent
        self.pov_size = agent.pov_size
        self.action_repeat = agent.action_repeat
        self.folder = folder
        self.stream = stream
        self.control = None  # optional external text stream, owned by the caller
        self._diagnostics = _ControlTrace()
        self.rows = []
        self.events = {}
        self.frames = []
        self.previous = None
        self.last_buttons = deque(maxlen=8)
        self.keep = 0

    def mark(self, key, t):
        self.events.setdefault(key, t)
        if key in ("torch_placed", "coal", "damage", "indoor_lit"):
            self.keep = t + 8

    def changes(self, s, t):
        old = self.previous
        if old is None:
            return
        for k in ITEMS:
            if s[k] <= old[k]:
                continue
            if k == "torch" and not (
                s[k] - old[k] == 4
                and old["coal"] - s["coal"] == 1
                and old["stick"] - s["stick"] == 1
                and any(a.get("craft") == "torch" for a in self.last_buttons)
            ):
                continue
            self.mark(k, t)
        if old["life"] > s["life"]:
            self.mark("damage", t)
        if old["torch"] - s["torch"] == 1:
            for a in reversed(self.last_buttons):
                if a.get("place") == "torch":
                    self.mark("torch_placed", t)
                    if self.agent.indoor_lit:
                        self.mark("indoor_lit", t)
                    a.clear()
                    break
        if self.agent.ate:
            self.events.setdefault("ate", t)
        if self.agent.inside:
            self.events.setdefault("sealed", t)

    def __call__(self, obs, env):
        action = self.agent(obs, env)
        s = self.agent.last_state
        t = len(self.rows)
        before = len(self.events)
        self.changes(s, t)
        keys = [
            k
            for k in (
                "forward",
                "back",
                "left",
                "right",
                "jump",
                "sprint",
                "sneak",
                "attack",
                "use",
            )
            if action.get(k)
        ]
        args = {
            k: str(action[k])
            for k in ("craft", "nearbyCraft", "nearbySmelt", "equip", "place")
            if action.get(k) not in (None, "none", "")
        }
        self.last_buttons.append(dict(args))
        stage = self.agent.stage
        phase = self.agent.phase
        row = [
            *[
                round(float(s[k]), 3)
                for k in ("x", "y", "z", "yaw", "pitch", "life", "food", "air")
            ],
            stage,
            phase,
            *[int(s[k]) for k in ITEMS],
            s["hand"],
            keys,
            args,
            [round(float(v), 3) for v in action["camera"]],
        ]
        raw = len(self.events) != before or any(v == "torch" for v in args.values())
        record = None
        if self.control is not None:
            damage = self.previous["life"] - s["life"] if self.previous else 0
            record, photo = self._diagnostics.sample(
                t, self.agent, row, action["camera"], raw, damage
            )
            raw = raw or photo
        if (
            raw
            or t <= self.keep
            or t % (80 if stage == "shelter" and self.agent.inside else 6) == 0
            or (self.rows and self.rows[-1][8] != stage)
        ):
            name = str(t) + (".png" if raw else ".jpg")
            rgb = np.ascontiguousarray(obs["pov"][:, :, ::-1])
            if not cv2.imwrite(
                str(self.folder / name),
                rgb,
                [] if raw else [cv2.IMWRITE_JPEG_QUALITY, 87],
            ):
                raise OSError(name)
            self.frames.append([t, name])
            if record is not None:
                record["frame"] = name
        self.rows.append(row)
        self.stream.write(dump(row) + "\n")
        if record is not None:
            self.control.write(dump(_plain(record)) + "\n")
        if t % 500 == 0:
            self.stream.flush()
            if self.control is not None:
                self.control.flush()
            progress = {
                "t": t,
                "stage": stage,
                "phase": phase,
                "hp": row[5],
                "food": row[6],
                "events": self.events,
            }
            save(self.folder / "progress.json", dump(progress))
            print(
                "刻",
                t,
                stage,
                phase,
                "生命",
                row[5],
                "饱食",
                row[6],
                self.events,
                flush=True,
            )
        self.previous = s
        return action

    def publish(self, episode):
        result = {
            "episode": episode,
            "events": self.events,
            "rows": self.rows,
            "frames": self.frames,
        }
        template = Path(__file__).with_name("replay.html").read_text(encoding="utf8")
        save(
            self.folder / "index.html",
            template.replace("<!--DATA-->", dump(result).replace("<", "\\u003c")),
        )


def index(dest, records, n):
    body = []
    for info in records:
        episode = info["episode"]
        ev = info["events"]
        slug = html.escape(info["slug"], quote=True)
        chain = (
            all(k in ev for k in ("coal", "torch", "torch_placed"))
            and ev["coal"] < ev["torch"] < ev["torch_placed"]
        )
        body.append(
            f'<tr><td><a href="{slug}/index.html">第 {len(body) + 1} 局 · {episode["seed"]} ↗</a></td><td>{episode["survival_steps"]}</td><td>{"是" if episode["completed_day"] else "否"}</td><td>{"是" if chain else "—"}</td>'
            + "".join(
                f"<td>{ev.get(k, '—')}</td>"
                for k in (
                    "log",
                    "meat",
                    "coal",
                    "torch",
                    "torch_placed",
                    "cooked",
                    "ate",
                    "sealed",
                )
            )
            + "</tr>"
        )
    content = """<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>固定十图 · 录像诊断</title>
<style>body{background:#101d25;color:#eff9fb;font:16px/1.7 system-ui;max-width:1240px;margin:auto;padding:4vw}a{color:#74e7ca}th,td{border-bottom:1px solid #365363;padding:10px;text-align:right;white-space:nowrap}th{color:#abc5ce}div{overflow:auto}table{border-collapse:collapse;width:100%}</style>
"""
    content += f"""<h1>固定十图 · 录像诊断</h1><p>已完成 {len(records)} / {n}。点击局次进入回放。各项为首次观察时刻，破折号表示未观察到。终止帧由课程评测持有，回放只到最后一次动作前。封顶为控制器判断。以课程给出的生存结果为准。</p><div><table><tr>"""
    content += "".join(
        f"<th>{h}</th>"
        for h in (
            "局次 · 种子",
            "生存刻数",
            "全天",
            "煤到点火",
            "木",
            "肉",
            "煤",
            "合成",
            "放置",
            "熟肉",
            "进食",
            "封顶",
        )
    )
    save(
        dest / "index.html", content + "</tr>" + "".join(body) + "</table></div></html>"
    )
    with (dest / "skills.csv").open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(["seed", "survival_steps", "completed_day", "folder"] + list(EVENTS))
        for info in records:
            w.writerow(
                [
                    info["episode"][k]
                    for k in ("seed", "survival_steps", "completed_day")
                ]
                + [info["slug"]]
                + [info["events"].get(k) for k in EVENTS]
            )


def record(agent, dest, evaluate, seeds):
    from survive_day.scoring import summarize

    records = []
    version = file_hash(dest / "run.json")
    for i, seed in enumerate(seeds, 1):
        label = f"{i:02d}_{seed}"
        done = dest / (label + ".json")
        if done.exists():
            info = json.loads(done.read_text(encoding="utf8"))
            if not (
                info["episode"]["seed"] == seed
                and info["version"] == version
                and info["slug"].startswith(label + "_")
                and Path(info["slug"]).name == info["slug"]
                and file_hash(dest / info["slug"] / "rows.jsonl") == info["sha256"]
            ):
                raise ValueError("已保存的场次不一致")
        else:
            slug = label + "_" + str(time.time_ns())
            folder = dest / slug
            folder.mkdir()
            print("录像诊断", i, "/", len(seeds), "·", seed, flush=True)
            with (folder / "rows.jsonl").open("x", encoding="utf8") as out:
                observer = Observer(agent, folder, out)
                result = evaluate(observer, seeds=(seed,))
            if result["seeds"] != [seed] or result["pov_size"] != [512, 512]:
                raise ValueError("场次或画面尺寸异常")
            (episode,) = result["episodes"]
            observer.publish(episode)
            info = {
                "episode": episode,
                "events": observer.events,
                "slug": slug,
                "version": version,
                "sha256": file_hash(folder / "rows.jsonl"),
            }
            save(done, dump(info))
        records.append(info)
        index(dest, records, len(seeds))
    report = summarize([q["episode"] for q in records])
    report.update(pov_size=[512, 512], recording=True)
    save(dest / "recorded.json", dump(report))
    return report
