"""Compute realized motion metrics for the static drills and update the local viewer."""

import argparse
import json
import math
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path


def metrics(data):
    r = data["summary"].copy()
    rows = data["rows"]
    assert r["ticks"] == len(rows)
    until = r["arrive"] or len(rows)
    pre = rows[:until]
    prev = None
    lateral = 0
    peak = flips = stops = changes = idle = turns = jump = 0
    for a in pre:
        keys = a["keys"]
        motion = tuple(k for k in keys if k in ("forward", "left", "right", "back"))
        if prev is not None and motion != prev:
            changes += 1
            if not motion:
                stops += 1
        if "jump" in keys and (not a["t"] or "jump" not in rows[a["t"] - 1]["keys"]):
            jump += 1
        prev = motion
        side = ("left" in keys) - ("right" in keys)
        if side:
            flips += int(side * lateral < 0)
            lateral = side
        turn = abs(a["camera"][1])
        peak = max(peak, turn)
        turns += turn
        idle += int(
            not motion and not any(a["camera"]) and not keys and a["equip"] == "none"
        )
    bodies = [b for b in data["spec"]["blocks"] if b[-1] in ("water", "lava")]
    states = rows + [data["end"]]
    nearest = None
    intrusion = 0
    for l, _, f, h, _, e, _ in bodies:
        for state in states:
            x, z = state["x"], state["z"]
            dist = math.hypot(max(0, l - x, x - h - 1), max(0, f - z, z - e - 1))
            nearest = min(nearest, dist) if nearest is not None else dist
            intrusion += int(dist == 0 and state["y"] < 63.98)
    r.update(
        clearance=None if nearest is None else round(nearest, 3),
        immersed=int(intrusion > 0),
        hurt=int(min(v["life"] for v in states) < 20),
        handoff=next(
            (v["nav"]["handoff"] for v in rows if "handoff" in v["nav"]), None
        ),
        interventions=sum(
            1
            for v in rows[::4]
            if "requested" in v["nav"] and v["nav"]["requested"] != v["nav"]["action"]
        ),
        blocked_episodes=int(any(v["stuck"] for v in pre)),
    )
    r.update(
        reached=int(r["arrive"] is not None),
        got=int(r["outcome"] == "success"),
        duration=until,
        pre_stuck=sum(a["stuck"] for a in pre),
        moving=sum(
            bool(set(a["keys"]) & {"forward", "left", "right", "back"}) for a in pre
        ),
        small_steps=sum(a["ds"] < 0.04 for a in pre),
        stalled_steps=sum(
            a["ds"] < 0.04
            and bool(set(a["keys"]) & {"forward", "left", "right", "back"})
            for a in pre
        ),
        pre_path=round(sum(a["ds"] for a in pre), 3),
        idle=idle,
        changes=changes,
        stops=stops,
        flips=flips,
        jumps=jump,
        turn=round(turns, 1),
        peak=round(peak, 2),
        controlled=sum("action" in a["nav"] for a in rows),
        invalid=sum(
            a["stuck"] or not (set(a["keys"]) & {"forward", "left", "right", "back"})
            for a in pre
        ),
        closest=round(min(a["gap"] for a in rows), 2),
    )
    return r


def aggregate(rows):
    if not rows:
        return {}
    mean = (
        "duration",
        "ticks",
        "pre_path",
        "changes",
        "jumps",
        "turn",
        "peak",
        "invalid",
        "closest",
    )
    sums = (
        "reached",
        "got",
        "stuck_events",
        "stuck_ticks",
        "pre_stuck",
        "blocked_episodes",
        "immersed",
        "interventions",
        "controlled",
        "flips",
        "idle",
        "stops",
    )
    return dict(
        n=len(rows),
        **{k: round(statistics.mean(r[k] for r in rows), 2) for k in mean},
        **{k: sum(r[k] for r in rows) for k in sums},
        harmed=sum(r["hurt"] for r in rows),
    )


def report(root, cache):
    trials = []
    groups = defaultdict(list)
    for file in sorted(root.glob("episodes/*/*/result.json")):
        if file not in cache:
            data = json.loads((file.parent / "trace.json").read_text())
            cache[file] = dict(
                folder=file.parent.relative_to(root).as_posix(), **metrics(data)
            )
        r = cache[file]
        trials.append(r)
        groups[r["group"] + "/" + r["arm"]].append(r)
    runs = {}
    for file in sorted(root.glob("models/*/train.jsonl")):
        lines = file.read_text().splitlines()
        runs[file.parent.name] = [json.loads(l) for l in lines if l.endswith("}")]
    metrics_by_arm = {k: aggregate(v) for k, v in groups.items()}
    output = {
        "trials": trials,
        "training": runs,
        "totals": metrics_by_arm,
        "pending": len(list((root / "queue").glob("*.json")))
        + len(list(root.glob("worker*.job"))),
    }
    (root / "index.tmp").write_text(json.dumps(output))
    (root / "index.tmp").replace(root / "index.json")
    viewer = Path(__file__).with_name("static_view.html")
    if viewer.exists() and (
        not (root / "index.html").exists()
        or viewer.stat().st_mtime > (root / "index.html").stat().st_mtime
    ):
        shutil.copy2(viewer, root / "index.html")
    return metrics_by_arm


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    cache = {}
    while True:
        result = report(args.root, cache)
        if not args.watch:
            print(json.dumps(result, indent=2))
            break
        time.sleep(4)
