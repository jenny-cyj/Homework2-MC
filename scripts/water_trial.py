"""Only the judge has the water footprint. Log observations before actions."""

import importlib
import json
import math
import time

from PIL import Image

from mc_rl.features import snapshot
from survive_day.eval import AgentEnvView


def clearance(s, pool):
    x, _, z, X, _, Z, _ = pool
    return math.hypot(
        max(x - s["x"], s["x"] - X - 1, 0), max(z - s["z"], s["z"] - Z - 1, 0)
    )


def run(world, agent, root, spec, *, lane, variant, arm, group, limit=420, model=None):
    folder = root / "episodes" / group / f"{lane}_{variant}_{arm}"
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    obs = world.reset()
    for w in range(24):
        obs, _, done, _ = world.step(world.action_space.no_op())
        if done:
            raise RuntimeError("ended while loading")
    s = snapshot(obs)
    if group != "dev" and lane != "shallow":
        target = 175 if group != "critical" else 105
        while s["air"] > target and w < 225:
            obs, _, done, _ = world.step(world.action_space.no_op())
            w += 1
            s = snapshot(obs)
        if done or s["air"] != target:
            raise RuntimeError("Invalid initial breath budget")
    print("SPAWN", s, flush=True)
    if abs(s["x"] - 0.5) + abs(s["z"] - 0.5) > 0.12 or s["life"] < 20:
        raise RuntimeError("invalid spawn")
    agent.reset()
    view = agent._env = AgentEnvView(world)
    runner = agent
    if arm == "w3":
        from mc_rl.water_recovery import Recovery

        runner = Recovery(root / "models/w2/frozen.pt", root / "models" / model)
    elif arm != "rule":
        from mc_rl import water_escape, water_policy

        importlib.reload(water_policy)
        importlib.reload(water_escape)
        runner = water_escape.Escape(
            root / "models" / model if model else None,
            "pilot" if group == "dev" and arm == "ppo" else arm,
        )
    rows = []
    first_air = first_land = None
    min_air, min_hp = s["air"], s["life"]
    path = turn = 0.0
    stuck = returns = stable = 0
    dry = False
    outcome = "timeout"
    for t in range(limit):
        if s["air"] >= 299 and first_air is None:
            first_air = t
        cmd = runner(obs, view)
        keys = [
            k
            for k in [
                "forward",
                "back",
                "left",
                "right",
                "sprint",
                "jump",
                "attack",
                "use",
                "sneak",
            ]
            if cmd.get(k)
        ]
        row = {k: s[k] for k in ["x", "y", "z", "pitch", "yaw", "life", "air"]}
        row.update(
            t=t,
            keys=keys,
            camera=list(map(float, cmd["camera"])),
            phase=agent.phase if runner is agent else runner.trace["phase"],
            nav={} if runner is agent else runner.trace,
        )
        if t % 2 == 0:
            Image.fromarray(obs["pov"]).save(folder / f"{t}.jpg", quality=90)
        if group == "dev" and t % 8 == 0 and t <= 152:
            Image.fromarray(obs["pov"]).save(folder / f"{t}.png", compress_level=1)
        obs, _, done, _ = world.step(cmd)
        q = snapshot(obs)
        path += math.hypot(s["x"] - q["x"], s["z"] - q["z"])
        turn += abs(row["camera"][1])
        min_air = min(min_air, q["air"])
        min_hp = min(min_hp, q["life"])
        gap = clearance(q, spec["blocks"][0])
        if abs(q["y"] - 64) < 0.02 and gap > 0 and q["air"] >= 299:
            if first_land is None:
                first_land = t + 1
            dry = True
        if dry and gap == 0 and q["y"] < 63.95:
            returns += 1
            dry = False
        stable = (
            stable + 1
            if gap >= 2
            and q["y"] >= 63.98
            and q["air"] >= 299
            and q["life"] >= s["life"]
            else 0
        )
        jam = (
            t >= 15
            and all(
                any(k in r["keys"] for k in ("forward", "left", "right", "back"))
                for r in rows[-15:] + [row]
            )
            and math.dist([rows[-15][k] for k in "xyz"], [q[k] for k in "xyz"]) < 0.65
        )
        if jam and not rows[-1]["stuck"]:
            stuck += 1
        row.update(stuck=jam, gap=round(gap, 3), stable=stable)
        rows.append(row)
        s = q
        if done or q["life"] <= 0:
            outcome = "death" if q["life"] <= 0 else "ended"
            break
        if stable >= 12 and dry and abs(q["y"] - 64) < 0.02:
            outcome = "safe"
            break
    Image.fromarray(obs["pov"]).save(folder / f"{len(rows)}.jpg", quality=90)
    summary = {
        "lane": lane,
        "variant": variant,
        "arm": arm,
        "group": group,
        "model": model,
        "limit": limit,
        "outcome": outcome,
        "ticks": len(rows),
        "first_air": first_air,
        "first_land": first_land,
        "min_air": min_air,
        "min_hp": min_hp,
        "path": round(path, 2),
        "turn": round(turn, 1),
        "stuck": stuck,
        "returns": returns,
        "ready": next((r["t"] for r in rows if r["nav"].get("ready")), None),
        "start_air": rows[0]["air"],
        "wall": round(time.monotonic() - start, 1),
    }
    (folder / "trace.json").write_text(
        json.dumps({"spec": spec, "summary": summary, "rows": rows, "end": s})
    )
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(summary))
    tmp.rename(folder / "result.json")
    return summary
