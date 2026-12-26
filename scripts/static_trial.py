"""Score the first resource. Only this evaluator sees the goal coordinates."""

import json
import math
import time

from PIL import Image

from mc_rl.features import snapshot
from mc_rl.target_metrics import TargetMetrics
from survive_day.eval import AgentEnvView


def add_pool(spec, lane, variant):
    # Pools stay below the grass surface, so there is a dry way around either end.
    if lane not in ("water", "lava", "bank", "shore"):
        return
    liquid = "water" if lane in ("water", "bank") else "lava"
    side = 1 if variant % 2 == 0 else -1
    x = (-3 if lane in ("bank", "shore") else -1) * side
    b = 4 + (variant // 2) % 2
    spec["blocks"].append([x - 1, 62, b, x + 1, 63, b + 2, liquid])


def run(
    world, agent, root, spec, *, lane, variant, item, arm, group, limit=240, model=None
):
    folder = root / "episodes" / group / f"{item}_{lane}_{variant}_{arm}"
    folder.mkdir(parents=True, exist_ok=False)
    add_pool(spec, lane, variant)
    start = time.monotonic()
    # Retry sky-only loads before taking any action. No policy outcome is discarded.
    for attempt in range(4):
        obs = world.reset()
        for w in range(110):
            obs, _, done, _ = world.step(world.action_space.no_op())
            if done:
                raise RuntimeError("terminated during startup")
            frame = obs["pov"]
            if (
                w >= 23
                and frame[350::8, ::8, 1].mean() > 10
                and frame[350::8, ::8, 2].mean() < 150
            ):
                break
        else:
            Image.fromarray(frame).save(folder / f"empty{attempt}.png")
            continue
        break
    else:
        raise RuntimeError("No ground at spawn")
    agent.reset()
    view = agent._env = AgentEnvView(world)
    runner = agent
    if arm != "rule":
        from mc_rl import static_motion

        revised = group in ("check", "risk", "audit") or arm in ("tuned", "live")
        runner = static_motion.Approach(
            agent,
            item,
            root / "models" / model if model else None,
            finish=arm != "v1",
            retry_pickup=arm == "pickup" or revised,
            adaptive=revised,
            follow=arm == "live" or group in ("audit", "risk"),
            secure=arm in ("close", "guard", "same") or group == "risk",
            guard=arm in ("guard", "same") or group == "risk",
        )
    s = snapshot(obs)
    if (
        max(
            abs(s[k] - a)
            for k, a in zip(("x", "y", "z", "yaw", "pitch"), spec["start"])
            if k != "yaw"
        )
        > 0.08
    ):
        raise RuntimeError(str(s))
    x, y, z = spec["target"]
    key = "log" if item == "wood" else "coal"
    path = 0.0
    rows = []
    audit = TargetMetrics()
    arrive = first_attack = None
    outcome = "timeout"
    for t in range(limit):
        cmd = runner(obs, view)
        extra = runner.trace if runner != agent else {}
        keys = [
            k
            for k in (
                "forward",
                "left",
                "right",
                "back",
                "jump",
                "sprint",
                "attack",
                "sneak",
                "use",
            )
            if cmd.get(k)
        ]
        if "attack" in keys and first_attack is None:
            first_attack = t
        row = {
            "t": t,
            "keys": keys,
            "camera": list(map(float, cmd["camera"])),
            "equip": str(cmd["equip"]),
            "phase": extra.get("phase", agent.phase),
            "skill": agent.stage,
            "macro": agent.pending,
            "risk": agent.nav_log.get("risk"),
            "box": agent.target,
            "nav": extra,
        }
        row.update(
            {
                k: s[k]
                for k in (
                    "x",
                    "y",
                    "z",
                    "pitch",
                    "yaw",
                    "life",
                    "log",
                    "coal",
                    "air",
                    "hand",
                )
            }
        )
        # Images and state are both from immediately before the command.
        if t % 2 == 0:
            Image.fromarray(obs["pov"]).save(folder / f"{t}.jpg", quality=92)
        if t % 4 == 0 and t <= 124:
            Image.fromarray(obs["pov"]).save(folder / f"{t}.png", compress_level=1)
        obs, _, done, _ = world.step(cmd)
        after = snapshot(obs)
        audit.step(s, after, cmd)
        row["stuck"] = bool(audit.stalled)
        ds = math.hypot(after["x"] - s["x"], after["z"] - s["z"])
        path += ds
        row["ds"] = ds
        s = after
        dx = max(0.0, abs(s["x"] - x - 0.5) - (0.5 if item == "wood" else 1.5))
        dz = max(
            0.0,
            abs(s["z"] - z - (0.5 if item == "wood" else 1))
            - (0.5 if item == "wood" else 1),
        )
        row["gap"] = math.hypot(dx, dz)
        if arrive is None and row["gap"] <= 1.5 and abs(s["y"] - y) < 0.55:
            arrive = t + 1
        rows.append(row)
        if s[key] > 0:
            outcome = "success"
            break
        if done or s["life"] <= 0:
            outcome = "death" if s["life"] <= 0 else "ended"
            break
    Image.fromarray(obs["pov"]).save(folder / f"{len(rows)}.jpg", quality=92)
    result = dict(
        item=item,
        lane=lane,
        variant=variant,
        arm=arm,
        group=group,
        model=model,
        limit=limit,
        load_attempts=attempt + 1,
        warmup=w + 1,
        ticks=len(rows),
        outcome=outcome,
        arrive=arrive,
        attack=first_attack,
        path=round(path, 3),
        life=s["life"],
        seconds=round(time.monotonic() - start, 2),
        **{
            k: v
            for k, v in audit.summary().items()
            if k in ("stuck_events", "stuck_ticks", "side_ticks", "moving_ticks")
        },
    )
    (folder / "trace.json").write_text(
        json.dumps(
            {
                "spec": spec,
                "summary": result,
                "rows": rows,
                "end": {
                    k: s[k]
                    for k in (
                        "x",
                        "y",
                        "z",
                        "pitch",
                        "yaw",
                        "life",
                        "log",
                        "coal",
                        "air",
                        "hand",
                    )
                },
            },
            default=float,
        )
    )
    (folder / "done.tmp").write_text(json.dumps(result))
    (folder / "done.tmp").rename(folder / "result.json")
    return result
