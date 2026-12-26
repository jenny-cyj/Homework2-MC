"""Judge inventory gain and repeat scanning from executed actions, never target coordinates."""

import json
import math
from collections import deque

from PIL import Image

from mc_rl.features import snapshot
from mc_rl.target_metrics import TargetMetrics
from survive_day.eval import AgentEnvView

FIELDS = [
    "x",
    "y",
    "z",
    "yaw",
    "pitch",
    "life",
    "air",
    "log",
    "meat",
    "coal",
    "wooden_pickaxe",
    "wooden_sword",
    "hand",
]


def state(obs):
    s = snapshot(obs)
    return {k: s[k] for k in FIELDS}


def score(rows):
    # Count only a second scan of the same view, not ordinary aiming, confirmation
    # or a compulsory safety turn. Include real displacement and heading wrap.
    past = deque(maxlen=20)
    for row in rows:
        if not row["decision"] or abs(row["pitch"]) > 10:
            continue
        if row["phase"] not in ("scan", "survey") or not row["macro"].startswith(
            "turn"
        ):
            continue
        row["repeat"] = any(
            row["t"] - r["t"] <= 144
            and abs(row["y"] - r["y"]) < 0.8
            and math.hypot(row["x"] - r["x"], row["z"] - r["z"]) < 2
            and abs((row["yaw"] - r["yaw"] + 180) % 360 - 180) < 24
            for r in past
        )
        past.append(row)
    return {
        "scans": sum("repeat" in r for r in rows),
        "repeats": sum(r.get("repeat", False) for r in rows),
        "turn": round(sum(abs(r["camera"][1]) for r in rows), 1),
        "scan_turn": round(
            sum(abs(r["camera"][1]) for r in rows if r["phase"] in ("scan", "survey")),
            1,
        ),
    }


def run(env, agent, root, *, group, lane, variant, arm, limit, natural=None):
    folder = root / "episodes" / group / f"{lane}_{variant}_{arm}"
    folder.mkdir(parents=True, exist_ok=False)
    spec = natural or env.task.spec
    item = {"ore": "coal", "cow": "meat", "empty": None}.get(lane, "log")
    for _ in range(3):
        obs = env.reset()
        for tick in range(100):
            obs, _, done, _ = env.step(env.action_space.no_op())
            if done:
                raise RuntimeError("premature termination")
            q = obs["pov"][355::8, ::8, :]
            if tick >= 31 and q[:, :, 1].mean() > 8 and q[:, :, 2].mean() < 152:
                break
        else:
            continue
        break
    else:
        raise RuntimeError("empty terrain at start")
    s = start = state(obs)
    if max(
        abs(s[k] - v) for k, v in zip(("x", "y", "z", "pitch"), spec["start"][:3] + [0])
    ) > 0.09 or (
        abs((s["yaw"] - spec["start"][3] + 180) % 360 - 180) > 0.1 or s["life"] < 20
    ):
        raise RuntimeError(f"invalid spawn {start}")
    agent.reset()
    agent._env = view = AgentEnvView(env)
    rows = []
    audit = TargetMetrics()
    outcome = "timeout" if item else "probe"
    for t in range(limit):
        before = agent.mem.decisions
        cmd = agent(obs, view)
        decision = agent.mem.decisions != before
        keys = [
            k
            for k in [
                "forward",
                "back",
                "left",
                "right",
                "jump",
                "sprint",
                "attack",
                "use",
                "sneak",
            ]
            if cmd.get(k)
        ]
        row = dict(
            s,
            t=t,
            stage=agent.stage,
            phase=agent.phase,
            macro=agent.pending,
            decision=decision,
            keys=keys,
            camera=list(map(float, cmd["camera"])),
            target=agent.target,
            risk=agent.nav_log.get("risk"),
            level=agent.nav_log.get("level"),
            search=agent.nav_log.get("search"),
        )
        if t % 2 == 0:
            Image.fromarray(obs["pov"]).save(folder / f"{t}.jpg", quality=91)
        if decision:
            Image.fromarray(obs["pov"]).save(folder / f"{t}.png", compress_level=1)
        obs, _, done, _ = env.step(cmd)
        after = state(obs)
        audit.step(s, after, cmd)
        row["stuck"] = audit.stalled
        rows.append(row)
        s = after
        if done or s["life"] <= 0:
            outcome = "death" if s["life"] <= 0 else "ended"
            break
        if item and s[item] > start[item]:
            outcome = "got"
            break
    Image.fromarray(obs["pov"]).save(folder / f"{len(rows)}.jpg", quality=91)
    m = audit.summary()
    summary = dict(
        group=group,
        lane=lane,
        variant=variant,
        arm=arm,
        limit=limit,
        item=item,
        outcome=outcome,
        ticks=len(rows),
        warmup=tick + 1,
        start=start,
        path=m["path_milliblocks"] / 1000,
        stuck=m["stuck_events"],
        hp=min([s["life"]] + [r["life"] for r in rows]),
        air=min([s["air"]] + [r["air"] for r in rows]),
        **score(rows),
    )
    trace = {
        "spec": spec,
        "summary": summary,
        "rows": rows,
        "end": s,
        "events": list(agent.events),
    }
    (folder / "trace.json").write_text(json.dumps(trace, default=float))
    tmp = folder / "done.tmp"
    tmp.write_text(json.dumps(summary))
    tmp.rename(folder / "result.json")
    return summary
