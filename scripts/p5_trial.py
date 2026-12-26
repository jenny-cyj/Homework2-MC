"""Inventory-only judge. Poses and world specs are never given to the actor."""

import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.navigation_agent import build
from mc_rl.target_metrics import TargetMetrics
from scripts.search_trial import state
from survive_day.eval import AgentEnvView


def run(
    env,
    root,
    *,
    group,
    name,
    arm,
    spec,
    limit=240,
    version=None,
    rendered=False,
    hashes=None,
):
    item = spec.get("item", "wood")
    key = "log" if item == "wood" else "coal"
    out = root / "episodes" / group / f"{name}_{arm}"
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    view = AgentEnvView(env)
    for file, expected in (hashes or {}).items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"File changed {file}")
    if arm == "u2":
        base = build("U2", device="cpu")
        base.reset()
        base._env = view
        agent = base
    else:
        src = root / "freeze" / group / "p5_navigation.py"
        info = importlib.util.spec_from_file_location("p5_frozen", src)
        mod = importlib.util.module_from_spec(info)
        info.loader.exec_module(mod)
        mod.W = Path("weights")
        digest = hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        if version != digest:
            raise ValueError("Navigation version changed")
        model = {
            "rule": None,
            "p3": Path("weights/static_approach_p3.torchscript"),
        }.get(arm, root / "models" / f"{arm}.pt")
        if arm.endswith("sam") or (
            group in ("adapt", "pilot") and not arm.endswith("rgb")
        ):
            if not (root / "sam.sock").is_socket():
                raise RuntimeError("SAM server required")
            from functools import partial
            from mc_rl.p5_stream import stream

            mod.MaskStream = partial(stream, str(root / "sam.sock"))

        agent = mod.Navigator(item, arm, model)
    obs = env.reset()
    for _ in range(40):
        obs, _, done, _ = env.step(env.action_space.no_op())
        if done:
            raise RuntimeError("load failure")
    warm = 40
    if rendered:
        # A valid world typically renders terrain texture in the lower half.
        stable = 0
        while warm < 120 and stable < 6:
            sky = (
                np.abs(np.diff(obs["pov"][290:480].astype(np.int16), axis=1)).mean()
                < 0.4
            )
            stable = 0 if sky else stable + 1
            if stable >= 6:
                break
            obs, _, done, _ = env.step(env.action_space.no_op())
            if done:
                raise RuntimeError("wait for render")
            warm += 1
        if stable < 6:
            Image.fromarray(obs["pov"]).save(out / "unloaded.png")
            raise RuntimeError("No ground texture after load")
    s = start = state(obs)
    req = spec["start"]
    if (
        max(abs(s[k] - v) for k, v in zip(("x", "y", "z", "pitch"), req[:3] + req[4:]))
        > 0.14
        or abs((s["yaw"] - req[3] + 180) % 360 - 180) > 0.11
        or s["life"] < 20
        or s["air"] < 300
        or s[key]
        or s["wooden_pickaxe"] != int(item == "coal")
    ):
        Image.fromarray(obs["pov"]).save(out / "invalid.png")
        raise ValueError(f"invalid spawn {s}")
    print("SPAWN", s, flush=True)
    rows = []
    audit = TargetMetrics()
    outcome = "timeout"
    for t in range(limit):
        n = base.mem.decisions if arm == "u2" else None
        cmd = agent(obs, view)
        if arm == "u2":
            nav = dict(
                phase=base.phase,
                stage=base.stage,
                action=base.pending,
                box=base.target,
                risk=base.nav_log.get("risk"),
                decision=n != base.mem.decisions,
            )
        else:
            nav = dict(agent.trace)
        keys = [
            k
            for k in "forward left right back jump attack sprint sneak use".split()
            if cmd.get(k)
        ]
        row = dict(
            s,
            t=t,
            keys=keys,
            phase=nav["phase"],
            nav=nav,
            camera=list(map(float, cmd["camera"])),
        )
        if t % 2 == 0:
            Image.fromarray(obs["pov"]).save(out / f"{t}.jpg", quality=90)
        if nav.get("decision") or t == 0 or t % 16 == 0:
            Image.fromarray(obs["pov"]).save(out / f"{t}.png", compress_level=1)
        obs, _, done, _ = env.step(cmd)
        q = state(obs)
        audit.step(s, q, cmd)
        row.update(
            stuck=audit.stalled,
            ds=round(math.hypot(q["x"] - s["x"], q["z"] - s["z"]), 4),
        )
        rows.append(row)
        s = q
        if done or s["life"] <= 0:
            outcome = "death" if s["life"] <= 0 else "ended"
            break
        if s[key] > start[key]:
            outcome = "got"
            break
    Image.fromarray(obs["pov"]).save(out / f"{len(rows)}.jpg", quality=92)
    m = audit.summary()
    moves = [
        r
        for r in rows
        if any(k in r["keys"] for k in ("forward", "back", "left", "right"))
    ]
    summary = dict(
        group=group,
        name=name,
        arm=arm,
        item=item,
        seed=spec["seed"],
        kind=spec.get("kind", "natural"),
        warm=warm,
        limit=limit,
        ticks=len(rows),
        outcome=outcome,
        start=start,
        version=version,
        hp=min([r["life"] for r in rows] + [s["life"]]),
        air=min([r["air"] for r in rows] + [s["air"]]),
        stuck=m["stuck_events"],
        path=m["path_milliblocks"] / 1000,
        idle=sum(r["ds"] < 0.04 for r in moves),
        moving=len(moves),
        turn=round(sum(abs(r["camera"][1]) for r in rows), 1),
        jerk=round(
            sum(abs(a["camera"][1] - b["camera"][1]) for a, b in zip(rows, rows[1:])), 1
        ),
        first=next((r["t"] for r in rows if "attack" in r["keys"]), None),
        controlled=sum(bool(r["nav"].get("policy")) for r in rows),
        decisions=sum(
            bool(r["nav"].get("policy") and r["nav"].get("decision")) for r in rows
        ),
        wall=round(time.monotonic() - t0, 1),
    )
    data = dict(spec=spec, summary=summary, rows=rows, end=s)
    (out / "trace.json").write_text(json.dumps(data, default=lambda x: x.tolist()))
    (out / "done.tmp").write_text(json.dumps(summary))
    (out / "done.tmp").rename(out / "result.json")
    return {k: v for k, v in summary.items() if k not in ("version", "start")}
