"""Development-only natural terrain captures. No terrain edits or privileged policy inputs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mc_rl.display import ensure_display
from mc_rl.features import snapshot
from mc_rl.target_metrics import TargetMetrics
from survive_day.constants import EVAL_SEEDS
from survive_day.eval import AgentEnvView
from survive_day.survive_specs import SurviveDayEnvSpec, handlers, require_java8
from survive_day.wrappers import SurviveDayWrapper
from scripts.start_malmo_client import delay_connection

ROOT = Path(__file__).resolve().parents[1]
FIELDS = "x y z yaw pitch air life log coal wooden_pickaxe hand".split()


def scalar_or_list(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def state(obs):
    s = snapshot(obs)
    return {k: s[k] for k in FIELDS}


def controller(arm, item, view):
    from mc_rl.unified import build_unified
    from mc_rl.coal_vision import detect_filtered
    from mc_rl.static_motion import Approach
    from mc_rl.water_recovery import Recovery

    weights = ROOT / "weights"
    if arm == "w3":
        return Recovery(weights / "water_escape_w2.torchscript",
                        weights / "water_blind_w3.torchscript")
    opts = {"minerals": detect_filtered} if arm == "rgb" else {}
    if arm == "memory":
        opts["search_memory"] = True
    agent = build_unified(weights, dynamic=True, device="cpu", **opts)
    if arm in ("S3_DA", "DA476"):
        from mc_rl.terrain_c import attach
        attach(agent, arm, weights)
    agent.reset()
    agent._env = view
    if arm == "p3":
        return Approach(agent, item, weights / "static_approach_p3.torchscript")
    return agent


def scout(env, obs, out):
    from mc_rl.coal_scan import observe_with_far
    from mc_rl.mining import mineral_boxes
    from mc_rl.unified_skills import visible_coal

    labels = {}
    with (out / "views.jsonl").open("x") as log:
        for yaw in range(0, 360, 45):
            for pitch in (0, -25, 25):
                s = state(obs)
                cmd = env.action_space.no_op()
                cmd["camera"] = [pitch - s["pitch"], (yaw - s["yaw"] + 180) % 360 - 180]
                for _ in range(5):
                    obs, _, done, _ = env.step(cmd)
                    if done:
                        raise RuntimeError("Incomplete scout")
                    cmd = env.action_space.no_op()
                name = f"{yaw}_{pitch}.png"
                rgb = obs["pov"]
                Image.fromarray(rgb).save(out / name)
                src, payload = observe_with_far(rgb)
                row = dict(frame=name, pose=state(obs), u2_xywh_normalized=visible_coal(
                    rgb, mineral_boxes), source=src, payload=payload)
                print(json.dumps(row, default=float), file=log, flush=True)
                labels[name] = None
    (out / "labels.json").write_text(json.dumps(labels, indent=2))


def trial(env, obs, args):
    view = AgentEnvView(env)
    agent = controller(args.arm, args.task, view)
    audit = TargetMetrics()
    terrain_records = []
    if args.task == "terrain":
        from scripts.terrain_baseline import measure
        base = agent.sensor
        def record(pov, state_now, pose, previous, water, distance):
            terrain, event = measure(base, pov, state_now, pose, previous, water, distance)
            event["frame"] = f"sensor_{int(pose.t)}.png"
            Image.fromarray(pov).save(args.out / event["frame"])
            terrain_records.append(event)
            return terrain
        agent.sensor = record
    s = start = state(obs)
    key = {"wood": "log", "coal": "coal"}.get(args.task)
    limit = args.ticks or (420 if args.task == "water" else 240)
    rows = []
    turn = 0.
    first_ready = None
    min_air, min_hp = s["air"], s["life"]
    reason = "limit"
    for t in range(limit):
        if t % 2 == 0:
            Image.fromarray(obs["pov"]).save(args.out / f"{t}.png", compress_level=1)
        last_decisions = agent.mem.decisions if args.task == "terrain" else None
        cmd = agent(obs, view)
        nav = getattr(agent, "trace", {})
        if args.arm == "memory":
            nav = dict(agent.nav_log, phase=agent.phase)
        if args.task == "terrain":
            nav = dict(agent.nav_log, phase=agent.phase, decision=agent.mem.decisions != last_decisions,
                       pending=agent.pending)
        if nav.get("ready") and first_ready is None:
            first_ready = t
        keys = [k for k in "forward back left right jump attack use sprint sneak".split()
                if cmd.get(k)]
        camera = list(map(float, cmd["camera"]))
        turn += abs(camera[1])
        obs, _, done, _ = env.step(cmd)
        q = state(obs)
        audit.step(s, q, cmd)
        policy = getattr(agent, "agent", agent)
        rows.append(dict(s, t=t, keys=keys, camera=camera, nav=nav, stuck=audit.stalled,
                         phase=nav.get("phase", getattr(policy, "stage", ""))))
        s = q
        min_air, min_hp = min(min_air, s["air"]), min(min_hp, s["life"])
        if done or s["life"] <= 0:
            reason = "death" if s["life"] <= 0 else "ended"
            break
        if key and s[key] > start[key]:
            reason = "inventory_gain"
            break
    Image.fromarray(obs["pov"]).save(args.out / f"{len(rows)}.png")
    summary = dict(arm=args.arm, task=args.task, seed=args.seed, start=start, ticks=len(rows),
                   stop=reason, turn=round(turn, 1), first_ready=first_ready, min_hp=min_hp,
                   min_air=min_air, **{k: audit.summary()[k] for k in
                   ("stuck_events", "moving_ticks", "path_milliblocks")})
    if args.arm == "p3":
        summary["navigate_ticks"] = sum(r["nav"].get("phase") == "navigate" for r in rows)
        summary["handoff"] = next(([r["t"], r["nav"]["handoff"]] for r in rows
                                   if r["nav"].get("handoff")), None)
    if args.task == "terrain":
        summary["depth_calls"] = sum(x["nav"]["decision"] and x["nav"].get("depth", {}).get("status")=="call" for x in rows)
        summary["segmented"] = sum(int(x["terrain"]["segmented"]) for x in terrain_records)
        with (args.out / "terrain.jsonl").open("x") as f:
            for event in terrain_records:
                print(json.dumps(event, default=scalar_or_list), file=f)
    trace = dict(rows=rows, summary=summary, end=s)
    (args.out / "trace.json").write_text(json.dumps(trace, default=scalar_or_list))
    (args.out / "result.json").write_text(json.dumps(summary, indent=2, default=float))
    print(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("--start", nargs=5, type=float, metavar=("X", "Y", "Z", "YAW", "PITCH"))
    p.add_argument("--task", choices=("scout", "wood", "coal", "water", "terrain"), default="scout")
    p.add_argument("--arm", choices=("u2", "rgb", "p3", "w3", "memory", "S3_DA", "DA476"))
    p.add_argument("--ticks", type=int)
    a = p.parse_args()
    valid = {"terrain": ("u2", "S3_DA", "DA476"), "scout": (None,), "water": ("u2", "w3"), "wood": ("u2", "p3", "memory"),
             "coal": ("u2", "p3", "rgb", "memory")}
    if a.seed in EVAL_SEEDS or 327411 <= a.seed <= 327415:
        p.error("Reserved seed")
    if a.arm not in valid[a.task] or (a.ticks is not None and a.ticks < 1):
        p.error("Invalid task, arm or tick limit")
    if a.task in ("water", "terrain") and not a.start:
        p.error("Supply a pre-verified start for this task")
    cv2.setNumThreads(1)
    require_java8()
    ensure_display()
    delay_connection()

    class Natural(SurviveDayEnvSpec):
        def create_agent_start(self):
            init = [] if a.start is None else [handlers.AgentStartPlacement(*a.start)]
            if a.task == "coal":
                init.append(handlers.SimpleInventoryAgentStart(
                    [dict(type="wooden_pickaxe", quantity=1)]))
            return init

        def create_server_initial_conditions(self):
            return [handlers.TimeInitialCondition(allow_passage_of_time=False, start_time=3000),
                    handlers.WeatherInitialCondition("clear"), handlers.SpawningInitialCondition(False)]

    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    env = SurviveDayWrapper(Natural(a.seed, resolution=(512, 512)).make(),
                            action_repeat=1, strip_reward=True)
    try:
        obs = env.reset()
        for _ in range(32):
            obs, _, done, _ = env.step(env.action_space.no_op())
            if done:
                raise RuntimeError("Invalid spawn")
        print(state(obs), flush=True)
        if a.task == "scout":
            scout(env, obs, a.out)
        else:
            trial(env, obs, a)
    finally:
        env.close()


if __name__ == "__main__":
    main()
