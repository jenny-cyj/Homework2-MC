"""Recheck score, images and policy decisions offline, without Minecraft."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from PIL import Image

from mc_rl.water_policy import Actor
from scripts.train_water_ppo import Batch


def simulated(model, n=2048, seed=33103, rect=False):
    """One initial condition per trajectory, paired across agents."""
    b = Batch(n, seed, True, rect)
    done = np.zeros(n, bool)
    elapsed = np.zeros(n)
    clean = success = 0
    for i in range(28):
        x = b.obs()
        if model is not None:
            a = model(x)[0].argmax(1).numpy()
        else:
            a = (
                (
                    4 * x[:, :, 0]
                    + x[:, :, 1]
                    + 0.42 * x[:, :, 3]
                    - 3 * x[:, :, 4]
                    + 0.3 * x[:, :, 5]
                )
                .argmax(1)
                .numpy()
            )
        old = b.hits.copy()
        t, f = (arr[np.arange(n), a] for arr in b.sensed)
        # Use the same step RNG across all policies, including terminated lanes.
        b.rng = np.random.default_rng(seed + 1000 + 2 * i)
        length = np.random.default_rng(seed + 1000 + 2 * i).uniform(0.92, 1.55, n)
        won = (~done) & f & (t <= length)
        success += won.sum()
        clean += (won & (old == 0)).sum()
        elapsed += ~done
        _, alive, _ = b.step(a)
        done |= ~alive.numpy().astype(bool)
        b.rng = np.random.default_rng(seed + 1001 + 2 * i)
    assert done.all()
    return {
        "n": n,
        "safe": int(success),
        "clean": int(clean),
        "mean": round(float(elapsed.mean()), 3),
    }


def audit(folder, actors, images):
    rec = json.loads((folder / "trace.json").read_text())
    s = rec["summary"]
    assert s == json.loads((folder / "result.json").read_text())
    rows = rec["rows"]
    assert [r["t"] for r in rows] == list(range(s["ticks"]))
    states = rows + [rec["end"]]
    assert min(q["life"] for q in states) == s["min_hp"]
    assert min(q["air"] for q in states) == s["min_air"]
    assert s["first_air"] == next((r["t"] for r in rows if r["air"] >= 299), None)
    for t in [*range(0, len(rows), 2), len(rows)]:
        p = folder / f"{t}.jpg"
        assert p.stat().st_size > 0, p
        if images:
            with Image.open(p) as im:
                assert im.size == (512, 512)
                im.verify()
    count = 0
    if s["model"]:
        actor = actors[s["model"]]
        for r in rows:
            nav = r["nav"]
            if not nav.get("pick"):
                continue
            if "features" not in nav and s["group"] == "dev":
                continue
            net = actors["w2/frozen.pt"] if nav.get("expert") == "water" else actor
            y = net(torch.tensor([nav["features"]]))[0][0]
            assert int(y.argmax()) * 10 == nav["goal"]
            assert abs(float(y.softmax(0).max()) - nav["p"]) < 1.0e-5
            count += 1
    water = rec["spec"]["blocks"][0]
    x, _, z, X, _, Z, _ = water
    streak = 0
    landed = None
    safe = None
    for i, q in enumerate(states[1:], 1):
        gap = math.hypot(
            max(x - q["x"], 0, q["x"] - X - 1), max(z - q["z"], 0, q["z"] - Z - 1)
        )
        assert abs(rows[i - 1]["gap"] - gap) < 0.00051
        if landed is None and gap > 0 and abs(q["y"] - 64) < 0.02 and q["air"] >= 299:
            landed = i
        streak = (
            streak + 1
            if gap >= 2
            and q["air"] >= 299
            and q["y"] >= 63.98
            and q["life"] >= states[i - 1]["life"]
            else 0
        )
        if streak >= 12 and abs(q["y"] - 64) < 0.02:
            safe = i
            break
    assert landed == s["first_land"]
    assert (safe is not None) == (s["outcome"] == "safe")
    if safe:
        assert safe == len(rows)
    if s["group"] != "dev":
        start = rec["spec"]["start"]
        for i, k in enumerate(("x", "y", "z", "yaw", "pitch")):
            diff = states[0][k] - start[i]
            if k == "yaw":
                diff = (diff + 180) % 360 - 180
            assert abs(diff) < 0.04, (folder, k, diff)
        if s["arm"] == "ppo":
            assert s["model"] == "w2/frozen.pt"
            assert count or s["first_air"] is None
        if s["arm"] == "w3":
            assert s["model"] == "w3/frozen.pt"
            assert count or s["first_air"] is None
        if s["arm"] == "heuristic":
            assert s["model"] is None
        if s["arm"] != "rule":
            for row in rows:
                if row["phase"] not in ("swim", "align"):
                    continue
                diff = (row["nav"]["goal"] - row["yaw"] + 180) % 360 - 180
                assert abs(row["camera"][1] - np.clip(diff, -16, 16)) < 0.0001
                assert ("forward" in row["keys"]) == (abs(diff) < 40)
        assert states[0]["air"] == (
            300 if s["lane"] == "shallow" else 105 if s["group"] == "critical" else 175
        )
    return s, rec["spec"], count


def stats(v):
    times = [s["ticks"] for s in v]
    return {
        "n": len(v),
        "alive": sum(s["min_hp"] > 0 for s in v),
        "clean": sum(s["min_hp"] == 20 for s in v),
        "safe": sum(s["outcome"] == "safe" for s in v),
        "ticks": mean(times),
        "median": median(times),
        "worst": max(times),
        "stuck": sum(s["stuck"] for s in v),
        "min_air": min(s["min_air"] for s in v),
        "returns": sum(s["returns"] for s in v),
        "handoff": sum(s.get("ready") is not None for s in v),
        "mean_turn": mean(s["turn"] for s in v),
        "mean_path": mean(s["path"] for s in v),
    }


@torch.no_grad()
def check(root, images=False, sim=False, require_hold=False, require_expanded=False):
    torch.set_num_threads(1)
    torch.manual_seed(33103)
    arms = defaultdict(list)
    pairs = defaultdict(dict)
    specs = {}
    tested = 0
    decisions = defaultdict(int)
    actors = {}
    for p in sorted((root / "episodes").glob("*/*/result.json")):
        s = json.loads(p.read_text())
        k = s["model"]
        if s["arm"] == "w3" and "w2/frozen.pt" not in actors:
            actors["w2/frozen.pt"] = torch.jit.load(
                str(root / "models/w2/frozen.pt")
            ).eval()
        if k and k not in actors:
            actors[k] = torch.jit.load(
                str(root / "models" / k), map_location="cpu"
            ).eval()
        s, spec, n = audit(p.parent, actors, images)
        tested += n
        g, arm = s["group"], s["arm"]
        decisions[g] += n
        key = g, s["lane"], s["variant"]
        assert specs.setdefault(key, spec) == spec
        assert arm not in pairs[key]
        pairs[key][arm] = s
        arms[g + "/" + arm].append(s)
    paired = {}
    for g in sorted({k[0] for k in pairs}):
        for left, right in [
            ("rule", "ppo"),
            ("heuristic", "ppo"),
            ("v2", "ppo"),
            ("ppo", "w3"),
            ("heuristic", "w3"),
            ("rule", "w3"),
        ]:
            rows = [
                (v[left]["ticks"], v[right]["ticks"])
                for k, v in pairs.items()
                if k[0] == g and right in v and left in v
            ]
            if rows:
                paired[g + "/" + left + "-vs-" + right] = {
                    "n": len(rows),
                    "faster": sum(a > b for a, b in rows),
                    "tied": sum(a == b for a, b in rows),
                    "slower": sum(a < b for a, b in rows),
                    "mean_saved": mean(a - b for a, b in rows),
                }
    if require_hold or require_expanded:
        hold = [v for k, v in pairs.items() if k[0] == "hold"]
        assert len(hold) == 16 and all(
            set(v) - {"w3"} == {"rule", "heuristic", "ppo"} for v in hold
        )
        assert decisions["hold"] > 0
        assert {(k[1], k[2]) for k in pairs if k[0] == "hold"} == {
            (lane, v)
            for v in (2, 3)
            for lane in (
                "deep",
                "shallow",
                "slot",
                "roof",
                "cliff",
                "forest",
                "wide",
                "bend",
            )
        }
    if require_expanded:
        assert all("w3" in v for v in hold)
        for group, lane, vs, expected in (
            ("critical", "roof", range(4, 8), {"ppo", "w3", "rule"}),
            ("extra", "bend", range(8, 12), {"heuristic", "ppo", "w3"}),
        ):
            assert {k for k in pairs if k[0] == group} == {(group, lane, v) for v in vs}
            assert all(set(pairs[group, lane, v]) == expected for v in vs)
    for name, v in arms.items():
        assert len({s["limit"] for s in v}) == 1, name
    result = {
        "arms": {k: stats(v) for k, v in arms.items()},
        "paired": paired,
        "checked_decisions": tested,
        "checks_per_group": dict(decisions),
        "episodes": sum(map(len, arms.values())),
    }
    if sim:
        actor = torch.jit.load(str(root / "models/w2/frozen.pt")).eval()
        result["simulation"] = {
            k: simulated(m)
            for k, m in [
                ("untrained", Actor(True)),
                ("heuristic", None),
                ("ppo", actor),
            ]
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--images", action="store_true")
    p.add_argument("--sim", action="store_true")
    p.add_argument("--require-hold", action="store_true")
    p.add_argument("--require-expanded", action="store_true")
    a = p.parse_args()
    report = check(**vars(a))
    (a.root / "audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
