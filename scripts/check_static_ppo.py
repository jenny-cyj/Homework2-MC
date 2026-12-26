"""Audit replay consistency and actor decisions without starting Minecraft."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mc_rl.static_policy import KEYS
from mc_rl.static_vision import geometry
from scripts.report_static import aggregate, metrics
from scripts.run_static_campaign import schedule
from scripts.train_static_ppo import Batch


def simulated(actor, pools, seed, n=2048):
    """One trajectory per initial scene. Do not overweight short episodes."""
    batch = Batch(n, seed, pools=pools)
    done = np.zeros(n, bool)
    reached = clean = 0
    for _ in range(25):
        a = actor(batch.obs())[0].argmax(1).numpy()
        _, alive, _ = batch.step(a)
        reached += int((~done & batch.arrived).sum())
        clean += int((~done & batch.clean).sum())
        done |= ~alive.numpy().astype(bool)
        if done.all():
            break
    assert done.all()
    return {"n": n, "reached": reached, "clean": clean}


def audit_episode(folder, actors, images=False):
    data = json.loads((folder / "trace.json").read_text())
    rows = data["rows"]
    assert data["summary"] == json.loads((folder / "result.json").read_text())
    r = metrics(data)
    assert [row["t"] for row in rows] == list(range(r["ticks"]))
    assert r["got"] == (data["end"]["coal" if r["item"] == "coal" else "log"] > 0)
    for t in [*range(0, r["ticks"], 2), r["ticks"]]:
        f = folder / f"{t}.jpg"
        assert f.stat().st_size > 0, f
        if images:
            with Image.open(f) as img:
                img.verify()
    if r["model"]:
        actor = actors[r["model"]]
        with Image.open(folder / "0.png") as img:
            revised = r["group"] in ("check", "risk", "audit") or r["arm"] in (
                "tuned",
                "live",
            )
            opening = geometry(np.asarray(img), rows[0], r["item"], adaptive=revised)
        observed = rows[0]["nav"].get("perception")
        if rows[0]["nav"].get("handoff") == "no_visual_goal":
            assert opening is None, folder
        if observed:
            for k in ["goal", "steps", "walls", "pools"]:
                assert observed.get(k, []) == opening[k], (folder, k)
        strides = [row for row in rows[::4] if "action" in row["nav"]]
        if strides:
            x = torch.tensor([row["nav"]["features"] for row in strides])
            probabilities = actor(x)[0].softmax(1).numpy()
            for row, probs in zip(strides, probabilities):
                nav = row["nav"]
                np.testing.assert_allclose(probs, nav["probabilities"], atol=2e-5)
                assert int(np.argmax(probs)) == nav.get("requested", nav["action"])
                probs[nav.get("masked", [])] = -1
                assert int(np.argmax(probs)) == nav["action"], folder
                keys = KEYS[nav["action"] % 5].split() + (
                    ["jump"] if nav["action"] >= 5 else []
                )
                assert keys == row["keys"], folder
    r["near_idle"] = r["small_steps"]
    r["nav_decisions"] = sum("action" in row["nav"] for row in rows[::4])
    return data["spec"], r


@torch.inference_mode()
def check(
    root,
    images=False,
    partial=False,
    stress=False,
    extended=False,
    candidate_only=False,
):
    torch.set_num_threads(1)
    expected = list(schedule("p3/best.pt", extended, candidate_only))
    cases = defaultdict(dict)
    specs = {}
    actors = {}
    for job in expected:
        folder = (
            root
            / "episodes"
            / job["group"]
            / "{item}_{lane}_{variant}_{arm}".format(**job)
        )
        if partial and not (folder / "result.json").is_file():
            continue
        summary = json.loads((folder / "result.json").read_text())
        if summary["model"] and summary["model"] not in actors:
            actors[summary["model"]] = torch.jit.load(
                str(root / "models" / summary["model"]), map_location="cpu"
            ).eval()
        spec, r = audit_episode(folder, actors, images)
        key = job["group"], job["item"], job["lane"], job["variant"]
        assert all(job[k] == r[k] for k in job if k != "model")
        assert specs.setdefault(key, spec) == spec
        cases[key][r["arm"]] = r
    stats = {}
    for group, lanes in [
        ("final", None),
        ("complex", {"gate", "step", "stairs", "wall", "slalom", "mix"}),
        ("flat", {"flat"}),
        ("audit", None),
        ("check", None),
        ("check_complex", {"gate", "stairs", "slalom", "mix"}),
        ("retest", None),
        ("retest_complex", {"gate", "step", "stairs", "wall", "slalom", "mix"}),
        ("risk", None),
        ("across", {"lava", "water"}),
        ("aside", {"shore", "bank"}),
    ]:
        is_pool = group in ("risk", "across", "aside")
        arms = ["rule", "ppo"] if is_pool else ["rule", "shared", "ppo"]
        split = "risk" if is_pool else "final"
        if group == "audit":
            split = "audit"
            arms = (
                ["rule", "same", "guard"]
                if candidate_only
                else ["rule", "same", "shared", "ppo", "close", "guard"]
            )
        elif group.startswith("check"):
            split = "check"
            arms = ["shared", "ppo"]
        elif group.startswith("retest"):
            arms = ["rule", "ppo", "tuned"]
        elif is_pool and extended:
            arms.append("v4")
        candidate = (
            "tuned"
            if group.startswith("retest")
            else "guard"
            if group == "audit"
            else "ppo"
        )
        pairs = [
            p
            for (g, _, lane, _), p in cases.items()
            if g == split and (not lanes or lane in lanes) and all(a in p for a in arms)
        ]
        if not pairs:
            continue
        stats[group] = {}
        for arm in arms:
            rr = [p[arm] for p in pairs]
            stats[group][arm] = dict(
                aggregate(rr),
                near_idle=sum(r["near_idle"] for r in rr),
                small_moves=sum(r["stalled_steps"] for r in rr),
                control_free=sum(r["nav_decisions"] == 0 for r in rr),
                decisions=sum(r["nav_decisions"] for r in rr),
                handoffs=sum(bool(r["handoff"]) for r in rr),
                median=statistics.median(r["duration"] for r in rr),
                clearance=min(
                    (r["clearance"] for r in rr if r["clearance"] is not None),
                    default=None,
                ),
                ppo_faster=sum(
                    p[candidate]["duration"] < p[arm]["duration"] for p in pairs
                ),
                ppo_slower=sum(
                    p[candidate]["duration"] > p[arm]["duration"] for p in pairs
                ),
            )
    if stress:
        stats["simulation"] = {
            k: [simulated(actor, pools, 7801) for pools in (False, True)]
            for k, actor in actors.items()
        }
    print(json.dumps(stats, indent=2))
    if not partial:
        (root / "audit.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--stress", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--extended", action="store_true")
    selection.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    check(
        args.root, args.images, args.partial, args.stress, args.extended, args.candidate
    )
