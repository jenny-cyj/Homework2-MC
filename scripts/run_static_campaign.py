"""Enqueue matched fixed-resource MineRL trials and run persistent local clients."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.report_static import report

DRY = ("flat", "step", "stairs", "wall", "mix", "gate", "slalom")
POOLS = ("water", "lava", "bank", "shore")


def schedule(model, extended=False, candidate_only=False):
    if candidate_only:
        for job in schedule(model, extended=True):
            if (
                job["group"] == "audit" and job["arm"] in {"rule", "same", "guard"}
            ) or (job["group"] == "risk" and job["arm"] in {"rule", "ppo"}):
                yield job
        return
    for variant in (6, 7):
        for item in ("wood", "coal"):
            for lane in DRY:
                for arm in ("rule", "shared", "ppo"):
                    yield {
                        "group": "final",
                        "item": item,
                        "lane": lane,
                        "variant": variant,
                        "arm": arm,
                        "model": model if arm == "ppo" else None,
                    }
    for variant, item in [(8, "wood"), (9, "coal")]:
        for lane in POOLS:
            for arm in ("rule", "ppo"):
                yield {
                    "group": "risk",
                    "item": item,
                    "lane": lane,
                    "variant": variant,
                    "arm": arm,
                    "model": model if arm == "ppo" else None,
                }

    if extended:
        for variant, item, extra in [
            (2, "wood", "stairs"),
            (3, "coal", "gate"),
            (4, "coal", "mix"),
            (5, "wood", "wall"),
        ]:
            for lane in ("slalom", extra):
                for arm in ("shared", "ppo", "close", "guard", "same", "rule"):
                    yield {
                        "group": "audit",
                        "variant": variant,
                        "item": item,
                        "lane": lane,
                        "arm": arm,
                        "model": model
                        if arm not in ("shared", "same", "rule")
                        else None,
                    }
        for group, variant, item in [
            ("final", 7, "coal"),
            ("final", 7, "wood"),
            ("check", 10, "coal"),
        ]:
            yield {
                "group": group,
                "variant": variant,
                "item": item,
                "lane": "slalom",
                "arm": "live",
                "model": model,
            }
        for variant, item in [(10, "coal"), (11, "wood")]:
            for lane in ("flat", "stairs", "gate", "slalom", "mix"):
                for arm in ("shared", "ppo"):
                    yield {
                        "group": "check",
                        "variant": variant,
                        "lane": lane,
                        "item": item,
                        "arm": arm,
                        "model": model if arm == "ppo" else None,
                    }
        for variant, item in [(8, "wood"), (9, "coal")]:
            for lane in POOLS:
                yield {
                    "group": "risk",
                    "variant": variant,
                    "lane": lane,
                    "item": item,
                    "arm": "v4",
                    "model": "p4/best.pt",
                }
        for lane in DRY:
            for item in ("wood", "coal"):
                yield {
                    "group": "final",
                    "variant": 7,
                    "lane": lane,
                    "item": item,
                    "arm": "tuned",
                    "model": model,
                }
        yield {
            "group": "final",
            "variant": 6,
            "lane": "step",
            "item": "wood",
            "arm": "pickup",
            "model": model,
        }


def enqueue(root, jobs):
    (root / "log").mkdir(exist_ok=True, parents=True)
    queue = root / "queue"
    queue.mkdir(exist_ok=True)
    if (root / "stop").exists() or any(root.glob("worker*.job")):
        raise RuntimeError("Use a new run directory without active or interrupted jobs")
    if any(queue.glob("*.json")):
        raise FileExistsError(queue)
    pending = {}
    for job in jobs:
        if job["model"] and not (root / "models" / job["model"]).is_file():
            raise FileNotFoundError(job["model"])
        name = "{group}_{variant}_{lane}_{item}_{arm}".format(**job)
        folder = (
            root
            / "episodes"
            / job["group"]
            / "{item}_{lane}_{variant}_{arm}".format(**job)
        )
        if folder.exists():
            raise FileExistsError(folder)
        if name in pending:
            raise ValueError(f"Duplicate job: {name}")
        pending[name] = job
    for name, job in pending.items():
        with (queue / (name + ".json")).open("x") as f:
            json.dump(job, f)


def run(root, count):
    processes = []
    cache = {}
    try:
        for i in range(count):
            with (root / "log" / f"client{i}.log").open("a") as log:
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "scripts.static_course",
                            str(root),
                            str(i),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        while any((root / "queue").glob("*.json")) or any(root.glob("worker*.job")):
            report(root, cache)
            if not any(proc.poll() is None for proc in processes):
                raise RuntimeError("All clients exited early. Inspect log/client*.log")
            time.sleep(4)
    finally:
        (root / "stop").touch()
        for proc in processes:
            proc.wait()
        report(root, cache)
    if any(p.returncode for p in processes) or any((root / "log").glob("*.failed")):
        raise RuntimeError("Incomplete evaluation. See log/*.failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--model", default="p3/best.pt", help="TorchScript file relative to ROOT/models"
    )
    parser.add_argument("--clients", type=int, default=3, choices=(1, 2, 3))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--extended", action="store_true")
    selection.add_argument(
        "--candidate",
        action="store_true",
        help="Only evaluate the final controller and its matched baselines",
    )
    args = parser.parse_args()
    enqueue(args.root, schedule(args.model, args.extended, args.candidate))
    run(args.root, args.clients)
