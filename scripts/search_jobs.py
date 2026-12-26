import argparse
import json
from pathlib import Path


def enqueue(root, group, lanes, variants, arms):
    for v in variants:
        for order, lane in enumerate(lanes):
            for i, arm in enumerate(arms if (v + order) % 2 == 0 else arms[::-1]):
                job = {
                    "lane": lane,
                    "variant": v,
                    "group": group,
                    "arm": arm,
                    "limit": {"cow": 360, "empty": 200}.get(lane, 240),
                }
                name = f"{group}_{v}_{order}_{i}_{lane}_{arm}"
                tmp = root / "queue" / (name + ".tmp")
                with tmp.open("x") as f:
                    json.dump(job, f)
                tmp.rename(tmp.with_suffix(".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("group")
    p.add_argument("variants", type=int, nargs="+")
    p.add_argument("--arms", nargs="+", default=["u2", "memory"])
    p.add_argument(
        "--lanes",
        nargs="+",
        default=[
            "crown",
            "slope",
            "near",
            "rear",
            "grove",
            "ore",
            "cow",
            "empty",
            "bank",
        ],
    )
    a = p.parse_args()
    enqueue(a.root, a.group, a.lanes, a.variants, a.arms)
