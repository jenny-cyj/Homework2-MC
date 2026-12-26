"""Check decisions on logged PNGs and state. Does not simulate counterfactual steps."""

import argparse
import os
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from mc_rl.unified import build_unified


def check(path, agent):
    rows = json.loads((path / "trace.json").read_text())["rows"]
    env = SimpleNamespace(
        action_repeat=1, action_space=SimpleNamespace(no_op=lambda: {"camera": [0, 0]})
    )
    n = 0
    rgb = None
    for row in rows:
        t = row["t"]
        if row["decision"]:
            rgb = np.array(Image.open(path / f"{t}.png"))
            n += 1
        obs = {
            "pov": rgb,
            "life_stats": {"life": row["life"], "air": row["air"]},
            "inventory": dict(
                beef=row["meat"],
                **{
                    k: row[k] for k in ("coal", "log", "wooden_sword", "wooden_pickaxe")
                },
            ),
            "location_stats": {
                "xpos": row["x"],
                "ypos": row["y"],
                "zpos": row["z"],
                "yaw": row["yaw"],
                "pitch": row["pitch"],
            },
            "equipped_items": {"mainhand": {"type": row["hand"]}},
        }
        before = agent.mem.decisions if t else 0
        cmd = agent(obs, env)
        actual = (
            agent.mem.decisions != before,
            agent.stage,
            agent.phase,
            agent.pending,
        )
        recorded = (row["decision"], row["stage"], row["phase"], row["macro"])
        if actual != recorded or not np.allclose(cmd["camera"], row["camera"]):
            print(path.name, "first difference", t, actual, recorded)
            return False
    print(path.name, len(rows), "ticks", n, "decisions OK")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--group", default="hold")
    p.add_argument(
        "--device",
        default=os.environ.get(
            "MC_YOLO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        ),
    )
    p.add_argument("--reference", choices=("u2", "memory"), default="memory")
    args = p.parse_args()
    model = build_unified(dynamic=True, search_memory=True, device=args.device)
    pairs_file = args.root / "pairs.json"
    if pairs_file.exists():
        folders = [
            args.root / arm["folder"]
            for pair in json.loads(pairs_file.read_text())
            if pair["group"] == args.group
            for arm in pair["arms"]
            if arm["arm"] == args.reference
        ]
    else:
        folders = [
            f.parent
            for f in sorted(
                (args.root / "episodes" / args.group).glob(
                    f"*_{args.reference}/result.json"
                )
            )
        ]
    matches = [check(folder, model) for folder in folders]
    if not matches or not all(matches):
        raise SystemExit(1)
