"""Queue one matched arm, never overwriting a completed episode."""

import argparse
import json
from pathlib import Path


def queue(root, group, arm, variants, lanes, model=None, limit=420):
    root = Path(root)
    (root / "queue").mkdir(parents=True, exist_ok=True)
    for v in variants:
        for i, lane in enumerate(lanes):
            name = f"{lane}_{v}_{arm}"
            path = root / "queue" / f"{group}_{v:03}_{i:02}_{name}.json"
            if (root / "episodes" / group / name).exists() or path.exists():
                continue
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "group": group,
                        "arm": arm,
                        "variant": v,
                        "lane": lane,
                        "model": model,
                        "limit": limit,
                    }
                )
            )
            tmp.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "group", "arm"):
        p.add_argument(k)
    p.add_argument("variants", nargs="+", type=int)
    p.add_argument(
        "--lanes",
        nargs="+",
        default=["shallow", "deep", "cliff", "slot", "forest", "wide", "roof", "bend"],
    )
    p.add_argument("--model")
    p.add_argument("--limit", type=int, default=420)
    queue(**vars(p.parse_args()))
