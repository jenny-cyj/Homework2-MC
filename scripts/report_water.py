"""Publish only completed episodes, with paths relative to this run."""

import argparse
import json
import time
from pathlib import Path


def publish(root):
    source = Path(__file__).with_name("water_view.html")
    results = []
    for file in sorted((root / "episodes").glob("*/*/result.json")):
        results.append(
            dict(
                json.loads(file.read_text()),
                url=file.parent.relative_to(root).as_posix(),
            )
        )
    runs = {}
    for log in sorted((root / "models").glob("*/train.jsonl")):
        runs[log.parent.name] = [
            json.loads(line)
            for line in log.read_text().splitlines()
            if line.endswith("}")
        ]
    data = {
        "results": results,
        "runs": runs,
        "pending": len(list((root / "queue").glob("*.json")))
        + len(list(root.glob("worker*.job"))),
        "package": (root / "water_ppo.zip").exists(),
    }
    for dest, value in [
        ("index.json", json.dumps(data)),
        ("index.html", source.read_text()),
    ]:
        p = root / dest
        if not p.exists() or p.read_text() != value:
            tmp = p.with_suffix(".tmp" + p.suffix)
            tmp.write_text(value)
            tmp.replace(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    while True:
        publish(args.root)
        if not args.watch or (args.root / "stop").exists():
            break
        time.sleep(5)
