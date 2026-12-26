"""Report complete pairs and requeue only unloaded-world startup failures."""

import json
import sys
import time
from pathlib import Path

from scripts.report_p5 import build


def selected(root):
    return [
        g
        for g in ("test", "stress", "confirm", "canopy", "extra", "brake", "cliff")
        if (root / "freeze" / g / "plan.json").exists()
    ]


def check(root):
    count = 0
    for group in selected(root):
        plan = json.loads((root / "freeze" / group / "plan.json").read_text())
        for name in plan["scenes"]:
            for arm in plan["arms"]:
                folder = root / "episodes" / group / f"{name}_{arm}"
                count += int((folder / "result.json").exists())
    return count


def retry(root):
    for f in list((root / "log").glob("*.failed")):
        cfg = json.loads(f.read_text())
        if cfg.get("group") not in selected(root):
            continue
        folder = root / "episodes" / cfg["group"] / (cfg["name"] + "_" + cfg["arm"])
        if (folder / "result.json").exists():
            continue
        job = root / "queue" / (f.stem + ".json")
        if job.exists():
            continue
        if any(x.read_bytes() == f.read_bytes() for x in root.glob("worker*.job")):
            continue
        attempts = len(list((root / "log").glob(f.stem + ".unloaded-*")))
        if attempts >= 4 or not (folder / "unloaded.png").exists():
            raise RuntimeError(f"Check {f} before resuming")
        archive = root / "log" / (f.stem + f".unloaded-{attempts + 1}")
        folder.rename(archive)
        f.rename(archive / "job.json")
        tmp = job.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg))
        tmp.rename(job)
        print("Retry after empty sky", job)


def watch(root):
    total = 0
    for g in selected(root):
        plan = json.loads((root / "freeze" / g / "plan.json").read_text())
        total += len(plan["scenes"]) * len(plan["arms"])
    previous = -1
    last = time.monotonic()
    while True:
        try:
            retry(root)
        except FileNotFoundError:
            continue
        n = check(root)
        if n != previous:
            print(n, "/", total)
            build(root, "v2rgb")
            last = time.monotonic()
            previous = n
        if n == total:
            return
        if (root / "stop").exists() or time.monotonic() - last > 1200:
            raise RuntimeError("Interrupted or no clients progressing")
        time.sleep(10)


if __name__ == "__main__":
    watch(Path(sys.argv[1]))
