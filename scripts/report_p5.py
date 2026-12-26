"""Create a local replay site from complete, paired traces only."""

import json
import os
import shutil
import sys
from pathlib import Path


def build(root, model):
    site = root / "public"
    site.mkdir(exist_ok=True)
    groups = {}
    for path in sorted((root / "episodes").glob("*/*/result.json")):
        r = json.loads(path.read_text())
        kind = r["group"]
        group = {"base": "legacy", "adapt": "legacy", "probe": "fix"}.get(kind, kind)
        data = json.loads((path.parent / "trace.json").read_text())
        dest = site / kind / path.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in [*path.parent.glob("*.jpg"), path.parent / "trace.json"]:
            if not (dest / f.name).exists():
                os.link(f, dest / f.name)
        r["pathURL"] = dest.relative_to(site).as_posix()
        r["walkIdle"] = sum(
            any(k in a["keys"] for k in ("forward", "left", "right", "back"))
            and a["ds"] < 0.04
            and a["phase"] not in ("pickup", "collect", "clear_pickup", "around")
            for a in data["rows"]
        )
        r["survived"] = int(r["outcome"] in ("got", "timeout") and r["hp"] > 0)
        r["cost"] = r["ticks"] if r["outcome"] == "got" else r["limit"]
        groups.setdefault(group, {}).setdefault(r["name"], {})[r["arm"]] = r
    for key, row in groups.get("pickup", {}).items():
        row["old"] = groups["test"][key][model]
    for extra, reference in [
        ("walk", "finish"),
        ("peek", "confirm"),
        ("vine", "canopy"),
    ]:
        for key, row in groups.get(extra, {}).items():
            row["old"] = groups[reference][key][model]
    for key, row in groups.get("retrieve", {}).items():
        row["old"] = groups["finish"][key][model]
    for group in ("test", "stress", "confirm", "canopy", "extra", "brake", "cliff"):
        if group in groups:
            plan = json.loads((root / "freeze" / group / "plan.json").read_text())
            paired = {
                k: groups[group][k]
                for k in plan["scenes"]
                if set(groups[group].get(k, {})) == set(plan["arms"])
            }
            if paired:
                groups[group] = paired
            else:
                del groups[group]
    curves = {}
    for d in (root / "models").glob("seed*"):
        if (d / "best.json").exists():
            curves[d.name] = dict(
                best=json.loads((d / "best.json").read_text()),
                data=list(
                    map(json.loads, (d / "train.jsonl").read_text().splitlines())
                ),
            )
    for src, name in (
        (root / "models" / f"{model}.pt", "P5.torchscript"),
        (Path(__file__).with_name("p5_view.html"), "index.html"),
    ):
        shutil.copyfile(src, site / (name + ".tmp"))
        (site / (name + ".tmp")).replace(site / name)
    tmp = site / "index.tmp"
    tmp.write_text(json.dumps(dict(groups=groups, curves=curves, model=model)))
    tmp.replace(site / "index.json")
    from scripts.p5_stats import stats

    stats(root)


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
