"""Paired end-to-end costs and action diagnostics. Include failures at the full budget."""

import json
import sys
from pathlib import Path
from statistics import mean


def summary(rows):
    wins = [r for r in rows if r["outcome"] == "got"]
    return dict(
        n=len(rows),
        got=len(wins),
        survived=sum(r["survived"] for r in rows),
        full_hp=sum(r["hp"] == 20 for r in rows),
        cost=round(mean(r["cost"] for r in rows), 2),
        success_ticks=round(mean(r["ticks"] for r in wins), 2) if wins else None,
        turn=round(mean(r["turn"] for r in rows), 1),
        jerk=round(mean(r["jerk"] for r in rows), 1),
        active=sum(r["decisions"] > 0 for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("decisions", "stuck", "idle", "moving", "walkIdle")
        },
    )


def paired(base, candidate):
    both = [
        (a, b) for a, b in zip(base, candidate) if a["outcome"] == b["outcome"] == "got"
    ]
    delta = [a["cost"] - b["cost"] for a, b in zip(base, candidate)]
    return dict(
        faster=sum(d > 0 for d in delta),
        tied=delta.count(0),
        slower=sum(d < 0 for d in delta),
        saved=round(mean(delta), 2),
        common=len(both),
        saved_common=round(mean(a["cost"] - b["cost"] for a, b in both), 2)
        if both
        else None,
        win_only=[
            a["name"]
            for a, b in zip(base, candidate)
            if a["outcome"] != "got" and b["outcome"] == "got"
        ],
        lost_only=[
            a["name"]
            for a, b in zip(base, candidate)
            if b["outcome"] != "got" and a["outcome"] == "got"
        ],
    )


def stats(root):
    site = root / "public"
    data = json.loads((site / "index.json").read_text())
    result = {}
    for group, cases in data["groups"].items():
        arms = sorted({a for case in cases.values() for a in case})
        paired_cases = [case for case in cases.values() if set(case) == set(arms)]
        result[group] = {}
        for task in ["all", "wood", "coal", "natural", "controlled"]:
            rows = [
                case
                for case in paired_cases
                if task in ("all", case[arms[0]]["item"], case[arms[0]]["kind"])
            ]
            if not rows:
                continue
            stats = {arm: summary([case[arm] for case in rows]) for arm in arms}
            if data["model"] in arms:
                for a in arms:
                    if a == data["model"]:
                        continue
                    stats[a]["vs_p5"] = paired(
                        [c[a] for c in rows], [c[data["model"]] for c in rows]
                    )
            result[group][task] = stats
    metrics = site / "metrics.json"
    tmp = metrics.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(metrics)
    return result


if __name__ == "__main__":
    result = stats(Path(sys.argv[1]))
    for group in sys.argv[2:]:
        for a, r in result.get(group, {}).get("all", {}).items():
            print(
                group,
                a,
                *(
                    r[k]
                    for k in (
                        "got",
                        "n",
                        "survived",
                        "cost",
                        "turn",
                        "stuck",
                        "idle",
                        "moving",
                        "decisions",
                    )
                ),
            )
