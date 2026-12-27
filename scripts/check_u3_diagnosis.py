"""Read-only checks for the Route 4 B fixed-ten report. No game or model imports."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

REPORT = Path(__file__).resolve().parents[1] / "reports" / "route4" / "coalLongB"
SEEDS = (11, 23, 47, 83, 149, 211, 307, 401, 503, 607)
EVENTS = {
    "log": "首木", "wooden_pickaxe": "首木镐", "meat": "首肉", "coal": "首煤",
    "torch_placed": "首放火把", "cooked": "首烤肉", "sealed": "首封口", "damage": "首伤",
}
PREY = {"Cow": "牛", "Chicken": "鸡", "Pig": "猪", "Sheep": "羊"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_csv(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_maps(seed, rows, diag):
    check([x["repeat"] for x in rows] == ["1", "2", "3"], f"{seed} repeats")
    distances = []
    for row in rows:
        for field in ("coal_mask_diff", "air_mask_diff", "overlap_coal_diff"):
            check(int(row[field]) == 0, f"{seed} {field}")
        for field in ("cells", "sectors", "coal_blocks", "air_adjacent", "overlap_cells"):
            check(row[field] == rows[0][field], f"{seed} inconsistent {field}")
        for field, label in (("search_coal", "寻煤十格内煤块"), ("search_air", "其中临空"),
                             ("search_los_frames", "几何可见图")):
            expected = diag[label] if int(diag["寻煤刻"]) else ""
            check(row[field] == expected, f"{seed} {field}")
        if int(diag["狩猎刻"]):
            check(row["nearest_prey"] in PREY, f"{seed} invalid prey")
            distances.append(float(row["distance"]))
        else:
            check(not row["nearest_prey"] and not row["distance"], f"{seed} no hunt")
    label = "—"
    if distances:
        kind = "、".join(dict.fromkeys(PREY[r["nearest_prey"]] for r in rows))
        label = f"{kind} {min(distances):.2f}"
        if max(distances) != min(distances):
            label += f"–{max(distances):.2f}"
    check(label == diag["重建最近可获肉动物及距离"], f"{seed} distance")


def check_recording(root, seed, diag, events):
    # Resolve by seed and completion file, never choose a retry by directory order.
    games = [f.parent for f in root.glob(f"game_*_{seed}_*/completed.json")]
    check(len(games) == 1, f"{seed} expected one completed recording, got {len(games)}")
    game = games[0]
    result = json.loads((game / "completed.json").read_text(encoding="utf-8"))
    ep = result["episode"]
    check(ep["seed"] == seed and ep["survival_steps"] == int(diag["生存刻"]), f"{seed} score")
    check(ep["completed_day"] == bool(int(diag["完成全天"])), f"{seed} outcome")
    for field in ("life", "food"):
        check(float(ep[field]) == float(events[field]), f"{seed} {field}")
    for key in list(EVENTS) + ["wooden_sword", "cobblestone", "torch", "ate", "indoor_lit"]:
        check(str(result["events"].get(key, "")) == events[key], f"{seed} {key}")

    frames = {int(p.stem) for p in game.iterdir()
              if p.suffix in (".jpg", ".png") and p.stem.isdigit()}
    actual = Counter()
    striking = False
    with (game / "rows.jsonl").open(encoding="utf-8") as stream:
        for tick, line in enumerate(stream):
            row = json.loads(line)
            stage, phase = row[8:10]
            actual["生存刻"] += 1
            actual["圆石峰值"] = max(actual["圆石峰值"], row[14])
            actual["狩猎刻"] += stage == "hunt"
            actual["寻煤刻"] += stage == "coal"
            actual["掘进刻"] += stage == "bore"
            actual["狩猎图"] += stage == "hunt" and tick in frames
            actual["寻煤图"] += stage == "coal" and tick in frames
            actual["地表挖掘输入刻"] += stage == "coal" and "attack" in row[19]
            actual["掘进攻击输入刻"] += stage == "bore" and "attack" in row[19]
            now = stage == "hunt" and phase == "strike"
            actual["挥剑段"] += now and not striking
            striking = now
    for key, value in actual.items():
        check(value == int(diag[key]), f"{seed} recording {key}={value}, report={diag[key]}")
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Optional original U3 parallel_results folder")
    args = parser.parse_args()
    trials = load_csv("resource_rounds.csv")
    scores = load_csv("milestones.csv")
    diagnoses = load_csv("diagnosis.csv")
    check([int(d["种子"]) for d in diagnoses] == list(SEEDS), "diagnosis seeds")
    check([int(e["seed"]) for e in scores] == list(SEEDS), "milestone seeds")
    check(len(trials) == len(SEEDS) * 3, "map repeats")
    images = 0
    for seed, diag, events in zip(SEEDS, diagnoses, scores):
        check(diag["生存刻"] == events["survival_steps"], f"{seed} steps")
        check(events["completed_day"] == str(bool(int(diag["完成全天"]))), f"{seed} completion")
        for key, name in EVENTS.items():
            check(diag[name] == events[key], f"{seed} {name}")
        check_maps(seed, [r for r in trials if int(r["seed"]) == seed], diag)
        if args.results:
            images += check_recording(args.results, seed, diag, events)
    steps = [int(d["生存刻"]) for d in diagnoses]
    done = sum(int(d["完成全天"]) for d in diagnoses)
    print(f"Completed {done}/{len(steps)}, median {median(steps)}, steps {sum(steps)}")
    print(" ".join(f"{key}={sum(bool(e[key]) for e in scores)}"
                   for key in ("meat", "cobblestone", "coal", "torch_placed", "cooked", "sealed")))
    print(f"Map snapshots {sum(int(r['sectors']) for r in trials)}, {len(trials)} map rounds")
    if args.results:
        print(f"Recordings checked, {images} saved frames")


if __name__ == "__main__":
    main()
