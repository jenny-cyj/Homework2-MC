"""Recount the public Route 4 diagnostic tables using only the standard library.

Run python verify_tables.py [folder]. Data files default to the script directory.
This checks consistency, not the underlying images or the accuracy of human labels.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SEEDS = [11, 23, 47, 83, 149, 211, 307, 401, 503, 607]
PREY = {"cow", "pig", "sheep", "chicken"}


def load(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["arm"], int(row["seed"])


def check(folder, complete=True):
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    games = load(folder, "episodes")
    totals = load(folder, "totals")
    arms = [r["arm"] for r in totals]
    assert len(set(arms)) == len(arms) and set(arms) == {r["arm"] for r in games}
    assert arms and set(arms) <= {"V4", "V51", "U3C"}
    by_game = {key(r): r for r in games}
    assert len(games) == len(by_game)
    events = defaultdict(dict)
    for e in load(folder, "encounters"):
        k, t = key(e), int(e["t"])
        assert k in by_game and t not in events[k], (k, t)
        n = int(by_game[k]["observations"])
        assert 0 <= t < n and e["target"] in PREY | {"wolf", "horse", "scenery", "drop", "unclear"}
        assert {e["lock"], e["attack_start"]} <= {"0", "1"} and "1" in (e["lock"], e["attack_start"])
        assert e["exact_frame"] in ("0", "1")
        if e["frame_before"]:
            assert 0 <= int(e["frame_before"]) < t
        if e["frame_after"]:
            assert t < int(e["frame_after"]) < n
        assert e["exact_frame"] == "1" or e["frame_before"] or e["frame_after"]
        assert (e["matches"] == "1") == bool(e["top"])
        events[k][t] = e

    for k, game in by_game.items():
        n = int(game["observations"])
        assert n == int(game["survival_steps"]) and 0 < int(game["frames"]) <= n
        assert game["pending"] == "0"
        assert game["meat_method"] in ("none", "hunt", "pickup", "unclear")
        got = game["meat_method"] != "none"
        assert got == bool(game["first_meat"]) == (int(game["peak_meat"]) > 0)
        assert got == bool(game["meat_evidence"]) == bool(game["meat_frames"])
        died = game["alive"] == "0"
        assert died == bool(game["death_cause"]) == bool(game["zero_life_t"])
        for field in ("first_meat", "meat_frames", "zero_life_t", "death_frames"):
            assert all(0 <= int(t) < n for t in game[field].split())
        for flag, name in (("lock", "locks"), ("attack_start", "attacks")):
            targets = [e["target"] for e in events[k].values() if e[flag] == "1"]
            assert len(targets) == int(game[name]), (k, name)
            for tag in ("horse", "unclear"):
                assert targets.count(tag) == int(game[tag + "_" + name]), (k, name, tag)
            if name == "attacks":
                assert sum(t in PREY for t in targets) == int(game["prey_attacks"])

    if (folder / "stages.csv").exists():
        stages = load(folder, "stages")
        controlled = [g for g in games if g["arm"] == "U3C"]
        assert controlled and [key(g)[1] for g in controlled] == [int(r["seed"]) for r in stages]
        for g, stage in zip(controlled, stages):
            total_ticks = sum(int(stage[k + "_ticks"]) for k in ("hunt", "search_coal", "bore", "water", "cook"))
            assert 0 <= int(stage["relock_ticks"]) <= int(stage["hunt_ticks"])
            assert total_ticks <= int(g["observations"])
            assert g["boxes_reviewed"] == stage["boxes_reviewed"]
            assert 0 <= int(stage["boxes_kept"]) <= int(g["boxes_reviewed"]) - int(g["horse_veto"])
            assert len(stage["bore_exit_ticks"].split()) == len(stage["bore_exit"].split())
            assert bool(g["cobblestone"]) == (int(stage["peak_cobblestone"]) > 0)
            assert float(stage["min_life"]) <= float(g["life"])
            assert stage["cleanup_warning"] in {"0", "1"}

    for expected in totals:
        arm = expected["arm"]
        group = [g for g in games if g["arm"] == arm]
        seeds = [int(g["seed"]) for g in group]
        assert seeds == [s for s in SEEDS if s in seeds]
        if complete:
            assert seeds == SEEDS, (arm, seeds)
        values = {field: sum(int(g[field]) for g in group) for field in
                  ("completed_day", "frames", "attacks", "horse_attacks", "unclear_attacks", "pending")}
        values.update(finished=len(group), median=statistics.median(int(g["survival_steps"]) for g in group),
                      meat=sum(bool(g["first_meat"]) for g in group),
                      hunt=sum(g["meat_method"] == "hunt" for g in group),
                      pickup=sum(g["meat_method"] == "pickup" for g in group),
                      horse_episodes=sum(int(g["horse_attacks"]) > 0 for g in group))
        for field, value in values.items():
            assert float(expected[field]) == value, (arm, field, value, expected[field])
        print(arm, values)


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
