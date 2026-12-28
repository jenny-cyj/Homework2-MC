"""Rebuild the three-arm comparison from the published episode tables (standard library)."""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ARMS = ("V4", "V51", "U3C")
SEEDS = [11, 23, 47, 83, 149, 211, 307, 401, 503, 607]


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(old, new, complete=True):
    by_arm = {a: {} for a in ARMS}
    for games, permitted in ((old, ARMS[:2]), (new, ARMS[2:])):
        for row in games:
            a, seed = row["arm"], int(row["seed"])
            assert a in permitted and seed in SEEDS and seed not in by_arm[a], (a, seed)
            assert row["pending"] == "0" and row["meat_method"] in ("hunt", "pickup", "none", "unclear")
            by_arm[a][seed] = row
    if complete:
        assert all(sorted(by_arm[a]) == SEEDS for a in ARMS)
    shared = [s for s in SEEDS if all(s in by_arm[a] for a in ARMS)]
    assert shared
    pairs = []
    for seed in shared:
        pair = {"seed": str(seed)}
        for key in ("survival_steps", "completed_day", "meat_method", "first_meat",
                    "attacks", "horse_attacks", "coal", "cooked", "death_cause"):
            for a in ARMS:
                pair[a + "_" + key] = by_arm[a][seed][key]
        pairs.append(pair)
    for left, right in zip(ARMS, ARMS[1:]):
        print(left, "->", right, "paired seeds:", len(shared))
        checks = {
            "meat": lambda r: bool(r["first_meat"]),
            "hunt": lambda r: r["meat_method"] == "hunt",
            "any_horse_attacks": lambda r: int(r["horse_attacks"]) > 0,
            "cooked": lambda r: bool(r["cooked"]),
            "coal": lambda r: bool(r["coal"]),
            "completed_day": lambda r: r["completed_day"] == "1",
        }
        for name, check in checks.items():
            x = {s for s in shared if check(by_arm[left][s])}
            y = {s for s in shared if check(by_arm[right][s])}
            print(name, len(x), "->", len(y), "new", sorted(y - x), "lost", sorted(x - y))
    return pairs


def check_times(old, times):
    def key(r):
        return (r["arm"], int(r["seed"]))

    by_key = {key(r): r for r in times}
    assert len(old) == len(by_key) == len(times)
    for g in old:
        r = by_key[key(g)]
        durations = [int(r[k + "_ticks"]) for k in ("hunt", "search_coal", "bore", "water", "cook")]
        assert min(durations) >= 0 and sum(durations) <= int(g["observations"])
        assert 0 <= int(r["relock_ticks"]) <= durations[0]
        assert bool(g["cobblestone"]) == (int(r["peak_cobblestone"]) > 0)
        assert float(r["min_life"]) <= float(g["life"])
        assert {r["cleanup_warning"], r["shutdown_timeout"]} <= {"0", "1"}
        assert r["boxes_reviewed"] == g["boxes_reviewed"]
        if g["arm"] == "V4":
            assert not any((r["cnn_calls"], r["boxes_reviewed"], r["boxes_kept"], g["horse_veto"]))
        else:
            assert int(r["cnn_calls"]) >= 0
            assert 0 <= int(r["boxes_kept"]) <= int(r["boxes_reviewed"]) - int(g["horse_veto"])


def recount(events):
    from collections import Counter
    for arm in ARMS:
        for action in ("lock", "attack_start"):
            group = [e for e in events if e["arm"] == arm and e[action] == "1"]
            print(arm, action, len(group), dict(Counter(e["target"] for e in group)))
            if arm == "V4":
                continue
            # A retained proposal's highest class is not a veto or a ground truth label.
            print("  scenery by highest class", dict(Counter(
                e["top"] or "unmatched" for e in group if e["target"] == "scenery")))
            print("  highest class horse by reviewed target", dict(Counter(
                e["target"] for e in group if e["top"] == "horse")))


def check_503(events, examples):
    from collections import Counter
    locked = {e["t"]: e for e in events if e["arm"] == "V51" and e["seed"] == "503" and e["lock"] == "1"}
    assert set(locked) == {r["t"] for r in examples} and len(locked) == len(examples)
    for r in examples:
        assert (r["arm"], r["seed"]) == ("V51", "503")
        e = locked[r["t"]]
        assert e["target"] == "scenery" and e["exact_frame"] == "1"
        assert r["observed_object"] in ("birch", "crafting_table", "oak_stump", "sun")
        assert all(0 <= int(r[k]) < 512 for k in ("x_center", "y_center"))
        assert all(0 < int(r[k]) <= 512 for k in ("width", "height"))
        if r["observed_object"] in ("crafting_table", "oak_stump"):
            assert 0 <= float(r["shift_min"]) <= float(r["jpeg_table_score"]) <= float(r["shift_max"]) <= 1
            assert int(r["shift_trials"]) == 9 and 0 <= int(r["shift_vetoes"]) <= 9
        else:
            assert all(not r[k] for k in ("shift_min", "shift_max", "jpeg_table_score", "shift_vetoes", "shift_trials"))
    print("503 observed objects", dict(Counter(r["observed_object"] for r in examples)))
    print("503 birch by top class", dict(Counter(locked[r["t"]]["top"] for r in examples if r["observed_object"] == "birch")))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Create pairs.csv in the report folder.")
    args = p.parse_args()
    new = HERE.parent / "u3c_v51"
    sys.path.insert(0, str(new))
    from verify_tables import check
    check(HERE)
    check(new)
    old = load_rows(HERE / "episodes.csv")
    check_times(old, load_rows(HERE / "control_times.csv"))
    events = load_rows(HERE / "encounters.csv") + load_rows(new / "encounters.csv")
    check_503(events, load_rows(HERE / "failure_503.csv"))
    recount(events)
    pairs = compare(old, load_rows(new / "episodes.csv"))
    out = HERE / "pairs.csv"
    if args.write:
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    assert pairs == load_rows(out), "Inconsistent pairs.csv"
    print("Checked all 30 episodes.")


if __name__ == "__main__":
    main()
