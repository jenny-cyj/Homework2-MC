"""Create the local comparison dashboard and independently check paired traces."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.search_trial import score

PHASES = (
    "scan",
    "survey",
    "change_side",
    "check_crown",
    "local_check",
    "local_aim",
    "recheck_tree",
)


def summarize(path):
    d = json.loads((path / "trace.json").read_text())
    r = d["rows"]
    s = d["summary"]
    assert s == json.loads((path / "result.json").read_text())
    assert s["ticks"] == len(r) and r[0]["t"] == 0
    assert all(row["t"] == t for t, row in enumerate(r))
    assert all(
        (path / f"{t}.jpg").exists() for t in list(range(0, len(r), 2)) + [len(r)]
    )
    assert all(s[k] == v for k, v in score(r).items())
    if s["item"]:
        assert (d["end"][s["item"]] > s["start"][s["item"]]) == (s["outcome"] == "got")
    for row in r:
        if row["phase"] == "local_check":
            assert not set(row["keys"]).intersection(
                ["attack", "forward", "jump", "use"]
            )
    turns = sum(abs(x["camera"][1]) for x in r if x["phase"] in PHASES)
    return d["spec"], dict(
        s,
        search_turn=round(turns, 1),
        first_candidate=next(
            (
                row["t"]
                for row in r
                if row["phase"] == "confirm" or row["target"] is not None
            ),
            None,
        ),
        first_attack=next((row["t"] for row in r if "attack" in row["keys"]), None),
        checks=sum(x["decision"] and x["phase"] == "local_check" for x in r),
    )


def compare(root):
    groups = defaultdict(dict)
    for f in sorted((root / "episodes").glob("*/*/result.json")):
        spec, s = summarize(f.parent)
        key = (s["group"], s["lane"], s["variant"])
        s["folder"] = str(f.parent.relative_to(root))
        groups[key][s["arm"]] = spec, s
    pairs = []
    for (group, lane, v), arms in groups.items():
        # Only reuse a recorded baseline for an explicitly labelled rerun.
        ref = None
        if group == "guard":
            ref = {1: "tune", 2: "hold", 5: "crop"}.get(v)
        elif group == "crop" and v == 4:
            ref = "steady"
        elif group == "steady":
            ref = {0: "dev", 1: "tune", 2: "hold", 3: "grove", 5: "crop"}.get(v)
        elif group == "grove" and v == 2:
            ref = "hold"
        elif group in ("fix", "audit"):
            ref = "natural" if lane == "hill" else "dev"
        if ref and "u2" not in arms:
            baseline = groups.get((ref, lane, v), {}).get("u2")
            if baseline:
                arms["u2"] = baseline
        if len(arms) != 2:
            continue
        (a, u), (b, m) = arms["u2"], arms["memory"]
        assert a == b and u["limit"] == m["limit"] and u["start"] == m["start"], (u, m)
        pairs.append(
            {
                "key": f"{group}/{lane}_{v}",
                "group": group,
                "lane": lane,
                "v": v,
                "arms": [u, m],
            }
        )
    return pairs


def report(root):
    pairs = compare(root)
    page = Path(__file__).with_name("search_view.html").read_text()
    if not (root / "search.zip").exists():
        page = page.replace('<a href="search.zip">下载代码和说明 ↓</a>', "")
    if (root / "evidence.zip").exists():
        page = page.replace(
            '<a href="search.zip">',
            '<a href="evidence.zip">下载完整回放 ↓</a><a href="search.zip">',
        )
    (root / "index.html").write_text(page)
    tmp = root / "pairs.tmp"
    tmp.write_text(json.dumps(pairs, indent=2))
    tmp.replace(root / "pairs.json")
    for group in sorted({p["group"] for p in pairs}):
        for i in range(2):
            rows = [
                p["arms"][i]
                for p in pairs
                if p["group"] == group and p["arms"][i]["item"]
            ]
            if not rows:
                continue
            print(
                group,
                rows[0]["arm"],
                sum(s["outcome"] == "got" for s in rows),
                "/",
                len(rows),
                {
                    k: round(sum(s[k] for s in rows) / len(rows), 1)
                    for k in [
                        "ticks",
                        "turn",
                        "search_turn",
                        "repeats",
                        "stuck",
                        "checks",
                    ]
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
