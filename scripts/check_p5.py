"""Audit a complete frozen P5 comparison against its PNGs, weights and recorded inputs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from mc_rl.p5_policy import CAPS, MOVES
from mc_rl.static_policy import KEYS
from mc_rl.target_metrics import TargetMetrics


def read(f):
    return json.loads(f.read_text())


def verify(root, group):
    freeze = root / "freeze" / group
    plan = read(freeze / "plan.json")
    counts = {}
    maxdiff = 0.0
    cache = {}
    for path, h in read(freeze / "sha256.json").items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, path
    assert (
        hashlib.sha256((freeze / "p5_navigation.py").read_bytes()).hexdigest()
        == plan["version"]
    )
    for name, spec in plan["scenes"].items():
        starts = []
        images = []
        for arm in plan["arms"]:
            folder = root / "episodes" / group / (name + "_" + arm)
            d = read(folder / "trace.json")
            s = d["summary"]
            assert s == read(folder / "result.json")
            assert [s[k] for k in ("group", "name", "arm")] == [group, name, arm]
            assert d["spec"] == spec and s["limit"] == 240
            assert arm == "u2" or s["version"] == plan["version"]
            starts.append(s["start"])
            assert starts[-1] == starts[0], (group, name, arm, starts)
            frame = np.array(Image.open(folder / "0.png"), np.int16)
            assert frame.shape == (512, 512, 3)
            assert np.abs(np.diff(frame[290:480], axis=1)).mean() >= 0.4
            for image in images:
                maxdiff = max(maxdiff, float(np.abs(image - frame).mean()))
            images.append(frame)
            rows = d["rows"]
            assert len(rows) == s["ticks"] and 0 < len(rows) <= 240
            assert (folder / f"{len(rows)}.jpg").exists()
            assert s["outcome"] != "timeout" or len(rows) == 240
            key = "log" if s["item"] == "wood" else "coal"
            assert (d["end"][key] > 0) == (s["outcome"] == "got")
            audit = TargetMetrics()
            calls = 0
            for i, (r, q) in enumerate(zip(rows, rows[1:] + [d["end"]])):
                assert r["t"] == i and r[key] == 0
                if i % 2 == 0:
                    assert (folder / f"{i}.jpg").exists()
                n = r["nav"]
                if n.get("decision"):
                    assert (folder / f"{i}.png").exists()
                audit.step(r, q, dict.fromkeys(r["keys"], 1))
                assert audit.stalled == r["stuck"]
                if not n.get("policy"):
                    continue
                assert arm not in ("u2", "rule") and not set(r["keys"]) & {
                    "attack",
                    "use",
                }
                assert r["phase"] in ("scan", "approach", "relock")
                assert n["decision"] == (i % 4 == 0)
                if n["decision"]:
                    calls += 1
                    if arm not in cache:
                        path = (
                            Path("weights/static_approach_p3.torchscript")
                            if arm == "p3"
                            else root / "models" / f"{arm}.pt"
                        )
                        cache[arm] = torch.jit.load(
                            str(path), map_location="cpu"
                        ).eval()
                    logits, _ = cache[arm](
                        torch.tensor([n["features"]], dtype=torch.float32)
                    )
                    a = int(logits.argmax())
                    assert a == n["action"]
                    if arm == "p3":
                        keys = KEYS[a % 5].split() + (["jump"] if a >= 5 else [])
                        turn = np.clip(n["delta"] / 4, -7, 7)
                    else:
                        keys = list(MOVES[a // 3])
                        delta = n.get("delta", 95.0)
                        if delta < 0:
                            keys = [
                                dict(left="right", right="left").get(k, k) for k in keys
                            ]
                        turn = np.clip(delta, -CAPS[a % 3], CAPS[a % 3]) / 4
                assert (
                    set(r["keys"]) == set(keys) and abs(r["camera"][1] - turn) < 1e-4
                ), (folder, i)
            assert (
                calls == s["decisions"]
                and audit.summary()["stuck_events"] == s["stuck"]
            )
            counts[arm] = counts.get(arm, 0) + calls
    result = dict(
        group=group,
        paired=len(plan["scenes"]),
        max_pair_mae=maxdiff,
        verified_actions=counts,
    )
    print(json.dumps(result))
    (freeze / "verified.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        for group in sys.argv[2:]:
            verify(Path(sys.argv[1]), group)
