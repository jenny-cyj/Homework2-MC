"""Freeze the scene list, sensor and policy before launching matched arms."""

import sys
import hashlib
import json
from pathlib import Path


def submit(root, group, specs, arms, priority=2, navigation=None):
    freeze = root / "freeze" / group
    freeze.mkdir(parents=True, exist_ok=False)
    for f in [
        "scripts/p5_trial.py",
        "scripts/p5_course.py",
        "mc_rl/p5_navigation.py",
        "mc_rl/p5_policy.py",
    ]:
        if Path(f).exists():
            (freeze / Path(f).name).write_bytes(Path(f).read_bytes())
    if navigation:
        (freeze / "p5_navigation.py").write_bytes(Path(navigation).read_bytes())
    ver = (
        hashlib.sha256((freeze / "p5_navigation.py").read_bytes()).hexdigest()
        if (freeze / "p5_navigation.py").exists()
        else None
    )
    (freeze / "plan.json").write_text(
        json.dumps(dict(scenes=specs, arms=arms, version=ver), indent=2)
    )
    assets = [
        "scripts/p5_trial.py",
        "mc_rl/p5_policy.py",
        "mc_rl/coal_scan.py",
        "mc_rl/coal_vision.py",
        "mc_rl/occlusion_review.py",
        "mc_rl/terrain_observation.py",
        "weights/trunk.torchscript",
    ]
    hashes = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in assets}
    for arm in arms:
        if arm not in ("u2", "rule"):
            model = (
                Path("weights/static_approach_p3.torchscript")
                if arm == "p3"
                else root / "models" / f"{arm}.pt"
            )
            hashes[str(model)] = hashlib.sha256(model.read_bytes()).hexdigest()
    (freeze / "sha256.json").write_text(json.dumps(hashes, indent=2))
    for i, (name, spec) in enumerate(specs.items()):
        for j, arm in enumerate(arms):
            file = root / "queue" / f"{priority}_{i:03}_{j}_{group}_{name}_{arm}.json"
            cfg = dict(
                spec=spec,
                group=group,
                hashes=hashes,
                rendered=True,
                name=name,
                arm=arm,
                version=ver if arm != "u2" else None,
            )
            file.with_suffix(".tmp").write_text(json.dumps(cfg))
            file.with_suffix(".tmp").rename(file)


if __name__ == "__main__":
    root, group, scenes, arms = sys.argv[1:5]
    submit(
        Path(root),
        group,
        json.loads(Path(scenes).read_text()),
        arms.split(","),
        navigation=sys.argv[5] if len(sys.argv) > 5 else None,
    )
