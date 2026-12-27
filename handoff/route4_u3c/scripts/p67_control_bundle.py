"""Build a fresh, offline Route4 test directory from the original coalLongB zip.

Run with Python 3.8+ from any directory. The compact handoff also needs git
to apply its source diff in a disposable directory. No models are downloaded.
"""

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BASE_MANIFEST = "7bfb370ea8bdf46b6eb2b871e44f9a86bce31d0eaa5c287728a3712ca14b8b95"
PARENT = "e9d40d89b8f8"
MODES = ("off", "shadow", "active")
MODULES = (
    "p5_navigation",
    "p6_navigation",
    "p6_bore",
    "p6_memory",
    "p6_bank",
    "p67_field",
    "p67_hunt",
    "p67_day",
    "p67_agent",
    "p67_precision",
    "p67_control",
    "p67_bvision",
)
U4_MODULES = ("p67_exploration", "p67_graph", "p67_u4")
RUNNERS = {
    "record10.py": "scripts/p67_fixed_replay.py",
    "parallel10.py": "scripts/p67_parallel10.py",
}
# Avoid reading unrelated files in a shared transfer folder. A size match
# only permits hashing. Acceptance requires the full pinned SHA-256.
VISION_SIZES = {2389, 7882, 12699, 82633, 82635, 135824}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def member(root, name):
    """Only canonical, relative, regular files with no symlink components."""
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != name
        or "\\" in name
        or ":" in name
    ):
        raise ValueError(f"Invalid member {name!r}")
    file = root
    for part in path.parts:
        file = file / part
        if file.is_symlink():
            raise ValueError(f"Symlink in {name!r}")
    if not file.is_file():
        raise FileNotFoundError(name)
    return file


def original(base):
    data = member(base, "SHA256SUMS").read_bytes()
    if hashlib.sha256(data).hexdigest() != BASE_MANIFEST:
        raise ValueError("Expected the original Route4_U3_coalLongB SHA256SUMS")
    entries = {}
    for line in data.decode("utf-8").splitlines():
        value, _, name = line.partition("  ")
        if not re.fullmatch("[a-f0-9]{64}", value) or name in entries:
            raise ValueError(f"Invalid manifest line {line!r}")
        entries[name] = (member(base, name), value)
    return entries


def vision_files(vision):
    # The runtime and installer share a single allowlist. Parse it without
    # importing the package, its ML dependencies or any received Python code.
    code = member(ROOT, "mc_rl/p67_bvision.py").read_bytes()
    hashes = next(
        ast.literal_eval(node.value)
        for node in ast.parse(code).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "HASHES" for t in node.targets)
    )
    wanted = {value: name for name, value in hashes.items()}
    if len(wanted) != 6 or any(
        not re.fullmatch(r"[a-z_]+\.(npz|py)", name) for name in hashes
    ):
        raise ValueError("Invalid review file allowlist")
    found = {}
    for file in vision.iterdir():
        if (
            file.is_symlink()
            or not file.is_file()
            or file.stat().st_size not in VISION_SIZES
        ):
            continue
        value = digest(file)
        if value in wanted:
            found["vision_b/" + wanted.pop(value)] = (file, value)
            if not wanted:
                break
    if wanted:
        raise ValueError(
            "Missing verified B files: " + ", ".join(sorted(wanted.values()))
        )
    return found


def submission(variant, review, graph, exploration):
    options = ""
    if variant == "u4r":
        options = f"    graph={graph!r},\n    exploration={exploration!r},\n"
    return f'''"""Route4 offline test entry. Importing starts no game or training."""
from pathlib import Path

from mc_rl.p67_agent import build
from mc_rl.p67_bvision import enable

agent = build(
    "day",
    variant={variant!r},
    directory=Path(__file__).resolve().parent / "weights",
    device="auto",
{options})
agent = enable(agent, {review!r})
'''


def manifest(entries):
    return "".join(f"{entries[name]}  {name}\n" for name in sorted(entries)).encode(
        "utf-8"
    )


def install(
    base, vision, out, variant="u3c", review="V5.1", *, graph=None, exploration=None
):
    """Install into a new directory and return its reproducible BUILD metadata."""
    if variant not in ("u3c", "u4r") or review not in ("V4", "V5.1"):
        raise ValueError("Unsupported variant or review")
    default = "active" if variant == "u4r" else "off"
    graph = default if graph is None else graph
    exploration = default if exploration is None else exploration
    if graph not in MODES or exploration not in MODES:
        raise ValueError("Invalid exploration or graph mode")
    if variant == "u3c" and (graph != "off" or exploration != "off"):
        raise ValueError("Exploration and graph switches require u4r")
    base, vision, out = Path(base).resolve(), Path(vision).resolve(), Path(out)
    if out.is_symlink() or out.exists():
        raise FileExistsError(out)
    out = out.resolve()
    if base in out.parents or vision in out.parents:
        raise ValueError("Output must be outside the base and vision input folders")

    entries = original(base)
    if (ROOT / "control.patch").exists():
        if variant != "u3c":
            raise ValueError("This compact handoff contains U3-C only")
        # Share only changes to the original modules. Never apply a diff in
        # the source checkout or in the original evaluation directory.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            wanted = json.loads(member(ROOT, "patched.json").read_bytes())
            allowed = {f"mc_rl/{name}.py" for name in MODULES}
            if not wanted or not set(wanted) <= allowed.intersection(entries):
                raise ValueError("Unexpected patch member")
            for name in wanted:
                file, expected = entries[name]
                if digest(file) != expected:
                    raise ValueError(f"Base checksum mismatch: {name}")
                (source / name).parent.mkdir(exist_ok=True)
                shutil.copyfile(file, source / name)
            patch = member(ROOT, "control.patch").read_bytes()
            applied = subprocess.run(
                ["git", "apply", "--unidiff-zero", "--whitespace=nowarn", "-"],
                cwd=source,
                input=patch,
                capture_output=True,
                check=False,
            )
            if applied.returncode:
                raise ValueError(
                    "Could not apply U3-C patch: "
                    + applied.stderr.decode(errors="replace")
                )
            for name, checksum in wanted.items():
                if digest(member(source, name)) != checksum:
                    raise ValueError(f"Result differs from released code: {name}")
            return _assemble(
                entries,
                vision,
                out,
                variant,
                review,
                graph,
                exploration,
                source,
                wanted,
            )
    return _assemble(
        entries, vision, out, variant, review, graph, exploration, ROOT, {}
    )


def _assemble(
    entries, vision, out, variant, review, graph, exploration, source, patched
):
    updates = vision_files(vision)
    modules = MODULES + (U4_MODULES if variant == "u4r" else ())
    sources = {f"mc_rl/{name}.py": f"mc_rl/{name}.py" for name in modules}
    for name, relative in {**sources, **RUNNERS}.items():
        file = member(source if relative in patched else ROOT, relative)
        compile(file.read_bytes(), relative, "exec")
        updates[name] = (file, digest(file))

    # Verify even the entries we replace, including submission.py and BUILD.
    replaced = set(updates) | {"submission.py", "BUILD.json", "README.md"}
    for name in replaced.intersection(entries):
        file, expected = entries[name]
        if digest(file) != expected:
            raise ValueError(f"Base checksum mismatch: {name}")
    base_info = json.loads(entries["BUILD.json"][0].read_bytes())
    if base_info["group"] != "coalLongB" or base_info["source"][:12] != PARENT:
        raise ValueError("Unexpected parent build")

    out.mkdir(parents=True, exist_ok=False)
    sums = {}
    try:
        files = {k: v for k, v in entries.items() if k not in replaced}
        for name, (file, expected) in {**files, **updates}.items():
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
            sums[name] = digest(target)
            if sums[name] != expected:
                raise ValueError(f"Checksum mismatch: {name}")

        def write(name, text):
            data = text.encode("utf-8")
            (out / name).write_bytes(data)
            sums[name] = hashlib.sha256(data).hexdigest()

        write("submission.py", submission(variant, review, graph, exploration))
        write(
            "README.md",
            f"""# Route4 固定十种子 · {variant} · {review}

探索为 `{exploration}`，技能图为 `{graph}`。在 Linux 或 WSL2 课程环境中使用 Python 3.8、MineRL 0.4.4、Java 8 和 Xvfb 或可用桌面。

- `python -B -u parallel10.py --check` 离线检查入口、视觉和换局。
- `python -B -u parallel10.py --record --workers 2` 分局评测并保存回放。中断后在相同配置下加 `--resume`。
- `python -B -u run10.py` 调用一次课程完整评测。与分局诊断分开报告。

同个目录一次运行一个启动器。保留所有失败局。不要公开上传模型或私人日志。

当前构建见 BUILD.json，完整文件校验见 SHA256SUMS。overlay.json 仅记录原始 coalLongB {PARENT} 的来源。原始权重和课程代码沿用该包，猎物复核文件在 vision_b。
""",
        )
        payload = hashlib.sha256(manifest(sums)).hexdigest()
        info = {
            "group": variant,
            "source": payload[:12],
            "review": review,
            "parent": PARENT,
            "graph": graph,
            "exploration": exploration,
            "payload_sha256": payload,
            "base_manifest": BASE_MANIFEST,
            "base_build": base_info,
            "base_overlay": "overlay.json",
            "course": base_info["course"],
            "sam2": base_info["sam2"],
            "format": 2,
        }
        write("BUILD.json", json.dumps(info, indent=2, sort_keys=True) + "\n")
        (out / "SHA256SUMS").write_bytes(manifest(sums))
        return info
    except BaseException:
        shutil.rmtree(out)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--base", required=True, type=Path, help="Original Route4_U3_coalLongB"
    )
    cli.add_argument(
        "--vision", required=True, type=Path, help="Folder with B's six files"
    )
    cli.add_argument("--out", required=True, type=Path, help="New output directory")
    cli.add_argument("--variant", choices=("u3c", "u4r"), default="u3c")
    cli.add_argument("--review", choices=("V4", "V5.1"), default="V5.1")
    cli.add_argument("--exploration", choices=MODES, help="u4r only, default active")
    cli.add_argument("--graph", choices=MODES, help="u4r only, default active")
    try:
        info = install(**vars(cli.parse_args()))
    except (OSError, ValueError, SyntaxError) as exc:
        cli.error(str(exc))
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
