"""Load only the pinned team assets from the private handoff ZIP or its directory."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("ppo_assets.sha256")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def install(source=None, *, root=ROOT, manifest=MANIFEST):
    pending = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        if not path.is_file():
            pending[name] = expected
        elif digest(path) != expected:
            raise ValueError(
                f"Different file already present, refusing to replace {path}"
            )
    if not pending:
        return
    if source is None:
        raise FileNotFoundError(
            f"Missing {next(iter(pending))}. Run bash run_b.sh setup ZIP"
        )
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        if source.is_dir():
            folder = (
                source / "route4_terrain"
                if (source / "route4_terrain").is_dir()
                else source
            )

            def read(name):
                return (folder / name).open("rb")
        else:
            archive = stack.enter_context(ZipFile(source))

            def read(name):
                return archive.open("route4_terrain/" + name)

        for name, expected in pending.items():
            dest = tmp / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with read(name) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if digest(dest) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
        for name in pending:
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (tmp / name).open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    install(parser.parse_args().source)
    print("Team weights and training checkpoints verified.")
