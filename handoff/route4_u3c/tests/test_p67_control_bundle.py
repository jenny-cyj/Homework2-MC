"""Exercise the installer without a real delivery, Torch, Java or a game."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import p67_control_bundle as bundle


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ControlBundle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "base"
        self.vision = self.root / "inbox"
        self.patch = self.root / "patch"
        self.out = self.root / "new"
        for folder in (
            self.base,
            self.vision,
            self.patch / "scripts",
            self.patch / "mc_rl",
        ):
            folder.mkdir(parents=True)

        base = {
            "BUILD.json": json.dumps(
                {
                    "group": "coalLongB",
                    "source": bundle.PARENT + "123",
                    "course": "v1.2.0",
                    "sam2": "fixture",
                }
            ).encode(),
            "README.md": b"archived",
            "overlay.json": b"{}",
            "run10.py": b"# run",
            "record10.py": b"# old",
            "submission.py": b"# old",
            "replay.html": b"replay",
            "weights/p7.pt": b"untouched",
            "survive_day/eval.py": b"# course",
            "mc_rl/p67_hunt.py": b"# archived version",
        }
        for name, data in base.items():
            file = self.base / name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(data)
        self.manifest = self.base / "SHA256SUMS"
        self.manifest.write_bytes(bundle.manifest({k: sha(v) for k, v in base.items()}))
        (self.base / ".evaluation.lock").touch()
        (self.base / "parallel10.py").write_text(
            "raise RuntimeError('unexpected import')"
        )
        (self.base / "extra.py").write_text("raise RuntimeError('unexpected import')")

        for module in bundle.MODULES + bundle.U4_MODULES:
            (self.patch / "mc_rl" / (module + ".py")).write_text("# patched")
        for file in bundle.RUNNERS.values():
            (self.patch / file).write_text("# new runner")
        self.files = {}
        hashes = {}
        for i, name in enumerate(
            (
                "herd.npz",
                "prey_tilt.npz",
                "unified_prey.npz",
                "prey_review.py",
                "unified_net.py",
                "unified_review.py",
            )
        ):
            file = self.vision / (Path(name).stem + f"({i + 1})" + Path(name).suffix)
            # All fixtures are the same size. Content determines the mapping.
            data = f"raise RuntimeError({i})".encode()
            file.write_bytes(data)
            self.files[name] = file
            hashes[name] = sha(data)
        (self.vision / "herd.npz").write_bytes(b"wrong file")
        (self.patch / "mc_rl/p67_bvision.py").write_text(f"HASHES = {hashes!r}\n")
        replace = patch.multiple(
            bundle,
            ROOT=self.patch,
            VISION_SIZES={len(data)},
            BASE_MANIFEST=bundle.digest(self.manifest),
        )
        replace.start()
        self.addCleanup(replace.stop)

    def install(self, out=None, **kw):
        return bundle.install(self.base, self.vision, out or self.out, **kw)

    def test_u3c_build_is_portable_and_reproducible(self):
        info = self.install()
        self.assertEqual(info, json.loads((self.out / "BUILD.json").read_text()))
        self.assertEqual(info["parent"], bundle.PARENT)
        self.assertEqual(info["group"], "u3c")
        self.assertEqual(info["review"], "V5.1")
        self.assertEqual(info["graph"], "off")
        self.assertNotIn(str(self.root), json.dumps(info))
        script = (self.out / "submission.py").read_text()
        compile(script, "submission.py", "exec")
        self.assertIn("variant='u3c'", script)
        self.assertIn("enable(agent, 'V5.1')", script)
        self.assertNotIn("graph=", script)
        self.assertFalse((self.out / "mc_rl/p67_graph.py").exists())
        self.assertFalse((self.out / ".evaluation.lock").exists())
        self.assertFalse((self.out / "extra.py").exists())
        self.assertEqual((self.out / "replay.html").read_bytes(), b"replay")
        self.assertEqual((self.out / "weights/p7.pt").read_bytes(), b"untouched")
        self.assertEqual(
            (self.base / "mc_rl/p67_hunt.py").read_text(), "# archived version"
        )
        self.assertEqual((self.out / "mc_rl/p67_hunt.py").read_text(), "# patched")
        for file in ("parallel10.py", "record10.py"):
            self.assertEqual((self.out / file).read_text(), "# new runner")
        for name, file in self.files.items():
            self.assertEqual(
                (self.out / "vision_b" / name).read_bytes(), file.read_bytes()
            )
        entries = {
            p.relative_to(self.out).as_posix(): bundle.digest(p)
            for p in self.out.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS"
        }
        self.assertEqual(
            (self.out / "SHA256SUMS").read_bytes(), bundle.manifest(entries)
        )
        del entries["BUILD.json"]
        self.assertEqual(info["source"], sha(bundle.manifest(entries))[:12])
        self.assertEqual(self.install(self.root / "second"), info)
        (self.patch / "mc_rl/p67_control.py").write_text("# second implementation")
        self.assertNotEqual(self.install(self.root / "third")["source"], info["source"])

    def test_u4r_modes_and_v4(self):
        info = self.install(variant="u4r", review="V4")
        self.assertEqual((info["graph"], info["exploration"]), ("active", "active"))
        self.assertTrue((self.out / "mc_rl/p67_u4.py").is_file())
        other = self.root / "shadow"
        changed = self.install(
            other, variant="u4r", review="V4", graph="shadow", exploration="off"
        )
        self.assertNotEqual(info["source"], changed["source"])
        code = (other / "submission.py").read_text()
        compile(code, "submission.py", "exec")
        self.assertIn("enable(agent, 'V4')", code)
        self.assertIn("graph='shadow'", code)
        self.assertIn("exploration='off'", code)

    def test_refuse_unknown_or_misleading_flags(self):
        for options in (
            {"variant": "u3"},
            {"review": "V5"},
            {"graph": "active"},
            {"variant": "u4r", "exploration": "enabled"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.install(**options)
        self.assertFalse(self.out.exists())

    def test_refuse_existing_and_nested_destinations(self):
        self.out.mkdir()
        sentinel = self.out / "keep"
        sentinel.touch()
        with self.assertRaises(FileExistsError):
            self.install()
        self.assertTrue(sentinel.exists())
        for path in (self.base / "new", self.vision / "new"):
            with self.assertRaises(ValueError):
                self.install(path)
            self.assertFalse(path.exists())

    def test_detect_tampered_pinned_manifest_and_contents(self):
        original = self.manifest.read_bytes()
        self.manifest.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
            self.install()
        self.manifest.write_bytes(original)
        for name in ("mc_rl/p67_hunt.py", "survive_day/eval.py"):
            file = self.base / name
            before = file.read_bytes()
            file.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, name):
                self.install()
            self.assertFalse(self.out.exists())
            file.write_bytes(before)

    def test_no_directory_traversal_or_symlinked_members(self):
        for name in ("../file", "/file", "D:/file", r"..\file", "./file", "a//file"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bundle.member(self.base, name)
        real = self.root / "weights"
        (self.base / "weights").rename(real)
        (self.base / "weights").symlink_to(real, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            self.install()
        self.assertFalse(self.out.exists())

    def test_nested_and_symlinked_review_candidates_do_not_count(self):
        src = self.files["herd.npz"]
        nested = self.vision / "nested" / src.name
        nested.parent.mkdir()
        src.rename(nested)
        src.symlink_to(nested)
        with self.assertRaisesRegex(ValueError, "herd.npz"):
            self.install()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
