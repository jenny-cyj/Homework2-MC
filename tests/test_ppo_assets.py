from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.ppo_assets import install


class AssetsTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "manifest"
        self.manifest.write_text(
            "".join(
                sha256(b"data").hexdigest() + "  " + name + "\n"
                for name in ["weights/a", "checkpoints/b"]
            )
        )

    def load(self, source=None):
        install(source, root=self.root, manifest=self.manifest)

    def test_allowlisted_files_only(self):
        z = self.root / "handoff.zip"
        with ZipFile(z, "w") as f:
            for path in ["weights/a", "checkpoints/b", "scripts/x.py"]:
                f.writestr("route4_terrain/" + path, b"data")
        self.load(z)
        self.load()
        self.assertFalse((self.root / "scripts").exists())

    def test_verify_before_copy(self):
        src = self.root / "input"
        for path in ("weights/a", "checkpoints/b"):
            (src / path).parent.mkdir(parents=True)
            (src / path).write_bytes(b"data")
        (src / "checkpoints/b").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.load(src)
        self.assertFalse((self.root / "weights/a").exists())
        (src / "checkpoints/b").write_bytes(b"data")
        self.load(src)
        (self.root / "weights/a").write_bytes(b"other")
        with self.assertRaises(ValueError):
            self.load(src)
        self.assertEqual((self.root / "weights/a").read_bytes(), b"other")
