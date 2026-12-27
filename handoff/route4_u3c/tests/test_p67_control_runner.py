"""Portable fixed-ten runner checks without a Minecraft runtime."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.p67_parallel10 import BASE, BASE_MANIFEST, check_build, diagnostics


class BuildChecks(unittest.TestCase):
    def setUp(self):
        self.build = dict(
            parent=BASE,
            group="u3c",
            source="a" * 12,
            payload_sha256="a" * 64,
            base_manifest=BASE_MANIFEST,
            graph="off",
            exploration="off",
            review="V5.1",
        )

    def test_accepts_baseline_and_declared_variants(self):
        check_build(dict(group="coalLongB", source=BASE + "123"))
        check_build(self.build)
        check_build(dict(self.build, review="V4"))
        check_build(dict(self.build, group="u4r", graph="active", exploration="shadow"))

    def test_reject_cross_version_run(self):
        for change in (
            dict(parent="incorrect"),
            dict(base_manifest="short"),
            dict(graph="active"),
            dict(exploration="shadow"),
            dict(group="u5"),
            dict(review="latest"),
            dict(source="b" * 12),
            dict(payload_sha256="wrong"),
        ):
            with self.assertRaises(ValueError):
                check_build(dict(self.build, **change))

    def test_records_between_decision_interrupts_and_deduplicates_states(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "control_trace.jsonl"
            with log.open("w", encoding="utf8") as f:
                for i, nav in enumerate(
                    [
                        dict(
                            planner={"choice": "hunt"},
                            bvision={"raw": 4, "kept": 3, "calls": 1},
                        ),
                        dict(
                            decision=False,
                            jump_veto="stride",
                            bvision={"raw": 2, "kept": 0, "calls": 1},
                        ),
                        dict(retry_reason="drop", empty_coal=459, after_entry=5),
                        dict(retry_reason="drop", after_entry=25),
                        dict(retreat="damage", decision=False),
                        dict(retreat="damage", decision=True),
                    ]
                ):
                    f.write(json.dumps(dict(t=16 + i, stage="hunt", nav=nav)) + "\n")
            got = diagnostics(root)
            self.assertEqual(got["counts"]["jump_veto/stride"], 1)
            self.assertEqual(got["first"]["jump_veto/stride"], 17)
            self.assertEqual(got["counts"]["retreat/damage"], 1)
            self.assertEqual(got["counts"]["retry_reason/drop"], 1)
            self.assertEqual(got["counts"]["vision_raw"], 6)
            self.assertEqual(got["counts"]["vision_kept"], 3)
            self.assertEqual(got["peaks"], {"empty_coal": 459, "after_entry": 25})
            self.assertEqual(len(got["plans"]), 1)
