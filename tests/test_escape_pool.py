"""Admission is tested without starting a game process."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import json
import time
from tempfile import TemporaryDirectory
import unittest

from scripts.escape_pool import slot_guard


class Pool(unittest.TestCase):
    def test_admission(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'admission.lock'

            def attempt(_):
                with slot_guard(path) as wait:
                    if not wait:
                        time.sleep(.03)
                        wait[str(os.getpid())]=time.monotonic()
                        return True
                    return False
            with ThreadPoolExecutor(max_workers=6) as pool:
                self.assertEqual(sum(pool.map(attempt,range(6))),1)
            path.write_text(json.dumps({str(os.getpid()):time.monotonic()-60}))
            with slot_guard(path) as wait:
                self.assertFalse(wait)
