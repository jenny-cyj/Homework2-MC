"""Controlled hunts use the actual detector and credit only meat in inventory."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
from PIL import Image

from scripts.navigation_course import LIMITS, PREY, platform_ready
from scripts.report_navigation import course_result


class PreyCourseTests(unittest.TestCase):
    def test_animal_limits_and_items(self):
        self.assertEqual(PREY,dict(sheep='mutton',cow='beef',chicken='chicken',pig='porkchop'))
        for name in PREY:
            self.assertEqual(LIMITS[name],400)

    def test_wait_for_grass_even_in_textured_fog(self):
        frame=np.full((512,512,3),(147,172,214),dtype=np.uint8)
        frame[330:]=(175,183,198)
        self.assertFalse(platform_ready(frame))
        frame[350:]=(86,120,33)
        self.assertTrue(platform_ready(frame))

    def test_reject_wrong_meat_even_if_count_increased(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            Image.new('RGB',(512,512),(86,120,33)).save(path/'0.png')
            record=dict(version='N1',lane='pig',elapsed=100,rows=[dict(meat=0)],
                        quantity=1,meat=1,item='chicken',passed=True)
            (path/'result.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                course_result(path,'N1','pig',400,[],False)
