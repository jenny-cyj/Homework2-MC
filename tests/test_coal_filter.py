import unittest
import json
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from mc_rl.coal_vision import detect, detect_filtered, _overlay
from scripts.coal_pair import summarize


class CoalFilterTest(unittest.TestCase):
    def test_overlay_and_real_texture(self):
        a = np.full((512,512,3), 101, np.uint8)
        a[250:256,248:264] = np.arange(32,44,2,dtype=np.uint8)[:,None,None]
        self.assertTrue(_overlay(a,256,256,32))
        with patch('mc_rl.coal_vision._candidate',return_value=(1.,256,256,32)):
            self.assertTrue(detect(a))
            self.assertFalse(detect_filtered(a))
            a[250,248] = 33
            self.assertEqual(detect_filtered(a),detect(a))

    def test_plain_and_invalid(self):
        self.assertEqual(detect_filtered(np.zeros((512,512,3),np.uint8)),[])
        with self.assertRaises(ValueError):
            detect_filtered(np.zeros((64,64,3),np.uint8))

    def test_only_inventory_counts(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for arm in ('base','filtered'):
                d=root/(arm+'_999')
                d.mkdir()
                first={'coal':35} if arm=='filtered' else {}
                (d/'result.json').write_text(json.dumps(dict(version='U1',seed=999,
                    spawn=[0,64,0],first=first,completed=False)))
                (d/'decisions.jsonl').write_text(json.dumps(dict(stage='mine',macro='chop')))
            result=summarize(root,[999])
            self.assertEqual(result['base']['got'],0)
            self.assertEqual(result['filtered']['got'],1)
            self.assertEqual(result['spawn_mismatches'],[])
