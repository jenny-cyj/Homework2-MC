import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.vision_review import key, read, rules, score


class VisionReviewTest(unittest.TestCase):
    def test_denominators(self):
        result = score([('0',1),('1',0),('1',1),('0',0),('0',0),('?',1)])
        self.assertEqual(result['unknown'], 1)
        self.assertEqual(result['accuracy'], .6)
        self.assertEqual(result['fnr'], .5)
        self.assertEqual(result['fpr'], .3333)
        self.assertEqual(score([('?',0)])['accuracy'], 'NA')
        self.assertEqual(score([('0',0)])['recall'], 'NA')

    def test_guard_height_and_priority(self):
        img = np.zeros((512,512,3), dtype=np.uint8)
        with patch('mc_rl.woodland_v2.exposed_drop',return_value=True):
            self.assertFalse(rules(img,75.99,0,'move')['guard'][2])
            self.assertTrue(rules(img,76,0,'move')['guard'][2])
            img[:,:,2] = 255
            self.assertEqual(rules(img,76,0,'move')['guard'], (True,False,False,False))
            self.assertTrue(rules(img,63,60,'dig')['guard'][0])
        with self.assertRaises(ValueError):
            rules(img,63,60,'move')

    def test_labels_and_timing(self):
        labels = read(Path('annotations/route4_terrain.csv'))
        self.assertEqual(len(set(map(key,labels))),len(labels))
        self.assertEqual(len({r['seed'] for r in labels if r['sample']=='first'}),12)
        positives = set()
        for row in labels:
            for field in ('visible_water_lava_drop_cave','risk_water_lava_drop_cave'):
                self.assertRegex(row[field],r'^[01?]{4}$')
            if row['sample']=='probe':
                continue
            for hazard,flag in zip(('water','lava','drop','cave'),row['risk_water_lava_drop_cave']):
                if flag=='1':
                    positives.add((*key(row),hazard))
        timing = read(Path('annotations/route4_timing.csv'))
        self.assertEqual(positives,{(*key(r),r['hazard']) for r in timing})

    def test_replay_tables_if_available(self):
        from scripts.vision_review import OUT
        if not (OUT/'banks.csv').exists():
            self.skipTest('Offline replay output not installed')
        banks = read(OUT/'banks.csv')
        self.assertEqual(len(banks),61)
        self.assertTrue(all(float(r['y']) < 76 for r in banks))
        self.assertEqual(sum(r['water_recomputed']=='1' for r in banks),9)
        for r in read(OUT/'cases.csv'):
            self.assertTrue((OUT/'boxes'/r['file']).is_file())
            self.assertLessEqual(int(r['kept']),int(r['raw']))
            if r['kind']=='miss':
                self.assertEqual(int(r['raw']),0)
