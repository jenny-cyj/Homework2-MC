import unittest
from unittest.mock import patch
import numpy as np
from mc_rl.coal_scan import observe
from mc_rl.coal_vision import _candidate

class CoalScanTest(unittest.TestCase):
    def setUp(self):
        self.im=np.full((512,512,3),100,np.uint8)

    def test_contract(self):
        with self.assertRaises(ValueError):observe(self.im[:256])
        with self.assertRaises(ValueError):observe(self.im.astype(float))

    def test_reuse_only_in_frame(self):
        with patch('mc_rl.coal_scan._candidate',wraps=_candidate) as finder:
            self.assertEqual(observe(self.im),('none',None))
            self.assertEqual(finder.call_count,1)
            self.im[:]=90
            self.assertEqual(observe(self.im),('none',None))
            self.assertEqual(finder.call_count,2)

    def test_raw_first(self):
        value=[('coal_ore',(20,80,50,110),.91)]
        with patch('mc_rl.coal_scan._from_candidate',return_value=value),patch('mc_rl.coal_scan._edge') as edge:
            self.assertEqual(observe(self.im),('raw',value))
            edge.assert_not_called()

    def test_point_kept_separate(self):
        result=dict(point=(10,20),support=None)
        with patch('mc_rl.coal_scan._natural',return_value=result):
            self.assertEqual(observe(self.im),('natural',result))

    def test_far_only_on_miss(self):
        from mc_rl.coal_scan import observe_with_far
        point = {'point': (17, 21), 'clusters': 5}
        with patch('mc_rl.coal_far.far_hint', return_value=point) as far:
            with patch('mc_rl.coal_scan.observe', return_value=('natural', point)):
                self.assertEqual(observe_with_far(self.im), ('natural', point))
            far.assert_not_called()
            self.assertEqual(observe_with_far(self.im), ('far', point))
            far.assert_called_once()
