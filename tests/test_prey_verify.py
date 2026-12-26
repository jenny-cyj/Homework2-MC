import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.prey_verify import VerifiedPrey
from mc_rl.prey_guard import GuardedPrey


class VerifyTests(unittest.TestCase):
    def test_threshold_and_wolf(self):
        guard = VerifiedPrey.__new__(VerifiedPrey)
        model = Mock()
        GuardedPrey.__init__(guard,model)
        guard.cutoff = .35
        guard.score = Mock(return_value=.2)
        box = [.5,.5,.2,.2,.8]
        model.candidates.return_value = [box]
        rgb = np.zeros((512,512,3),np.uint8)
        self.assertEqual(guard.candidates(rgb,.17),[box])
        guard.score.assert_not_called()
        self.assertEqual(guard.candidates(rgb,.30),[])
        guard.score.return_value = .35
        self.assertEqual(guard.candidates(rgb,.30),[box])
        rgb[:] = (104,100,100)
        self.assertEqual(guard.candidates(rgb,.30),[])
        self.assertEqual(guard.rejected,2)
