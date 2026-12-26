import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.features import snapshot
from mc_rl.prey_guard import GuardedPrey
from mc_rl.prey_verify import RecallPrey
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import UnifiedDay, build_unified


class RecallTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512,512,3),(60,110,50),np.uint8)
        self.raw = Mock()
        self.box = [.50,.53,.057,.076,.159]
        self.raw.candidates.return_value = [self.box]
        self.guard = RecallPrey.__new__(RecallPrey)
        GuardedPrey.__init__(self.guard,self.raw)
        self.guard.cutoff = .35
        self.guard.score = Mock(return_value=.80)

    def test_filter_and_scores(self):
        self.assertEqual(self.guard.candidates(self.rgb,.30)[0][4],.30)
        self.assertEqual(self.guard.candidates(self.rgb,.16)[0][4],.17)
        self.assertEqual(self.box[4],.159)
        self.guard.score.return_value = .799
        self.assertFalse(self.guard.candidates(self.rgb,.30))
        self.assertFalse(self.guard.candidates(self.rgb,.16))
        self.rgb[:] = (104,100,100)
        self.guard.score.return_value = 1
        self.assertFalse(self.guard.candidates(self.rgb,.30))

    def test_duplicate_and_distinct(self):
        strong = [.50,.53,.057,.076,.75]
        other = [.70,.50,.20,.20,.60]
        self.raw.candidates.return_value = [self.box,other,strong]
        self.assertEqual(self.guard.candidates(self.rgb,.30),[strong,other])

    def test_confirmation_and_track(self):
        agent = UnifiedDay(Mock(),self.guard,Mock(return_value=[]))
        agent.sensor = Mock(return_value=Terrain())
        s = dict(snapshot({}),wooden_pickaxe=1,wooden_sword=1,hand='wooden_sword',y=64.)
        for t in (0,8,16):
            s['ticks'] = t
            agent.choose({'pov':self.rgb},s)
            if t == 0:
                self.assertEqual(agent.stage,'explore')
                self.assertIsNone(agent.target)
            else:
                self.assertEqual(agent.stage,'hunt')
                self.assertEqual(agent.target[4],.30 if t==8 else .17)

    def test_weights_required(self):
        with self.assertRaisesRegex(ValueError,'prey_verifier'):
            build_unified(prey_recall=True)
