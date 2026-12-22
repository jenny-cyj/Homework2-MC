import unittest
from unittest.mock import Mock

import numpy as np

from mc_rl.woodland_v6 import WoodlandV6, estimate_column


class CloseAimTests(unittest.TestCase):
    def test_corner_separates_adjacent_faces(self):
        s = dict(x=.3, z=.7, yaw=45.)
        self.assertEqual(estimate_column(s, (.29,.5,.58,1.)), (.5,1.5))
        self.assertEqual(estimate_column(s, (.71,.5,.58,1.)), (-.5,.5))
        self.assertEqual(estimate_column(dict(x=-.1,z=.7,yaw=30.), (.17,.5,.33,1.)), (.5,1.5))

    def test_miss_does_not_dig_at_ground(self):
        vision = Mock()
        vision.candidates.return_value = [(.5, .5, .8, .9, .92)]
        agent = WoodlandV6(vision, 'wood')
        obs = dict(pov=np.full((512,512,3), [35,70,25], dtype=np.uint8))
        state = dict(x=.5, z=.7, y=64, yaw=0, pitch=0, log=0, dist=0, ticks=0,
                     home_rel=0, air=300, life=20, stuck=0, dirt=0)
        self.assertEqual(agent.choose(obs,state), 'look_down')
        state['pitch'] = 15
        self.assertIn(agent.choose(obs,state), ('turn_left_big', 'turn_right_big'))
        self.assertIsNone(agent.column)
        self.assertEqual(agent.phase, 'recover')
