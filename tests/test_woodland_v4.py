import unittest
from unittest.mock import Mock
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from mc_rl.trunk import trunk_net
from mc_rl.woodland_v4 import WoodlandV4, contact_column
from mc_rl.macros import expand


class ColumnTests(unittest.TestCase):
    def setUp(self):
        self.vision = Mock()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.pt'
            torch.save(trunk_net().state_dict(), path)
            self.agent = WoodlandV4(path, 'wood', self.vision)
        self.state = dict(x=.5, z=.7, y=64, yaw=0, pitch=0, log=0, dist=0, ticks=0,
                          home_rel=0, air=300, life=20, stuck=0)
        self.obs = {'pov': np.zeros((512, 512, 3), np.uint8)}

    def step(self, *boxes, **changes):
        self.vision.candidates.return_value = boxes
        self.state.update(changes)
        action = self.agent.choose(self.obs, self.state)
        for move in expand(action, self.state, 8):
            dp, dy = move.get('camera', (0, 0))
            self.state['pitch'] += dp * 8
            self.state['yaw'] += dy * 8
            self.state['ticks'] += 8
        return action

    def test_contact_at_negative_coordinates_and_behind_player(self):
        pose = dict(x=-2.30001, z=-.5)
        self.assertEqual(contact_column(pose, 270), (-1.5, -.5))
        self.assertIsNone(contact_column(pose, 90))
        self.assertIsNone(contact_column(dict(x=.5, z=.5), 0))

    def test_only_confirmed_near_target_starts_contact(self):
        box = (.5, .5, .5, .9, .18)
        self.assertNotEqual(self.step(box), 'chop')
        self.assertIsNone(self.agent.column)
        self.assertEqual(self.step((*box[:4], .81)), 'look_down')
        self.assertEqual(self.step(), 'chop')
        self.assertEqual(self.agent.column, (.5, 1.5))

    def test_missing_frame_does_not_undo_turn(self):
        self.assertEqual(self.step((.16, .5, .09, .28, .31), z=.5), 'turn_left')
        self.assertEqual(self.step(), 'turn_left')
        self.assertEqual(self.step(), 'forward')
        self.assertEqual(self.step(z=-.5), 'forward')

    def test_cut_through_gaps_then_collect(self):
        commands = [self.step((.5, .5, .55, .95, .85))]
        while commands[-1] != 'forward' and len(commands) < 50:
            commands.append(self.step(log=commands.count('chop')//2))
        self.assertEqual(commands.count('chop'), 12)
        self.assertEqual(commands[-1], 'forward')
        self.assertEqual(self.vision.candidates.call_count, 1)
        self.assertIsNone(self.agent.column)
        self.assertIn((.5, 1.5), self.agent.finished)
        self.agent.reset()
        self.assertFalse(self.agent.finished)

    def test_failed_probe_ends_and_swimming_interrupts(self):
        self.assertEqual(self.step((.5, .5, .45, .89, .82)), 'look_down')
        self.assertEqual(self.step(), 'chop')
        commands = [self.step() for _ in range(8)]
        self.assertIn('forward', commands)
        self.assertIsNone(self.agent.column)
        self.agent.reset()
        self.step((.5, .5, .45, .89, .82), pitch=0)
        self.assertEqual(self.step(air=280), 'forward_jump')
        self.assertEqual(self.agent.phase, 'swim')

    def test_exit_to_crafting_at_three(self):
        self.agent.task = 'craft'
        self.assertEqual(self.step((.5, .5, .51, .84, .8), log=2), 'look_down')
        self.assertEqual(self.step(), 'chop')
        self.assertEqual(self.step(log=3), 'craft_planks')
