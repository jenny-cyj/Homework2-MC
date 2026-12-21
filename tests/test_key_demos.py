"""Focused collection must record real effects and retain task/seed identity."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import collect_key_demos as collector
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.macros import MACROS
from mc_rl.tasks import get_task
from scripts.prepare_key_demos import select_samples


class KeyDemoTest(unittest.TestCase):
    def test_resolution_reaches_both_environment_and_recording(self):
        args = SimpleNamespace(env='minerl', pov_size=512)
        with patch.object(collector, 'ENV', None), patch.object(collector, 'ARGS', None), \
                patch.object(collector, 'make_base_factory') as factory:
            collector.init_worker(args)
            self.assertEqual(factory.call_args.kwargs['resolution'], (512, 512))
            self.assertEqual(collector.ENV.pov_size, 512)

    def test_torch_collection_stops_after_verified_craft_and_placement(self):
        env = SimpleNamespace(state={'alive':1}, task=SimpleNamespace(name='torch'),
                              tracker=SimpleNamespace(done={'pickaxe':100,'coal':200,'torch':208,'light':224}))
        self.assertTrue(collector.goal_reached(env, 1))
        del env.tracker.done['light']
        self.assertFalse(collector.goal_reached(env, 1))

    def test_failed_episode_without_confirmed_effect_is_not_training_data(self):
        data = {'labels': np.full(30, MACROS.index('forward')),
                'effects': np.zeros(30, dtype=bool), 'vec': np.zeros((30,67))}
        data['vec'][:,3] = 1
        keep, recoveries = select_samples(data, {'goal_met':False})
        self.assertFalse(keep.any())
        self.assertEqual(recoveries, [])

    def test_failed_episode_retains_only_context_of_confirmed_craft(self):
        data = {'labels': np.full(40, MACROS.index('forward')),
                'effects': np.zeros(40, dtype=bool), 'vec': np.zeros((40,67))}
        data['vec'][:,3] = 1
        data['vec'][:,0] = 1
        data['labels'][20] = MACROS.index('craft_table')
        data['effects'][20] = True
        keep, _ = select_samples(data, {'goal_met':False})
        self.assertTrue(keep[20])
        self.assertFalse(keep[0])
        self.assertFalse(keep[-1])
        self.assertLessEqual(int(keep.sum()), 17)

    def test_failed_shelter_digging_is_not_treated_as_safe_shelter(self):
        data = {'labels':np.full(10,MACROS.index('dig_down')),
                'effects':np.ones(10,dtype=bool),'vec':np.zeros((10,67))}
        data['vec'][:,0] = 1
        data['vec'][:,3] = 1
        keep,_=select_samples(data,{'goal_met':False,'life':0})
        self.assertFalse(keep.any())

    def test_exercise_uses_unsticking_when_forward_jump_cannot_move(self):
        expert = Expert()
        env = TaskEnv(make_base_factory('mock'), expert=expert)
        try:
            env.reset('eat', 1547)
            env.state.update(stuck=8, air=300, dy=0)
            with patch.object(expert, '_go', return_value='turn_right_big') as move:
                self.assertEqual(expert.sprint_jump(env.state, {}), 'turn_right_big')
                move.assert_called_once()
        finally:
            env.close()

    def test_job_ids_are_unique(self):
        jobs = collector.default_jobs()
        self.assertEqual([j[0] for j in jobs], list(range(len(jobs))))

    def test_completed_shelter_has_short_tail_and_real_sealing_effect(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('episodes', 'progress'):
                (Path(folder) / name).mkdir()
            args = SimpleNamespace(env='mock', run=folder, max_steps=650, meals=1, horizon=1200)
            collector.init_worker(args)
            try:
                row = collector.run_job((0, 'shelter', 1547))
                self.assertTrue(row['goal_met'])
                self.assertLess(row['samples'], 100)
                self.assertEqual(row['effective_actions']['seal_above'], 1)
                self.assertEqual(row['collection_horizon'], 1200)
                self.assertEqual(get_task('shelter').horizon, 2400)
                with np.load(Path(folder) / row['data']) as data:
                    self.assertTrue((data['groups'] == 1547).all())
                    self.assertTrue(data['mask'][np.arange(len(data['labels'])), data['labels']].all())
            finally:
                collector.ENV.close()

    def test_torch_teacher_can_aim_at_coal_below_feet(self):
        expert = Expert()
        env = TaskEnv(make_base_factory('mock'), expert=expert)
        try:
            env.reset('torch', 1547)
            env.state.update(log=0, wooden_pickaxe=1, hand='wooden_pickaxe', pitch=0, yaw=-45, stuck=0)
            env.tracker.collected['log'] = 3
            with patch.object(expert, '_blocks', return_value=[(0.5, -1.5, 0.5)]):
                self.assertEqual(expert.act(env.state, {}, env.mem, env.tracker), 'look_down')
        finally:
            env.close()
