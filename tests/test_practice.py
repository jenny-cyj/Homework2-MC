import unittest
from collections import defaultdict
from types import SimpleNamespace

import torch

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, vector_size
from mc_rl.models import ActorCritic
from mc_rl.macros import NUM_MACROS
from mc_rl.tasks import get_task


class PracticeTests(unittest.TestCase):
    def test_repeat_counters(self):
        memory = EpisodeMemory()
        start = dict(log=1, coal=0, cobblestone=0)
        for _ in range(4):
            memory.finish_macro('chop', start, start)
        self.assertEqual(memory.empty_chops, 4)
        memory.finish_macro('chop', start, dict(start, log=2))
        self.assertEqual(memory.empty_chops, 0)
        memory.finish_macro('forward', start, start)
        self.assertEqual(memory.forward_run, 1)
        memory.reset()
        self.assertEqual(memory.forward_run, 0)

    def test_craft_finish(self):
        teacher = Expert()
        teacher.reset(get_task('craft'))
        tracker = SimpleNamespace(collected={'log': 2}, events={})
        state = defaultdict(float, life=20, air=300, food=20, hand='air', ticks=1850)
        for log, planks, stick, table, label in (
                (2, 0, 0, 0, 'craft_planks'), (1, 4, 0, 0, 'craft_planks'),
                (0, 8, 0, 0, 'craft_stick'), (0, 6, 4, 0, 'craft_table'),
                (0, 2, 4, 1, 'place_table')):
            state.update(log=log, planks=planks, stick=stick, crafting_table=table)
            self.assertEqual(teacher.act(state, {}, None, tracker), label)

    def test_legacy_observations(self):
        model = ActorCritic(vector_size(), NUM_MACROS, arch='practice_cnn')
        obs = dict(vec=torch.zeros(2, 67), pov=torch.zeros(2, 64, 64, 3),
                   mask=torch.ones(2, NUM_MACROS, dtype=torch.bool))
        old = model(obs)[0]
        obs['vec'] = torch.zeros(2, vector_size())
        torch.testing.assert_close(old, model(obs)[0])

    def test_failed_placement(self):
        mem = EpisodeMemory()
        state = dict(log=0, coal=0, cobblestone=0, crafting_table=1)
        mem.finish_macro('place_table', state, state)
        mem.finish_macro('place_table', state, state)
        self.assertEqual(mem.failed_places, 2)
        mem.finish_macro('back', state, state)
        self.assertEqual(mem.failed_places, 0)
        mem.finish_macro('place_table', state, dict(state, crafting_table=0))
        self.assertEqual(mem.failed_places, 0)

    def test_escape_gradient(self):
        from mc_rl.features import core_vector_size
        from mc_rl.tasks import TASK_INDEX, TASKS
        from mc_rl.macros import MACRO_INDEX as A
        m = ActorCritic(vector_size(), NUM_MACROS, arch='practice_cnn',
                        learn_escape=True, preserve_tasks=('tools', 'explore'))
        obs = dict(vec=torch.zeros(2, vector_size()), pov=torch.zeros(2, 64, 64, 3),
                   mask=torch.ones(2, NUM_MACROS, dtype=torch.bool))
        for i, name in enumerate(('craft', 'wood')):
            obs['vec'][i, core_vector_size()-len(TASKS)+TASK_INDEX[name]] = 1.
        obs['vec'][:, 3] = 1.
        obs['vec'][0, 69] = 1.
        obs['vec'][1, 15] = 2.
        z = m(obs)[0].log_softmax(-1)
        loss = -z[0, A['back']] - z[1, A['forward_jump']]
        loss.backward()
        for layer in (m.pi.escape, m.pi.placement):
            self.assertGreater(layer.bias.grad.abs().sum().item(), 0.)
        self.assertEqual(ActorCritic(**m.config()).config(), m.config())
