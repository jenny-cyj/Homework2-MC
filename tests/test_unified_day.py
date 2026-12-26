import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mc_rl.mock_env import MockSurviveEnv
from mc_rl.unified import UnifiedDay
from scripts import unified_batch, unified_day, report_unified_day, unified_replay
from survive_day.constants import EVAL_SEEDS


class Empty:
    def candidates(self,*args):
        return []


class DayTests(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(len(set(unified_batch.SEEDS)),5)
        self.assertFalse(set(EVAL_SEEDS).intersection(unified_batch.SEEDS))
        with self.assertRaises(ValueError):
            unified_day.run('guard',EVAL_SEEDS[0],None,'cpu')

    def test_dynamic_comparison_and_replay(self):
        seeds = set(unified_batch.DYNAMIC_SEEDS)
        self.assertEqual(len(seeds),5)
        self.assertFalse(seeds.intersection(EVAL_SEEDS))
        self.assertFalse(seeds.intersection(unified_batch.SEEDS))
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            plan = dict(arms=unified_batch.DYNAMIC_ARMS,seeds=[123],device='cpu',files={})
            unified_day.write(dest/'plan.json',plan)
            unified_day.write(dest/'running.json',dict(jobs=[]))
            with self.assertRaisesRegex(ValueError,'Plan changed'):
                unified_batch.prepare(dest,'cpu')
            self.assertFalse(report_unified_day.report(dest))
            self.assertIn('U2 动态调度',(dest/'STATUS.md').read_text())
            folder = dest/'U_123'/'try1'
            folder.mkdir(parents=True)
            row = dict(t=8500,stage='shelter',phase='site',macro='look_down',life=20,food=20,
                       log=1,meat=0,frame=True,nav=dict(schedule='deadline',return_at=8500))
            (folder/'decisions.jsonl').write_text(json.dumps(row)+'\n')
            unified_replay.generate(dest,{})
            self.assertIn('到达撤退时间 · 当前撤退线 8500 刻',(folder/'replay.html').read_text())

    def test_short_local_episode_and_report(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            folder = dest/'B_123'
            folder.mkdir()
            env = MockSurviveEnv(action_repeat=1,privileged=False,max_episode_steps=17)
            env._pov = lambda: np.full((512,512,3),(55,125,56),np.uint8)
            policy = UnifiedDay(Empty(),Empty(),mining=False)
            with patch.object(unified_day,'make_env',return_value=env), \
                    patch.object(unified_day,'build',return_value=policy), \
                    patch.object(unified_day,'ensure_display'):
                unified_day.run('U1-no-mine',123,folder,'cpu')
            data = json.loads((folder/'result.json').read_text())
            self.assertEqual(data['ticks'],17)
            self.assertEqual(sum(data['stage_ticks'].values()),17)
            self.assertFalse(data['completed'])
            self.assertIsNone(data['death_estimate'])
            self.assertNotIn('mine',data['stage_ticks'])
            unified_day.write(dest/'plan.json',dict(arms={'B':'U1-no-mine'},seeds=[123]))
            unified_day.write(dest/'running.json',dict(jobs=[]))
            self.assertTrue(report_unified_day.report(dest))
            with (dest/'results.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['ticks'],'17')
