import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import numpy as np

from mc_rl.features import pov_array
from mc_rl.mock_env import MockSurviveEnv
from scripts.vision_ablation import ARMS, Audit, Detector, build
from survive_day.eval import AgentEnvView


class VisionAblationTests(unittest.TestCase):
    def test_switches_load_only_enabled_weights(self):
        for arm in ('B','C','D'):
            with self.subTest(arm=arm), patch('mc_rl.day_vision.DayVision') as load:
                load.return_value.candidates.return_value=[]
                actor=build(arm)
                expected=[name for name,flag in zip(('trunk','prey'),ARMS[arm]) if flag]
                self.assertEqual([call.args[0].stem for call in load.call_args_list],expected)
                pov=np.zeros((512,512,3),np.uint8)
                self.assertEqual(actor.vision.candidates(pov,.1),[])
                self.assertEqual(actor.prey.candidates(pov,.16),[])
                self.assertEqual([actor.vision.inferences,actor.prey.detector.inferences],
                                 list(map(int,ARMS[arm])))

    def test_empty_detector_still_uses_bark(self):
        actor=build('D')
        pov=np.zeros((512,512,3),np.uint8)
        pov[50:450,200:320,:]=[126,100,61]
        pov[50:450:2,200:320,:]=[100,80,49]
        self.assertIsNotNone(actor.find(pov,dict(yaw=0)))
        self.assertEqual(actor.vision.inferences,0)

    def test_passthrough(self):
        backend=Mock()
        backend.candidates.return_value=[[.5,.4,.15,.1,.7]]
        d=Detector(backend)
        self.assertIs(d.candidates(None,.16),backend.candidates.return_value)
        backend.candidates.assert_called_once_with(None,.16)
        self.assertEqual((d.requests,d.inferences),(1,1))

    def test_no_network_and_no_action_changes(self):
        env=MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(env.close)
        env.reset()
        env.inv['log']=3
        obs=env._obs()
        view=AgentEnvView(env)
        with TemporaryDirectory() as tmp:
            audit=Audit(build('D'),Path(tmp))
            audit.log=io.StringIO()
            plain=build('D')
            for i in range(310):
                obs['pov']=pov_array(obs,512)
                action=audit(obs,view)
                direct=plain(obs,view)
                for k,v in action.items():
                    np.testing.assert_equal(v,direct[k])
                obs,_,done,_=env.step(action)
                self.assertFalse(done)
            self.assertIn('tools',audit.first)
            self.assertNotIn('attack',audit.first)
            self.assertGreater(audit.counters()['prey']['requests'],0)
            self.assertEqual(audit.counters()['prey']['inferences'],0)


class EvaluationReportTests(unittest.TestCase):
    def test_partial_excludes_live_and_preserves_deaths(self):
        from scripts.vision_ablation import save
        from scripts.report_vision_ablation import baseline
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            progress = folder/'noop'/'progress'
            progress.mkdir(parents=True)
            death = dict(seed=11, survival_steps=23900, life=0, completed_day=False,
                         survived_day=False)
            save(progress/'noop_seed11.json', dict(seed=11, env_kind='minerl',
                                                   complete_result=death))
            save(progress/'noop_seed23.json', dict(seed=23, env_kind='minerl',
                                                   survival_steps=24000))
            self.assertEqual(baseline(folder, 'noop'), ({11: death}, {23: 24000}))

    def test_all_seeds_and_disabled_call_check(self):
        from scripts.vision_ablation import EVAL_SEEDS, save
        from scripts.report_vision_ablation import vision, read
        from survive_day.scoring import summarize
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for seed in EVAL_SEEDS:
                dest = folder/'D'/str(seed)
                dest.mkdir(parents=True)
                report = summarize([dict(seed=seed, survival_steps=23800, life=20,
                                         survived_day=True, alive=True)])
                report['pov_size'] = [512, 512]
                data = dict(arm='D', seed=seed, report=report, first={},
                            calls={k:dict(requests=8, inferences=0) for k in ('trunk', 'prey')})
                save(dest/'result.json', data)
            vision(folder, 'D', False)
            self.assertEqual(read(folder/'ablation.json')['completed_day_count'], 10)
            data['calls']['prey']['inferences'] = 1
            save(dest/'result.json', data)
            with self.assertRaises(ValueError):
                vision(folder, 'D', False)
