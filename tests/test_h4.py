import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.interaction import FeedbackAim, drop_hint
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView

CENTER = [.5,.5,.23,.22,.85]


class InteractionTests(unittest.TestCase):
    def setUp(self):
        base=MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(base.close)
        self.view=AgentEnvView(base)
        self.obs=base.reset()
        self.rgb=np.full((512,512,3),(50,110,62),np.uint8)
        self.obs['pov']=self.rgb
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type']='wooden_sword'
        self.obs['location_stats'].update(pitch=0.,yaw=0.)
        self.detector=Mock()
        self.a=FeedbackAim(Mock(),self.detector)

    def step(self,*boxes):
        self.detector.candidates.return_value=list(boxes)
        t=self.a.mem.ticks
        action=self.a(self.obs,self.view)
        self.assertEqual(self.a.mem.ticks-t,len(self.a.queue)+1)
        for _ in range(len(self.a.queue)):
            self.a(self.obs,self.view)
        return action

    def test_miss_is_not_a_kill(self):
        self.step(CENTER)
        for _ in range(12):
            self.assertFalse(self.step()['attack'])
            self.assertEqual(self.a.phase,'recover_target')
        self.step()
        self.assertIsNone(self.a.seen)
        self.assertIn('search_expired',self.a.feedback)

    def test_edge_search_and_relock(self):
        box=[.92,.55,.15,.22,.9]
        self.step(box)
        cmd=self.step()
        self.assertFalse(cmd['forward'])
        self.assertGreater(cmd['camera'][1],0)
        self.assertLessEqual(cmd['camera'][1],1.875)
        self.step(box)
        self.assertIn('relocked',self.a.feedback)

    def test_relock_cannot_restart_released_attack_before_cooldown(self):
        self.assertTrue(self.step(CENTER)['attack'])
        self.assertTrue(self.step(CENTER)['attack'])
        self.assertFalse(self.step()['attack'])
        for _ in range(5):
            self.assertFalse(self.step(CENTER)['attack'])
        self.assertTrue(self.step(CENTER)['attack'])

    def test_flash_and_drop_then_safety(self):
        self.step(CENTER)
        self.rgb[200:310,200:310]=(190,50,60)
        self.step(CENTER)
        self.assertIn('red_flash',self.a.feedback)
        self.rgb[:]=(50,110,62)
        self.rgb[300:320,250:270]=(190,65,64)
        self.assertIsNotNone(drop_hint(self.rgb,.5))
        self.assertTrue(self.step()['forward'])
        self.assertEqual(self.a.phase,'seek_drop')
        self.assertIn('possible_kill',self.a.feedback)
        self.rgb[300:460,:]=(10,30,190)
        self.assertFalse(self.step()['forward'])
        self.assertEqual(self.a.hazard,'water')
        self.assertIsNone(self.a.impact)
        self.assertIsNone(self.a.seen)

    def test_extension_capped_and_stuck_still_exits(self):
        self.step(CENTER)
        for n in range(3):
            self.a.tracking=29.75
            self.step(CENTER)
            self.assertEqual('extend' in self.a.feedback,n<2)
        self.step(CENTER)
        self.assertEqual(self.a.phase,'disengage')
        self.assertEqual(self.a.extensions,0)

    def test_no_extension_on_stale_or_weak_target(self):
        self.step([.42,.5,.23,.22,.85])
        self.a.tracking=29.75
        self.step([.42,.5,.23,.22,.85])
        self.assertNotIn('extend',self.a.feedback)
        self.step()
        self.assertEqual(self.a.phase,'disengage')

    def test_no_false_flash_on_pink_pig_and_cooldown(self):
        self.rgb[200:310,200:310]=(190,110,120)
        self.step(CENTER)
        for _ in range(7):
            self.step(CENTER)
            self.assertNotEqual(self.a.phase,'strike')
            self.assertIsNone(self.a.impact)
        self.assertTrue(self.step(CENTER)['attack'])

    def test_recovery_does_not_bypass_water_or_lava(self):
        for rgb,hazard in [((10,30,190),'water'),((245,94,10),'lava')]:
            self.a=FeedbackAim(Mock(),self.detector)
            self.rgb[:]=(50,110,62)
            self.step([.65,.5,.24,.20,.9])
            self.rgb[300:460,:]=rgb
            cmd=self.step()
            self.assertFalse(cmd['forward'] or cmd['attack'])
            self.assertEqual(self.a.hazard,hazard)
            self.assertIsNone(self.a.recovery_camera)

    def test_extension_does_not_defeat_blockage_or_reset(self):
        self.step(CENTER)
        self.a.blocked=4
        self.a.tracking=29.75
        self.step(CENTER)
        self.assertEqual(self.a.phase,'disengage')
        self.a.reset()
        self.assertIsNone(self.a.engagement_strike)
        self.assertIsNone(self.a.seen)
        self.assertEqual(self.a.extensions,0)

    def test_flash_does_not_trigger_pickup_at_edge(self):
        self.step(CENTER)
        self.rgb[200:310,200:310]=(190,50,60)
        self.step(CENTER)
        for x in (.4,.3,.2,.1):
            self.step([x,.50,.23,.22,.85])
        self.step()
        self.assertNotIn('possible_kill',self.a.feedback)
        self.assertIn('edge_search',self.a.feedback)
        self.assertEqual(self.a.phase,'recover_target')

    def test_only_paired_results_count_as_wins(self):
        from scripts.report_h4 import compare
        missed=dict(seed=1,contact=None)
        a=dict(seed=1,contact=dict(kind='Sheep'),rows=[dict(x=0,y=64,z=0)],meat=0)
        b=dict(a,contact=dict(kind='Pig'),rows=[dict(x=3,y=64,z=4)],meat=2)
        self.assertIsNone(compare(missed,b)['win_delta'])
        self.assertIsNone(compare(a,missed)['win_delta'])
        outcome=compare(a,b)
        self.assertTrue(outcome['both'])
        self.assertFalse(outcome['same_animal_class'])
        self.assertEqual(outcome['position_delta'],5.)
        self.assertEqual(outcome['win_delta'],1)

    def test_summary_distinguishes_missed_handover_and_failed_hunt(self):
        from scripts.report_h4 import aggregate
        live=dict(version='H4',seed=1,handoff=True,meat=1,strikes=1,first_strike=0,
                  min_hp=20,start_hp=20,timeout=False)
        results=[live,dict(live,seed=2,meat=0,strikes=0,first_strike=None,timeout=True),
                 dict(version='H4',seed=3,handoff=False)]
        pairs=[dict(seed=i,both=i==2,same_animal_class=False,identical_image=False)
               for i in (1,2,3)]
        totals={r['scope']:r for r in aggregate(results,pairs) if r['version']=='H4'}
        self.assertEqual(totals['all']['success_per_attempt'],1/3)
        self.assertEqual(totals['all']['success_per_handover'],.5)
        self.assertEqual(totals['all']['median_first_strike'],0)
        self.assertEqual(totals['both']['success_per_handover'],0.)
        self.assertIsNone(totals['same_animal_class']['success_per_handover'])
