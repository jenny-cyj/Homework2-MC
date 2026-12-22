import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.focus import FocusedAim
from mc_rl.mock_env import MockSurviveEnv
from scripts.h5_handoff import extension, GRANT
from survive_day.eval import AgentEnvView


class BudgetTest(unittest.TestCase):
    def test_boundaries_and_stagnation(self):
        status=dict(life=20,food=20,air=300)
        r=dict(t=598,life=20,phase='track',strike=False,target=[.5,.5,.1,.1,.6],
               events=[],hazard=None,stage='hunt',lock=1)
        self.assertEqual(extension([r],600,status),'visible')
        self.assertNotIn(extension([r,dict(r,t=698)],700,status),GRANT)
        self.assertEqual(extension([dict(r,t=620,strike=True),dict(r,t=698)],700,status),'swing')
        self.assertEqual(extension([dict(r,t=620),dict(r,t=698,target=[.5,.5,.16,.15,.7])],700,status),'closer')
        self.assertEqual(extension([dict(r,phase='seek_drop',target=None)],600,status),'pickup')
        self.assertEqual(extension([dict(r,t=590,events=['red_flash']),dict(r,phase='recover_target',target=None)],600,status),'impact')
        self.assertNotIn(extension([dict(r,phase='survey',target=None)],600,status),GRANT)
        self.assertNotIn(extension([dict(r,hazard='lava')],600,status),GRANT)
        self.assertNotIn(extension([r],600,dict(status,air=270)),GRANT)
        self.assertNotIn(extension([dict(r,t=1198,phase='seek_drop')],1200,status),GRANT)


class FocusTest(unittest.TestCase):
    def setUp(self):
        base=MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(base.close)
        self.view=AgentEnvView(base)
        self.obs=base.reset()
        self.img=np.full((512,512,3),(50,110,62),np.uint8)
        self.obs['pov']=self.img
        self.obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        self.obs['equipped_items']['mainhand']['type']='wooden_sword'
        self.obs['location_stats'].update(pitch=0.,yaw=0.)
        self.detector=Mock()
        self.a=FocusedAim(Mock(),self.detector)
        self.box=[.5,.5,.14,.14,.82]

    def step(self,*boxes):
        self.detector.candidates.return_value=list(boxes)
        start=self.a.mem.ticks
        action=self.a(self.obs,self.view)
        self.assertEqual(self.a.mem.ticks-start,len(self.a.queue)+1)
        while self.a.queue:
            self.a(self.obs,self.view)
        return action

    def test_distractor_after_long_gap_and_reset(self):
        self.step(self.box)
        for _ in range(7):
            self.step()
        self.assertFalse(self.step([.94,.5,.14,.14,.99])['attack'])
        self.assertIsNone(self.a.target)
        self.assertIn('reject_other',self.a.feedback)
        self.step([.53,.50,.14,.14,.2])
        self.assertEqual(self.a.lock,1)
        self.assertIsNotNone(self.a.target)
        for _ in range(13):
            self.step()
        self.assertIsNone(self.a.lock)
        self.step(self.box)
        self.assertEqual(self.a.lock,2)
        self.a.reset()
        self.assertIsNone(self.a.lock)
        self.assertIsNone(self.a.prey.last)
        self.assertEqual(self.a.serial,0)

    def test_neighbour_cannot_steal_lock(self):
        other=[.63,.5,.14,.14,.75]
        self.step(self.box,other)
        self.step(other)
        self.assertIsNone(self.a.target)
        self.step([.5,.5,.14,.14,.2],other)
        self.assertEqual(self.a.target[0],.5)

    def test_ambiguous_crossing(self):
        self.step(self.box)
        self.step([.45,.5,.14,.14,.9],[.55,.5,.14,.14,.9])
        self.assertIsNone(self.a.target)
        self.assertIn('ambiguous',self.a.feedback)

    def test_dark_coat_rejects_white_and_preserves_damage_overlay(self):
        self.img[204:308,204:308]=(24,24,24)
        near=[.5,.5,.25,.25,.9]
        self.assertTrue(self.step(near)['attack'])
        self.img[204:308,204:308]=(210,48,48)
        self.step(near)
        self.assertIsNotNone(self.a.target)
        self.assertLess(self.a.prey.reference[0],.2)
        self.img[204:308,204:308]=(220,220,220)
        self.assertFalse(self.step(near)['attack'])
        self.assertIsNone(self.a.target)

    def test_climb_after_looking_level(self):
        self.step(self.box)
        self.a.previous='look_level'
        self.a.rise_until=16
        cmd=self.step([.5,.35,.14,.14,.85])
        self.assertTrue(cmd['forward'] and cmd['jump'])
        self.assertIn('climb_try',self.a.feedback)
        self.img[310:470,:]=(0,45,220)
        cmd=self.step([.5,.35,.14,.14,.85])
        self.assertFalse(cmd['forward'] or cmd['jump'] or cmd['left'] or cmd['right'])
        self.assertEqual(self.a.hazard,'water')
        self.assertIsNone(self.a.lock)

    def test_two_failed_jumps_then_safe_diagonal(self):
        for _ in range(8):
            cmd=self.step(self.box)
            self.assertFalse(cmd['left'] or cmd['right'])
        cmd=self.step(self.box)
        self.assertTrue(cmd['right'] and cmd['forward'] and cmd['jump'])
        self.img[330:465,405:500]=(0,35,230)
        cmd=self.step(self.box)
        self.assertFalse(cmd['right'])
        self.img[310:470,:]=(244,91,7)
        cmd=self.step(self.box)
        self.assertFalse(cmd['forward'] or cmd['left'] or cmd['right'])
        self.assertEqual(self.a.hazard,'lava')


class AdaptiveDrillTest(unittest.TestCase):
    def simulate(self,meat_at,mode):
        from pathlib import Path
        from unittest.mock import patch
        from scripts.h5_handoff import student
        from scripts.report_h5 import validate
        base=MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(base.close)
        obs=base.reset()
        obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        obs['equipped_items']['mainhand']['type']='wooden_sword'
        base.steps=123
        def advance(action):
            base.steps+=1
            if base.steps-123==meat_at:
                obs['inventory']['chicken']=2
            return obs,None,False,dict(survival_steps=base.steps,alive=True)
        base.step=advance

        class Agent:
            queue=[]
            stage='hunt'
            phase='track'
            pending='look_up'
            target=[.5,.5,.15,.15,.85]
            hazard=risk_reason=None
            lock=1
            retired=False
            def __call__(self,public,view):
                t=base.steps-123
                self.prev_state=dict(ticks=t)
                self.feedback=[]
                if self.queue:
                    self.queue.pop()
                else:
                    self.queue.append(None)
                    if mode=='impact' and t%100==98:
                        self.feedback=['red_flash']
                return base.action_space.no_op()

        with patch('scripts.h5_handoff.drill.save_frame'),patch('builtins.print'):
            result=student(base,obs,Agent(),Path('mock'))
        validate(dict(result,contact=True))
        return result

    def test_count_pickup_on_deadline_and_after_extension(self):
        early=self.simulate(600,'track')
        late=self.simulate(601,'track')
        self.assertEqual((early['elapsed'],early['meat600'],early['checkpoints']),(600,2,[]))
        self.assertEqual((late['elapsed'],late['meat600'],late['meat']),(601,0,2))
        self.assertEqual(len(late['checkpoints']),1)

    def test_no_extra_time_for_a_static_box_after_first_extension(self):
        result=self.simulate(None,'track')
        self.assertEqual(result['elapsed'],700)
        self.assertEqual(result['checkpoints'][-1]['reason'],'stalled')

    def test_hard_stop_even_with_repeated_feedback(self):
        result=self.simulate(None,'impact')
        self.assertEqual(result['elapsed'],1200)
        self.assertEqual(sum(c['granted'] for c in result['checkpoints']),6)
        self.assertEqual(result['checkpoints'][-1]['reason'],'cap')


class SidePathTest(unittest.TestCase):
    def test_horizon_and_disconnected_water(self):
        from mc_rl.side_path import side_clear
        state=dict(y=64,pitch=0)
        im=np.full((512,256,3),(50,110,62),np.uint8)
        im[:280,:]=(120,161,238)
        self.assertTrue(side_clear(im,state))
        im[300:330,10:50]=(20,40,205)
        self.assertFalse(side_clear(im,state))
        im[:]=(50,110,62)
        im[264:292,10:50]=(20,40,205)
        self.assertFalse(side_clear(im,state))
        im[264:292,10:50]=(244,91,7)
        self.assertFalse(side_clear(im,state))

    def test_diagonal_requires_safe_side_and_forward_path(self):
        from mc_rl.side_path import SidePathAim
        base=MockSurviveEnv(action_repeat=1,privileged=False)
        self.addCleanup(base.close)
        view=AgentEnvView(base)
        obs=base.reset()
        obs['inventory'].update(wooden_sword=1,wooden_pickaxe=1)
        obs['equipped_items']['mainhand']['type']='wooden_sword'
        obs['location_stats'].update(pitch=0.,yaw=0.)
        obs['pov']=np.full((512,512,3),(50,110,62),np.uint8)
        obs['pov'][:280,:]=(120,161,238)
        detector=Mock()
        detector.candidates.return_value=[[.5,.5,.14,.14,.82]]
        agent=SidePathAim(Mock(),detector)
        for _ in range(16):
            agent(obs,view)
        self.assertTrue(agent(obs,view)['right'])
        agent(obs,view)
        obs['pov'][330:450,399:500]=(15,45,210)
        self.assertFalse(agent(obs,view)['right'])
        agent(obs,view)
        obs['pov'][330:450,:]=(245,90,6)
        cmd=agent(obs,view)
        self.assertFalse(cmd['right'] or cmd['left'] or cmd['forward'])
        self.assertEqual(agent.hazard,'lava')
