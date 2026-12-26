import unittest
from types import SimpleNamespace
import numpy as np
import torch

from scripts.escape_scenarios import scenarios
from scripts.escape_proxies import special
from scripts.train_escape import Network
from scripts.escape_paths import witness
from mc_rl.escape_dig import Digger, texture
from mc_rl.escape_support import Support


class Fixtures(unittest.TestCase):
    def test_alignment(self):
        from mc_rl.escape_threat import center_exit
        img=np.full((512,512,3),40,np.uint8)
        self.assertIsNone(center_exit(img))
        img[172:281,145:255]=[133,171,247]
        self.assertEqual(center_exit(img),'left')
        self.assertEqual(center_exit(img[:,::-1]),'right')
        img[172:281,256:370]=[133,171,247]
        self.assertIsNone(center_exit(img))
        self.assertIsNone(center_exit(np.full_like(img,[130,180,255])))

    def test_dark_shaft(self):
        from scripts.escape_trial import rendered
        from mc_rl.escape_support import overhead
        img=np.zeros((512,512,3),dtype=np.uint8)
        self.assertFalse(rendered(img))
        img[:]=9
        self.assertFalse(rendered(img))
        img[:,::40]=15
        self.assertTrue(rendered(img))
        self.assertFalse(overhead(img))
        img[236:276,236:276]=[135,175,251]
        self.assertTrue(overhead(img))

    def test_layouts(self):
        ids=set()
        for split in ('dev','valid','hold','fresh'):
            for name in ('E2','E3','E4','E5'):
                for j in scenarios(name,split):
                    self.assertNotIn(j['seed'],ids)
                    ids.add(j['seed'])
                    if name=='E2':
                        self.assertTrue(witness(j))
                    elif name=='E3':
                        self.assertFalse(witness(j))
                    if name=='E5':
                        self.assertEqual('entities' in j,j['lane']!='off')

    def test_model_contracts(self):
        for task in ['E2','E3','E4','E5']:
            env=special(task,16,909)
            net=torch.jit.script(Network(env.obs().shape[-1]))
            for _ in range(18):
                x=env.obs()
                z,v=net(x)
                r,alive,ok,hurt=env.step(z.argmax(1).numpy())
                self.assertTrue(torch.isfinite(v+r).all())
                self.assertEqual(ok.shape,(16,))
                self.assertFalse((ok&hurt).any())

    def test_no_place_without_block(self):
        a=Support(None,'E4',None,True)
        a.phase='select'
        a.room=True
        a.start={'y':64}
        a.command({'y':64,'dirt':0,'cobblestone':0},None,{})
        self.assertEqual(a.trace['handoff'],'abort')
        self.assertTrue(a.trace['mask'][0])

    def test_level_before_cut(self):
        agent=Digger(None,'E3',None,True)
        agent.picked=2
        agent.phase='cut'
        cmd={}
        agent.command({'yaw':180,'pitch':87},None,cmd)
        self.assertNotIn('attack',cmd)
        self.assertEqual(cmd['camera'][0],-87)
        img=np.zeros((512,512,3),np.uint8)
        img[:]=(115,80,55)
        self.assertGreater(texture(img)[0],.95)
