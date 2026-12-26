import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.features import snapshot
from mc_rl.hunter import choose_prey
from mc_rl.prey_guard import GuardedPrey
from mc_rl.prey_pig import chroma, pig_boxes, PigPrey
from mc_rl.terrain_observation import Terrain
from mc_rl.unified import UnifiedDay, build_unified


class PigTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((512,512,3),(60,110,50),np.uint8)
        colours = np.array([[v,int(v*(.58+.08*(v%2))),int(v*(.58+.08*(v%2)))]
                            for v in range(130,145)],np.uint8)
        self.rgb[248:259,249:264] = colours
        self.palette = np.zeros(2048,np.uint8)
        self.palette[chroma(colours)] = 1
        self.prey = PigPrey.__new__(PigPrey)
        GuardedPrey.__init__(self.prey,Mock())
        self.prey.detector.candidates.return_value = []
        self.prey.secondary = None
        self.prey.cutoff = .35
        self.prey.score = Mock(return_value=.9)
        self.prey.palette = self.palette

    def test_small_only_when_enabled(self):
        boxes = self.prey.candidates(self.rgb,.30)
        self.assertEqual(len(boxes),1)
        self.assertIsNone(choose_prey(boxes,0,None))
        self.assertIsNotNone(choose_prey(boxes,0,None,small=True))
        self.assertFalse(self.prey.candidates(self.rgb,.50))

    def test_no_duplicate(self):
        big = [.5,.5,.08,.08,.6]
        self.prey.detector.candidates.return_value = [big]
        self.assertEqual(self.prey.candidates(self.rgb,.30),[big])

    def test_dark_block_and_flash(self):
        for flashing in (False,True):
            tones = np.arange(225,240) if flashing else np.arange(80,95)
            colors = np.array([[v,int(v*q),int(v*q)] for v in tones
                               for q in [.58+.08*(v%2) if flashing else .64]],np.uint8)
            self.rgb[248:259,249:264] = colors
            self.palette[chroma(colors)] = 1
            self.assertFalse(self.prey.candidates(self.rgb,.30))
            self.assertEqual(bool(self.prey.candidates(self.rgb,.16)),flashing)

    def test_tiny_component(self):
        self.rgb[253:259] = (60,110,50)
        self.rgb[:,257:] = (60,110,50)
        self.rgb[248:253,249:257] = np.array([[v,int(v*q),int(v*q)]
            for v in range(130,145,2) for q in [.58 if v%4 else .66]],np.uint8)
        self.palette[chroma(self.rgb[248,249:257])] = 1
        boxes = self.prey.candidates(self.rgb,.30)
        self.assertEqual(len(boxes),1)
        self.assertIsNotNone(choose_prey(boxes,0,None,small=True))

    def test_near_components_only_for_opted_in_tracking(self):
        pattern = self.rgb[248,249:264].copy()
        self.rgb[:] = [60,110,50]
        self.rgb[200:275,160:295] = np.tile(pattern,(9,1))
        self.assertEqual(self.prey.candidates(self.rgb,.16),[])
        self.prey.follow_near = True
        self.assertEqual(self.prey.candidates(self.rgb,.30),[])
        self.assertEqual(len(self.prey.candidates(self.rgb,.16)),1)
        self.rgb[200:275,160:400] = np.tile(pattern,(16,1))
        self.assertEqual(self.prey.candidates(self.rgb,.16),[])

    def test_reject_flat_and_noise(self):
        self.rgb[248:259,249:264] = [140,89,89]
        self.assertFalse(pig_boxes(self.rgb,self.palette))
        self.rgb[:] = (245,50,50)
        self.assertFalse(pig_boxes(self.rgb,self.palette))
        with self.assertRaises(ValueError):
            pig_boxes(self.rgb[:99],self.palette)

    def test_handoff(self):
        agent = UnifiedDay(Mock(),self.prey,Mock(return_value=[]))
        agent.sensor = Mock(return_value=Terrain())
        state = dict(snapshot({}),wooden_pickaxe=1,wooden_sword=1,hand='wooden_sword',y=64.)
        for t in (0,8,16):
            state['ticks'] = t
            agent.choose({'pov':self.rgb},state)
            self.assertEqual(agent.stage,'hunt' if t else 'explore')
            if t:
                self.assertIsNotNone(agent.target)
                self.assertLess(max(agent.target[2:4]),.04)

    def test_requires_guard(self):
        with self.assertRaisesRegex(ValueError,'prey_surface'):
            build_unified(pig_palette='dummy')
