import unittest
import numpy as np

from scripts.prepare_hd import select, check_chunk
from mc_rl.features import vector_size, core_vector_size
from mc_rl.tasks import TASKS, TASK_INDEX
from mc_rl.macros import MACROS, MACRO_INDEX as A


class HDCollectionTests(unittest.TestCase):
    def setUp(self):
        n = 80
        self.data = dict(labels=np.full(n,A['sneak']), vec=np.zeros((n,vector_size()),np.float32),
                         effects=np.zeros(n,bool))
        self.data['vec'][:,0] = 1
        self.row = dict(split='train',success=True,life=20)

    def test_validation_is_untouched(self):
        self.assertTrue(select(dict(self.row,split='val',success=False),self.data).all())
        self.assertEqual(np.flatnonzero(select(self.row,self.data)).tolist(), [0,1,32,64])

    def test_failed_tail(self):
        self.data['labels'][:] = A['turn_left']
        self.data['effects'][25] = True
        self.data['labels'][25] = A['craft_sword']
        keep = select(dict(self.row,success=False), self.data)
        self.assertTrue(keep[25])
        self.assertFalse(keep[30:].any())

    def test_label_integrity(self):
        row = dict(task='wood',seed=6103)
        data = dict(labels=np.array([A['chop']]),pov=np.zeros((1,512,512,3),np.uint8),
                    vec=np.zeros((1,vector_size())), mask=np.ones((1,len(MACROS)),bool),
                    episode_ids=np.array([0]),groups=np.array([6103]),ticks=np.array([0]))
        data['vec'][0,core_vector_size()-len(TASKS)+TASK_INDEX['wood']] = 1
        check_chunk(data,row,0)
        data['mask'][0,A['chop']]=False
        with self.assertRaisesRegex(ValueError,'Illegal teacher'):
            check_chunk(data,row,0)

    def test_keep_meat_pickup_even_if_not_hungry(self):
        self.data['ticks'] = np.arange(80)*8
        self.data['labels'][:] = A['forward']
        row = dict(self.row, success=False, milestones={'meat1': 80})
        self.assertEqual(np.flatnonzero(select(row, self.data)).tolist(), list(range(11)))

    def test_long_burst_only_thinned_in_training(self):
        from scripts.prepare_hd import select_field
        self.data['labels'][:]=A['attack']
        self.data['ticks']=np.arange(80)*16
        self.row['milestones']={'meat1':16*30}
        keep=select_field(self.row,self.data)
        self.assertTrue(keep[:5].all() and keep[26:31].all())
        self.assertFalse(keep[40])
        self.assertTrue(select_field(dict(self.row,split='val'),self.data).all())

    def test_no_failed_recipe_loop_in_successful_episode(self):
        from scripts.prepare_hd import select_field
        self.data['labels'][:] = A['craft_sword']
        self.data['effects'][25] = True
        self.assertEqual(np.flatnonzero(select_field(self.row,self.data)).tolist(),[25])
