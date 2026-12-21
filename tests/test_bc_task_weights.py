"""Verify task weights affect training gradients and leave validation unweighted."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from mc_rl.imitation import _bc_sample_weights, bc_step
from mc_rl.features import core_vector_size, vector_size
from mc_rl.tasks import TASKS, TASK_INDEX


class LogitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([[1., -1.], [.5, -.2], [-.4, .7]]))

    def forward(self, obs):
        return self.logits, torch.zeros(3)


class TaskWeightTest(unittest.TestCase):
    def test_task_mapping_and_defaults(self):
        vec = np.zeros((3, vector_size()), np.float32)
        start = core_vector_size()-len(TASKS)
        for i, name in enumerate(['craft', 'survive_day', 'eat']):
            vec[i, start+TASK_INDEX[name]] = 1
        np.testing.assert_array_equal(_bc_sample_weights(vec, {'craft':1.5,'survive_day':2}), [1.5,2,1])
        np.testing.assert_array_equal(_bc_sample_weights(vec, {}), [1,1,1])
        for bad in [{'unknown':2}, {'craft':0}, {'craft':-1}, {'craft':float('nan')}, {'craft':float('inf')}, []]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _bc_sample_weights(vec,bad)

    def test_combined_weighted_loss_and_gradient(self):
        model = LogitModel()
        labels=torch.tensor([0,1,0]);cw=torch.tensor([1.,3.]);sw=torch.tensor([2.,1.5,1.])
        expected_logits=model.logits.detach().clone().requires_grad_()
        ce=torch.nn.functional.cross_entropy(expected_logits,labels,reduction='none')
        effective=cw[labels]*sw
        expected=(ce*effective).sum()/effective.sum()
        expected.backward()
        loss=bc_step(model,torch.optim.SGD(model.parameters(),lr=.05),{},labels,cw,
                     sample_weight=sw,max_grad_norm=100)
        self.assertAlmostEqual(loss,float(expected),places=6)
        torch.testing.assert_close(model.logits.detach(),expected_logits.detach()-.05*expected_logits.grad)

    def test_all_ones_and_common_scaling(self):
        models=[LogitModel() for _ in range(3)]
        losses=[]
        for model,sw in zip(models,[None,torch.ones(3),torch.ones(3)*2]):
            losses.append(bc_step(model,torch.optim.SGD(model.parameters(),lr=.05),{},
                                  torch.tensor([0,1,0]),torch.tensor([1.,3.]),sample_weight=sw))
        for model,loss in zip(models[1:],losses[1:]):
            self.assertAlmostEqual(loss,losses[0],places=6)
            torch.testing.assert_close(model.logits,models[0].logits)

    def test_training_passes_task_weights_only_to_training(self):
        from mc_rl.imitation import train_bc
        # 两个验证样本不得进入训练 minibatch。
        n=8
        vec=np.zeros((n,vector_size()),np.float32)
        start=core_vector_size()-len(TASKS)
        for i in range(n):vec[i,start+TASK_INDEX['survive_day' if i%2 else 'craft']]=1
        mask=np.ones((n,33),dtype=bool)
        data=dict(vec=vec,pov=np.zeros((n,64,64,3),np.uint8),mask=mask,
                  labels=np.ones(n,np.int64),groups=np.array([2]*6+[21]*2))
        calls=[]
        def step(model,opt,obs,labels,cw,**kwargs):
            calls.append(kwargs['sample_weight'].clone())
            return 0.
        with patch('mc_rl.imitation.bc_step',side_effect=step), patch('mc_rl.imitation.evaluate_bc',return_value={'val_acc':.5,'val_rare_acc':.4}) as evaluate:
            _,hist=train_bc(data,arch='mlp',epochs=1,device='cpu',batch_size=8,
                            task_weights={'craft':1.5,'survive_day':2},log_fn=lambda _:None)
        self.assertEqual(len(calls),1)
        self.assertEqual(sorted(calls[0].tolist()),[1.5]*3+[2.]*3)
        np.testing.assert_array_equal(evaluate.call_args.args[2],[6,7])
        self.assertEqual(hist[0]['task_weights'],{'craft':1.5,'survive_day':2})


if __name__=='__main__':unittest.main()
