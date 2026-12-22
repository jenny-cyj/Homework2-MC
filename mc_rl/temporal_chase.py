"""Experimental visible-prey BC. The day controller retains vetoes and pickups."""
from collections import deque

import numpy as np
import torch
from torch import nn

from mc_rl.chase_features import ACTIONS, FEATURES, chase_features
from mc_rl.local_chase import PursuitDay

LENGTH = 6


class History:
    """A left-padded window. Never bridge lost detections or episode resets."""

    def __init__(self):
        self.frames = deque(maxlen=LENGTH)
        self.last = None

    def append(self, tick, features):
        if self.last is None or not 0 < tick-self.last <= 16:
            self.frames.clear()
        self.frames.append(features)
        self.last = tick
        result = np.zeros((LENGTH,len(FEATURES)+1),np.float32)
        result[-len(self.frames):,:-1] = np.stack(self.frames)
        result[-len(self.frames):,-1] = 1
        return result


class Policy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ('mlp','gru'):
            raise ValueError(kind)
        self.kind = kind
        self.register_buffer('mean',torch.zeros(len(FEATURES)))
        self.register_buffer('scale',torch.ones(len(FEATURES)))
        self.encode = nn.Sequential(nn.Linear(len(FEATURES),32),nn.ReLU())
        if kind == 'gru':
            self.memory = nn.GRUCell(32,24)
            self.out = nn.Linear(24,len(ACTIONS))
        else:
            self.out = nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,len(ACTIONS)))

    def forward(self, windows):
        x = self.encode(((windows[:,:,:-1]-self.mean)/self.scale).clamp(-5,5))
        if self.kind == 'mlp':
            return self.out(x[:,-1])
        hidden = x.new_zeros((len(x),24))
        for t in range(x.size(1)):
            hidden = torch.where(windows[:,t,-1:] > 0, self.memory(x[:,t],hidden),hidden)
        return self.out(hidden)


def load_model(path):
    data = torch.load(path,map_location='cpu',weights_only=True)
    if (data['length'],data['features'],data['actions']) != (LENGTH,FEATURES,ACTIONS):
        raise ValueError('Incompatible pursuit checkpoint')
    model = Policy(data['kind'])
    model.load_state_dict(data['weights'])
    return model.eval()


class TemporalDay(PursuitDay):
    def __init__(self,trunk,prey,model,threshold=.50):
        super().__init__(trunk,prey)
        self.model, self.threshold = model.eval(), threshold

    def reset(self):
        super().reset()
        self.history = History()
        self.proposals = self.changed = 0

    def decide(self,pov,s):
        self._pov = pov
        self._proposed = None
        try:
            action = super().decide(pov,s)
            if self.history.last != s['ticks']:
                self.history = History()
            if self._proposed == action and self.phase == 'bc_track':
                self.changed += 1
            return action
        finally:
            self._pov = None

    @torch.inference_mode()
    def choose_pursuit(self,s,box):
        x = self.history.append(s['ticks'],chase_features(self._pov,s,box))
        self.proposals += 1
        confidence, label = self.model(torch.from_numpy(x[None])).softmax(-1)[0].max(0)
        proposed = ACTIONS[label.item()]
        # Resolve the normal rule first. It owns strike timing, range and pickup.
        prior = self.chase_pos, self.strikes
        rule = super().choose_pursuit(s,box)
        if (rule == 'attack' or proposed in (rule,'attack') or
                not torch.isfinite(confidence) or confidence.item() < self.threshold):
            return rule
        u,v = box[:2]
        if ((proposed == 'turn_left' and u >= .47) or
                (proposed == 'turn_right' and u <= .53) or
                (proposed == 'look_down' and (v <= .53 or s['pitch'] >= 75)) or
                (proposed == 'look_up' and (v >= .47 or s['pitch'] <= -60)) or
                (proposed == 'look_level' and abs(s['pitch']) <= 12)):
            return rule
        self.chase_pos, self.strikes = prior
        if proposed in ('forward','forward_jump'):
            self.chase_pos = s['x'], s['z']
            self.strikes = 0
        self._proposed = proposed
        self.phase = 'bc_track'
        return proposed
