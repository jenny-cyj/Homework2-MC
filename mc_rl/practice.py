"""BC adapters for repeated actions, animal pursuit and the resource-dependent steps."""
import torch
from torch import nn
from torch.nn import functional as F

from mc_rl.macros import MACRO_INDEX as A
from mc_rl.tasks import TASK_INDEX as T
from mc_rl.skill_model import TimberHead


class PracticeHead(TimberHead):
    """Retain the pretrained policy outside the skills covered by the new examples."""

    def __init__(self, hidden, vec_hidden, num_actions):
        super().__init__(hidden, vec_hidden, num_actions)
        self.preserve_tasks = ()
        self.placement = None
        self.escape = None
        self.torch_setup = False
        self.register_buffer("escape_actions", torch.tensor([A[k] for k in
            ("forward_jump", "turn_left_big", "turn_right_big", "look_up", "look_level")]),
            persistent=False)
        self.register_buffer("retry_actions", torch.tensor(
            [A["place_table"], A["back"], A["turn_right_big"]]), persistent=False)
        self.first = self.core - self.n_task
        actions = ("craft_planks", "craft_stick", "craft_table", "place_table",
                   "craft_pickaxe", "craft_sword", "equip_sword", "equip_pickaxe",
                   "equip_meat", "eat", "craft_torch", "place_torch", "dig_down",
                   "seal_above", "sneak")
        self.register_buffer("choices", torch.tensor([A[a] for a in actions]), persistent=False)
        self.register_buffer("repeat", torch.tensor([A["chop"], A["forward"]]), persistent=False)
        self.register_buffer("levels", torch.arange(1, 9), persistent=False)
        self.recipe = nn.Sequential(nn.Linear(self.n_task + 80 + 8 + len(actions), 96),
                                    nn.ReLU(), nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1+len(actions)))
        self.search = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2), nn.ReLU(),
                                    nn.Conv2d(24, 32, 3, 2, 1), nn.ReLU(),
                                    nn.Conv2d(32, 48, 3, 2, 1), nn.ReLU(),
                                    nn.Conv2d(48, 48, 3, 2, 1), nn.ReLU(),
                                    nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.steer = nn.Sequential(nn.Linear(48*16 + 7, 96), nn.ReLU(), nn.Linear(96, num_actions))
        self.repeat_strength = nn.Parameter(torch.zeros(2))

    def task(self, x, name):
        return x[..., self.first+T[name]] > .5

    def gather(self, x):
        related = (self.task(x, "tools") | self.task(x, "torch") | self.task(x, "hunt")
                   | self.task(x, "eat") | self.task(x, "nightfall"))
        return related & (x[..., 19:24].sum(-1) == 0)

    def use_aim(self, x):
        return super().use_aim(x) | (self.gather(x) & ~self.preserved(x))

    def preserved(self, x):
        use_base = torch.zeros_like(x[..., 0], dtype=torch.bool)
        for name in self.preserve_tasks:
            use_base = use_base | self.task(x, name)
        return use_base

    def recipe_logits(self, x, mask):
        counts = torch.expm1(3*x[..., 18:28]).round()
        flags = (counts.unsqueeze(-1) >= self.levels).flatten(-2)
        state = torch.stack([x[..., 1]<.999, x[..., 1]<.75, x[..., 11]>=.075,
                             x[..., 11]>=.45, x[..., 12]>0, x[..., 13]>.5,
                             x[..., 8]>.75, x[..., 8]<-.5], -1)
        legal = mask.index_select(-1, self.choices)
        inputs = torch.cat([x[..., self.first:self.core],flags,state,legal],-1)
        logits = self.recipe(inputs)
        return torch.cat([logits[..., :1],logits[..., 1:].masked_fill(~legal,-1e8)],-1)

    def search_logits(self, x, pov):
        image = self.search(pov.permute(0,3,1,2).float()/127.5-1)
        state = torch.stack([x[..., 8],x[..., 15].clamp(max=1),x[..., 3],
                             self.task(x,"explore"), x[..., 23]>0, self.task(x,"torch"),
                             self.task(x,"nightfall")], -1)
        return self.steer(torch.cat([image,state],-1))

    def penalty(self, x):
        # Two unsuccessful swings and twelve walking decisions incur no penalty.
        if x.shape[-1] < 69:
            return x.new_zeros((*x.shape[:-1], 2))
        missed = (x[..., 67]*8-2).relu()
        walking = (x[..., 68]*32-12).relu()/4
        return torch.stack([missed,walking],-1)*F.softplus(self.repeat_strength)

    def adapt(self, logits, x, mask, search):
        dry = x[..., 3]>=290/300
        craft, wood = self.task(x,"craft"), self.task(x,"wood")
        hunt, eat = self.task(x,"hunt"), self.task(x,"eat")
        tools, torch_task = self.task(x,"tools"), self.task(x,"torch")
        night, explore = self.task(x,"nightfall"), self.task(x,"explore")
        meat = mask[..., A["equip_meat"]] | mask[..., A["eat"]]
        hunting = (hunt | (eat & ~meat)) & (x[..., 23]>0)
        seeking = (torch_task & (x[..., 22]>0)) | (night & (x[..., 19]>0))
        # Conditional movement probabilities retain the mass reserved for recipes.
        motion = self.restore < self.move.out_features
        nav = logits.masked_fill(~motion, -1e8).log_softmax(-1)
        aux = search.masked_fill(~motion, -1e8).log_softmax(-1)
        pursuit = (.22*nav.clamp(min=-12)+.78*aux).masked_fill(~motion,-1e8).log_softmax(-1)
        nav = torch.where(hunting[...,None],pursuit,nav)
        nav = torch.where((explore | seeking)[...,None],aux,nav)
        stage = self.recipe_logits(x,mask)
        combined = (stage[..., :1]+nav).index_copy(-1,self.choices,stage[..., 1:])
        late = (x[..., 11]>=.075) & (4*torch.expm1(3*x[...,18])+torch.expm1(3*x[...,19])>=5.99)
        crafting = craft & (late | (x[...,19:22].sum(-1)>0))
        special = (crafting | (eat & meat & (x[..., 1]<.999)) | hunting | explore |
                   (torch_task & (x[...,22]>0)) | night |
                   (tools & (x[...,19:24].sum(-1)>0)))
        if self.torch_setup:
            # Use the torch-specific BC selector even before the first pickaxe.
            # Otherwise the old survival gate can take over and hide underground.
            special = special | torch_task
            setup = torch_task & (x[..., 22] == 0)
            safe_stage = stage.clone()
            safe_stage[..., -3:] = safe_stage[..., -3:] - 20.
            setup_logits = (safe_stage[..., :1]+nav).index_copy(-1,self.choices,safe_stage[..., 1:])
            combined = torch.where(setup[..., None], setup_logits, combined)
        # When equipped and still looking for coal, mining direction and digging
        # depend on the visible terrain. The inventory alone cannot select them.
        mining = (torch_task & (x[...,22]>0) & ~mask[..., A["equip_pickaxe"]]
                  & (x[...,26:28].sum(-1)==0))
        mine_actions = motion.clone()
        mine_actions[A["dig_down"]] = True
        combined = torch.where(mining[...,None], search.masked_fill(~mine_actions,-1e8), combined)
        result = torch.where((special & dry)[...,None],combined,logits)
        moving = dry & (wood | craft | hunt | eat | tools | torch_task | explore | night)
        return result.index_add(-1,self.repeat,-self.penalty(x)*moving[...,None])

    def forward(self, features, obs):
        logits = super().forward(features,obs)
        x = obs["vec"]
        mask = obs.get("mask")
        if mask is None:
            mask = torch.ones_like(logits,dtype=torch.bool)
        adapted = self.adapt(logits, x, mask, self.search_logits(x, obs["pov"]))
        if self.escape is not None:
            # Redistribute the probability of jumping into an obstacle. Leave
            # harvesting, swimming and all non-navigation choices untouched.
            blocked = ((self.task(x, "wood") | self.task(x, "craft"))
                       & (x[..., 15] >= 1.) & (x[..., 3] >= 290/300))
            moves = adapted.index_select(-1, self.escape_actions)
            redirect = self.escape(x[..., 8:9]).log_softmax(-1) + moves[..., :1]
            alternatives = torch.logaddexp(moves[..., 1:], redirect[..., 1:])
            moves = torch.cat([redirect[..., :1], alternatives], -1)
            redirected = adapted.index_copy(-1, self.escape_actions, moves)
            adapted = torch.where(blocked[..., None], redirected, adapted)
        if self.placement is not None and x.shape[-1] >= 70:
            retry = (self.task(x, "craft") & (x[..., 69] > 0)
                     & mask[..., A["place_table"]] & (x[..., 3] >= 290/300))
            recovery = self.placement(x[..., 69:70]).log_softmax(-1)
            scores = (adapted.log_softmax(-1) - 10).index_copy(-1, self.retry_actions, recovery)
            adapted = torch.where(retry[..., None], scores, adapted)
        return torch.where(self.preserved(x)[..., None], logits, adapted)
