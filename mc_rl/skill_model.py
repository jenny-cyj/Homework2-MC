"""BC / PPO 共用的分组动作策略。输入仅来自原版 vec 和 POV。"""
import torch
from torch import nn

from mc_rl.features import VECTOR_NAMES, VECTOR_INVENTORY_ITEMS
from mc_rl.macros import MACROS


class SkillEncoder(nn.Module):
    """分开编码背包决策和画面中的移动决策，供策略与价值头共用。"""

    def __init__(self, vec_dim, hidden, vec_hidden, timed=False):
        super().__init__()
        self.timed = timed
        self.start = len(VECTOR_NAMES) + 2
        self.count = len(VECTOR_INVENTORY_ITEMS)
        # 背包里的 0、1、2、3 根木头经 log1p 压缩后很接近。展开成累积计数特征。
        self.register_buffer("levels", torch.arange(1, 9, dtype=torch.float32), persistent=False)
        self.stage = nn.Sequential(
            nn.Linear(vec_dim + 8 * self.count + (8 if timed else 0), vec_hidden), nn.ReLU(),
            nn.Linear(vec_hidden, vec_hidden), nn.ReLU(),
        )
        self.image = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        )
        self.motion = nn.Sequential(nn.Linear(64 * 16 + vec_dim, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, obs):
        vec = obs["vec"]
        counts = torch.expm1(vec[..., self.start:self.start + self.count] * 3).round()
        bins = (counts.unsqueeze(-1) >= self.levels).to(vec.dtype).flatten(-2)
        if self.timed:
            # 计时和封顶进度只来自标准观测。原地转身也会积累 stuck，勿用它判断避难。
            clock = (vec[..., 11:12] * 12 >= self.levels).to(vec.dtype)
            stage_vec = vec.clamp(-1., 1.).clone()
            stage_vec[..., 15:18] = 0.  # stuck 和绝对朝向
            stage_vec[..., 12] = (vec[..., 12] * 4).clamp(max=1.)
            stage_vec[..., 9:11] *= .1
            stage = self.stage(torch.cat([stage_vec, bins, clock], -1))
            vec = vec.clamp(-1., 1.)
        else:
            stage = self.stage(torch.cat([vec, bins], -1))
        rgb = obs["pov"].permute(0, 3, 1, 2).float() / 127.5 - 1.
        motion = self.motion(torch.cat([self.image(rgb), vec], -1))
        return torch.cat([motion, stage], -1)


class SkillHead(nn.Module):
    """学习选择移动/交互或具体的背包、避难动作。移动组内的条件概率由画面和向量决定。"""

    def __init__(self, hidden, vec_hidden, num_actions):
        super().__init__()
        self.hidden = hidden
        motion = {"forward", "forward_jump", "back", "sprint_jump", "turn_left", "turn_right",
                  "turn_left_big", "turn_right_big", "look_up", "look_down", "look_level",
                  "chop", "attack"}
        if num_actions != len(MACROS):
            raise ValueError("skill_cnn requires the full macro set")
        order = sorted(range(num_actions), key=lambda i: MACROS[i] not in motion)
        self.register_buffer("restore", torch.tensor(order).argsort(), persistent=False)
        self.move = nn.Linear(hidden, len(motion))
        self.choice = nn.Linear(vec_hidden, 1 + num_actions - len(motion))

    def forward(self, features):
        motion = self.move(features[..., :self.hidden]).log_softmax(-1)
        choices = self.choice(features[..., self.hidden:])
        grouped = torch.cat([choices[..., :1] + motion, choices[..., 1:]], -1)
        return grouped.index_select(-1, self.restore)


class SurvivalHead(SkillHead):
    """在制作、移动策略外学习避难的条件分布，避免已携带的物品干扰封顶。"""

    def __init__(self, hidden, vec_hidden, num_actions):
        super().__init__(hidden, vec_hidden, num_actions)
        from mc_rl.features import core_vector_size
        from mc_rl.tasks import TASKS

        self.core = core_vector_size()
        self.n_task = len(TASKS)
        self.register_buffer("times", torch.arange(1, 9).float(), persistent=False)
        self.register_buffer("safety", torch.tensor([MACROS.index(n) for n in
                             ("dig_down", "seal_above", "sneak")]), persistent=False)
        self.gate = nn.Sequential(nn.Linear(self.n_task + 18, 64), nn.ReLU(),
                                  nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))

    def safety_logits(self, x):
        time = (x[..., 11:12] * 12 >= self.times).to(x.dtype)
        part = torch.cat([x[..., self.core-self.n_task:self.core], time,
                          x[..., [0, 3, 4, 6, 7, 8, 11, 14]],
                          (x[..., 12:13] * 4).clamp(max=1),
                          (x[..., 24:25] * 3).clamp(max=2)], -1)
        return self.gate(part)

    def forward(self, features, obs):
        gate = self.safety_logits(obs["vec"])
        main = super().forward(features)
        if obs.get("mask") is not None:
            main = main.masked_fill(~obs["mask"][..., :main.shape[-1]], -1.e8)
        main = main.index_fill(-1, self.safety, -1.e8)
        logits = main.log_softmax(-1) + gate[..., :1]
        return logits.index_copy(-1, self.safety, gate[..., 1:])


class AirHead(SurvivalHead):
    """低空气量时用跨任务共享的小型 BC 分支，避免被陆地上的采木信号干扰。"""

    def __init__(self, hidden, vec_hidden, num_actions):
        super().__init__(hidden, vec_hidden, num_actions)
        self.swim = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, num_actions))

    def swim_logits(self, vec):
        # 空气、俯仰、停滞程度和相对出生点的方向与距离。全部来自标准观测。
        return self.swim(vec[..., [3, 8, 15, self.core, self.core+1, self.core+2]].clamp(-1, 1))

    def forward(self, features, obs):
        main = super().forward(features, obs)
        vec = obs["vec"]
        # 只按老师进入脱困模式的条件分组，分组内部仍学习全部宏动作。
        return torch.where(vec[..., 3:4] < 290/300, self.swim_logits(vec), main)


class DayHead(AirHead):
    """为全天生存单独学习避难时机，其他任务继续使用原先的动作分布。"""

    def __init__(self, hidden, vec_hidden, num_actions):
        super().__init__(hidden, vec_hidden, num_actions)
        from mc_rl.tasks import TASK_INDEX

        self.day_col = self.core - self.n_task + TASK_INDEX["survive_day"]
        self.day = nn.Sequential(nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 4))

    def day_logits(self, x):
        features = torch.stack([(x[..., 11]*12).clamp(max=3), x[..., 8],
                                (x[..., 22:24].sum(-1)>0).float(),
                                (x[..., 12]*4).clamp(max=1),
                                torch.expm1(3*x[..., 24]).clamp(max=3)/3], -1)
        return self.day(features)

    def safety_logits(self, x):
        return torch.where(x[..., self.day_col:self.day_col+1] > .5,
                           self.day_logits(x), super().safety_logits(x))


class TimberHead(DayHead):
    """在采木和制作任务内，用画面中心的特征重新估计挥击相对移动的概率。"""

    def __init__(self, hidden, vec_hidden, num_actions):
        super().__init__(hidden, vec_hidden, num_actions)
        from mc_rl.tasks import TASK_INDEX

        self.wood = self.core - self.n_task + TASK_INDEX["wood"]
        self.craft = self.core - self.n_task + TASK_INDEX["craft"]
        self.chop = MACROS.index("chop")
        self.aim = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(768, 64), nn.ReLU(), nn.Linear(64, 1))

    def aim_logits(self, pov):
        h, w = pov.shape[1:3]
        crop = pov[:,h//4:3*h//4,w//4:3*w//4].permute(0,3,1,2).float()/127.5-1.
        return self.aim(crop).squeeze(-1)

    def use_aim(self, x):
        return (x[..., self.wood] + x[..., self.craft]) > .5

    def forward(self, features, obs):
        logits = super().forward(features, obs)
        x = obs["vec"]
        active = self.use_aim(x) & (x[..., 3] >= 290/300)
        # 只在移动组内重分配概率质量，保持制作、避难等动作的总概率。
        movable = (self.restore < self.move.out_features).clone()
        movable[self.chop] = False
        rest = logits.masked_fill(~movable, -1.e8).logsumexp(-1)
        orig = logits[..., self.chop]
        total = torch.logaddexp(rest, orig)
        odds = .3*(orig-rest).clamp(-6., 6.) + .7*self.aim_logits(obs["pov"]).clamp(-7., 7.)
        revised = torch.where(movable, logits+(total-rest+nn.functional.logsigmoid(-odds))[..., None], logits)
        revised[..., self.chop] = total + nn.functional.logsigmoid(odds)
        return torch.where(active[..., None], revised, logits)
