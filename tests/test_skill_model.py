import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch

from mc_rl.features import vector_size
from mc_rl.macros import MACRO_INDEX, NUM_MACROS
from mc_rl.models import GROUPED_ARCHES, ActorCritic, load_checkpoint, save_checkpoint
from mc_rl.tasks import TASK_INDEX, TASKS
from mc_rl.features import core_vector_size
from mc_rl.ppo import ppo_loss


def check_round_trip_and_dapg(tmp_path, arch):
    torch.manual_seed(123)
    n = 5
    obs = dict(vec=torch.zeros(n, vector_size()),
               pov=torch.randint(256, (n,64,64,3), dtype=torch.uint8),
               mask=torch.ones(n,NUM_MACROS,dtype=torch.bool))
    obs["vec"][1:, 3] = 1.0
    for i, task in enumerate(["wood", "wood", "craft", "survive_day", "tools"]):
        obs["vec"][i,core_vector_size()-len(TASKS)+TASK_INDEX[task]] = 1.
    obs["mask"][:, MACRO_INDEX["craft_stick"]] = False
    model = ActorCritic(vector_size(), NUM_MACROS, arch=arch)
    logits, value = model(obs)
    assert logits.shape == (n, NUM_MACROS)
    assert value.shape == (n,)
    assert torch.all(logits.softmax(-1)[~obs["mask"]] == 0)
    path = tmp_path / "bc.pt"
    save_checkpoint(path, model)
    other, _ = load_checkpoint(path, upgrade=True)
    torch.testing.assert_close(other(obs)[0], logits)
    actions, logp, _ = other.act(obs)
    loss, stats = ppo_loss(logits, value, obs["mask"], actions, logp.detach(),
                           torch.arange(n).float(), torch.ones(n), actions, .2, .5, .01, .5)
    loss.backward()
    assert "bc_loss" in stats
    for layer in [model.v, model.pi.move, model.pi.choice, model.encoder.image[0]]:
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def check_grouped_actions_keep_macro_order():
    model = ActorCritic(vector_size(), NUM_MACROS, arch="phase_cnn")
    with torch.no_grad():
        model.pi.choice.bias.fill_(-10)
        model.pi.choice.bias[0] = 10
        model.pi.move.bias.fill_(-10)
        # The last motion is sprint_jump, which is at the end of the full macro table.
        model.pi.move.bias[-1] = 10
        logits = model.pi(torch.zeros(1, model.hidden + model.vec_hidden))
    assert logits.argmax(-1).item() == MACRO_INDEX["sprint_jump"]


class TestSkillModel(unittest.TestCase):
    def test_round_trip_and_dapg(self):
        with TemporaryDirectory() as tmp:
            for arch in ("skill_cnn", "phase_cnn", "survival_cnn", "air_cnn", "day_cnn"):
                with self.subTest(arch=arch):
                    check_round_trip_and_dapg(Path(tmp), arch)

    def test_macro_order(self):
        check_grouped_actions_keep_macro_order()

    def test_timber_only_changes_wood_and_craft(self):
        torch.manual_seed(17)
        day = ActorCritic(vector_size(), NUM_MACROS, arch="day_cnn")
        timber = ActorCritic(vector_size(), NUM_MACROS, arch="timber_cnn")
        missing, unexpected = timber.load_state_dict(day.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all(k.startswith("pi.aim.") for k in missing))
        tasks = ["wood", "craft", "survive_day", "tools", "craft"]
        n = len(tasks)
        obs = dict(vec=torch.zeros(n, vector_size()),
                   pov=torch.randint(256, (n, 64, 64, 3), dtype=torch.uint8),
                   mask=torch.ones(n, NUM_MACROS, dtype=torch.bool))
        obs["vec"][:-1, 3] = 1.
        for i, task in enumerate(tasks):
            obs["vec"][i, core_vector_size() - len(TASKS) + TASK_INDEX[task]] = 1.
        before = day(obs)[0]
        after = timber(obs)[0]
        self.assertTrue(torch.equal(before[2:], after[2:]))
        self.assertFalse(torch.equal(before[:2], after[:2]))
        for action in ("craft_planks", "craft_stick", "dig_down", "sneak"):
            j = MACRO_INDEX[action]
            torch.testing.assert_close(before.softmax(-1)[:,j], after.softmax(-1)[:,j])
        (-after.log_softmax(-1)[:2, MACRO_INDEX["chop"]].mean()).backward()
        grad = timber.pi.aim[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
