"""Smoke-test the offline submission without touching any grading world."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.features import pov_array
from mc_rl.mock_env import MockSurviveEnv
from submission import agent
from survive_day.eval import AgentEnvView, agent_pov_size


def check(repeat):
    env = MockSurviveEnv(action_repeat=repeat, privileged=False)
    try:
        view = AgentEnvView(env)
        obs = env.reset()
        obs['pov'] = pov_array(obs, 512)
        action = agent(obs, view)
        assert set(action) == set(env.action_space.no_op())
        assert agent.stage == 'wood' and len(agent.macros) == 1
        assert not agent.retired and agent.mem.sealed == 0
        # A second synthetic episode exercises the recipe, both detectors'
        # public interfaces, then food and shelter, using only the restricted view.
        env.reset()
        view = AgentEnvView(env)
        env.inv['log'] = 3
        obs = env._obs()
        for tick in range(0, 1040, repeat):
            if tick == 360:
                env.inv['beef'] = 2
                env.food = 18
                obs = env._obs()
            obs['pov'] = pov_array(obs, 512)
            action = agent(obs, view)
            obs, _, done, _ = env.step(action)
            assert not done
        assert agent.macros[0] == 'craft_planks'
        assert env.inv['wooden_sword'] and env.inv['wooden_pickaxe']
        assert env.inv['beef'] == 1 and env.food == 20
        assert env.sealed and agent.stage == 'inside' and agent.mem.sealed == 1
        print('Mock, repeat',repeat,'passed',agent.macros[:15],agent.stage)
    finally:
        env.close()


if __name__ == '__main__':
    assert callable(agent) and agent_pov_size(agent) == (512, 512)
    for repeat in (1,8):
        check(repeat)
