
import csv
import runpy
import sys
import types
from pathlib import Path

script = Path(sys.argv[1]).resolve()
csv_path = Path(sys.argv[2]).resolve()
sys.argv = [str(script), *sys.argv[3:]]
sys.path.insert(0, str(script.parent.parent))
sys.modules["tensorboard.compat.notf"] = types.ModuleType("tensorboard.compat.notf")

import gymnasium as gym

make_env = gym.make
vector_step = gym.vector.SyncVectorEnv.step
pending = []
global_step = 0

class EpisodeLogger(gym.Wrapper):
    def reset(self, **kwargs):
        self.reward_sum = 0.0
        self.length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.reward_sum += float(reward)
        self.length += 1
        if terminated or truncated:
            pending.append((self.reward_sum, self.length))
        return obs, reward, terminated, truncated, info

def logged_make(*args, **kwargs):
    return EpisodeLogger(make_env(*args, **kwargs))

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["global_step", "episode_return", "episode_length"])

    def logged_step(env, actions):
        global global_step
        result = vector_step(env, actions)
        global_step += env.num_envs
        if pending:
            writer.writerows((global_step, reward, length) for reward, length in pending)
            pending.clear()
            file.flush()
        return result

    gym.make = logged_make
    gym.vector.SyncVectorEnv.step = logged_step
    runpy.run_path(str(script), run_name="__main__")
