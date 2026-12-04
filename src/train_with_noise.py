import sys

import gymnasium as gym
import numpy as np

angle_noise_std = float(sys.argv.pop(1))
original_make = gym.make

class PoleAngleNoise(gym.ObservationWrapper):
    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, "noise_rng"):
            noise_seed = None if seed is None else np.random.SeedSequence([seed, 2026])
            self.noise_rng = np.random.default_rng(noise_seed)
        return super().reset(seed=seed, options=options)

    def observation(self, obs):
        noisy_obs = obs.copy()
        noisy_obs[2] += self.noise_rng.normal(0.0, angle_noise_std)
        return noisy_obs

def make_with_angle_noise(env_id, *args, **kwargs):
    env = original_make(env_id, *args, **kwargs)
    return PoleAngleNoise(env) if env_id == "CartPole-v1" else env

gym.make = make_with_angle_noise

import runpy
import sys
import types

sys.modules["tensorboard.compat.notf"] = types.ModuleType("tensorboard.compat.notf")

script, checkpoint = sys.argv[1:3]
sys.argv = [script, *sys.argv[3:]]
result = runpy.run_path(script, run_name="__main__")

steps = result["global_step"]
if steps != 500_224:
    raise RuntimeError(f"Expected 500224 training steps, got {steps}.")

import torch

torch.save(result["agent"].state_dict(), checkpoint)
print(f"Training steps: {steps}")
print(f"Checkpoint saved: {checkpoint}")
