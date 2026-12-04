
import csv
import runpy
import statistics
import sys
import types
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.modules["tensorboard.compat.notf"] = types.ModuleType("tensorboard.compat.notf")

script, baseline_dir, noise_dir, output_dir = map(Path, sys.argv[1:5])
Agent = runpy.run_path(str(script))["Agent"]
torch.set_num_threads(1)

train_levels = (0.00, 0.01, 0.02, 0.04)
test_levels = (0.00, 0.01, 0.02, 0.04, 0.08)
training_seeds = (1, 2, 3)
evaluation_seeds = range(10000, 10030)

models = {}
for train_std in train_levels:
    for seed in training_seeds:
        group_dir = baseline_dir if train_std == 0 else noise_dir / f"noise_{train_std:.2f}"
        checkpoint = group_dir / f"seed_{seed}" / "model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        models[train_std, seed] = checkpoint

def write_csv(filename, rows):
    with (output_dir / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

episode_rows = []
seed_rows = []

env = gym.make("CartPole-v1")
spaces = types.SimpleNamespace(
    single_observation_space=env.observation_space,
    single_action_space=env.action_space,
)

try:
    with torch.inference_mode():
        for (train_std, seed), checkpoint in models.items():
            agent = Agent(spaces)
            agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            agent.eval()

            for test_std in test_levels:
                returns = []
                for evaluation_seed in evaluation_seeds:
                    obs, _ = env.reset(seed=evaluation_seed)
                    rng = np.random.default_rng(
                        np.random.SeedSequence([evaluation_seed, 2027])
                    )
                    episode_return = 0.0

                    while True:
                        noisy_obs = obs.copy()
                        if test_std > 0:
                            noisy_obs[2] += rng.normal(0.0, test_std)

                        x = torch.as_tensor(noisy_obs, dtype=torch.float32).unsqueeze(0)
                        action = int(agent.actor(x).argmax(dim=-1).item())
                        obs, reward, terminated, truncated, _ = env.step(action)
                        episode_return += float(reward)

                        if terminated or truncated:
                            break

                    returns.append(episode_return)
                    episode_rows.append({
                        "train_noise_std_rad": train_std,
                        "training_seed": seed,
                        "test_noise_std_rad": test_std,
                        "evaluation_seed": evaluation_seed,
                        "episode_return": episode_return,
                    })

                mean_return = statistics.mean(returns)
                seed_rows.append({
                    "train_noise_std_rad": train_std,
                    "training_seed": seed,
                    "test_noise_std_rad": test_std,
                    "mean_return": mean_return,
                })
                print(
                    f"Train noise {train_std:.2f} | Seed {seed} | "
                    f"Test noise {test_std:.2f} | Mean return {mean_return:.2f}",
                    flush=True,
                )
finally:
    env.close()

assert len(episode_rows) == 1800
write_csv("episode_returns.csv", episode_rows)
write_csv("seed_means.csv", seed_rows)

summary = []
fig, ax = plt.subplots(figsize=(7, 4.5))

for train_std in train_levels:
    means, sds = [], []
    for test_std in test_levels:
        values = [
            row["mean_return"] for row in seed_rows
            if row["train_noise_std_rad"] == train_std
            and row["test_noise_std_rad"] == test_std
        ]
        mean_return = statistics.mean(values)
        sd_return = statistics.stdev(values)
        means.append(mean_return)
        sds.append(sd_return)
        summary.append({
            "train_noise_std_rad": train_std,
            "test_noise_std_rad": test_std,
            "mean_return": mean_return,
            "sd_across_training_seeds": sd_return,
            "n_training_seeds": len(values),
        })

    ax.errorbar(
        test_levels, means, yerr=sds, marker="o", capsize=4,
        label=f"Training noise: {train_std:.2f} rad",
    )

write_csv("summary.csv", summary)
ax.set(
    xlabel="Test pole-angle noise SD (rad)",
    ylabel="Mean episode return",
    xticks=test_levels,
)
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(output_dir / "robustness.png", dpi=300)
fig.savefig(output_dir / "robustness.pdf")
plt.close(fig)
