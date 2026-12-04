
import csv
import sys
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
window = int(sys.argv[2])
fig, ax = plt.subplots(figsize=(7, 4))

for seed in map(int, sys.argv[3:]):
    recent = deque(maxlen=window)
    steps, means = [], []
    path = out / f"seed_{seed}" / "training_returns.csv"
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            recent.append(float(row["episode_return"]))
            if len(recent) == window:
                steps.append(int(row["global_step"]))
                means.append(sum(recent) / window)
    ax.plot(steps, means, label=f"Seed {seed}", linewidth=1.4)

ax.set(
    title="CleanRL PPO baseline on CartPole-v1",
    xlabel="Environment steps",
    ylabel=f"Training return ({window}-episode moving average)",
)
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(out / f"clean_baseline_learning_curves.{ext}", dpi=300)
