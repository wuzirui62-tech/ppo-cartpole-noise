"""Usage: python evaluate_noise_transfer.py ORIGINAL_RESULTS.zip OUTPUT_DIR"""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

LEVELS = (0, .08, .12, .20, .30, .45)
TRAIN = (0, .01, .02, .04)
SEEDS = range(1, 4)
EPISODES = range(20000, 20060)


def evaluate(path, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = gym.make("CartPole-v1")
    rows = []
    with ZipFile(path) as archive, torch.inference_mode():
        for train in TRAIN:
            for seed in SEEDS:
                group = "baseline" if train == 0 else f"noise_training/noise_{train:.2f}"
                state = torch.load(io.BytesIO(archive.read(f"{group}/seed_{seed}/model.pt")),
                                   map_location="cpu", weights_only=True)
                # Same actor as the archived CleanRL PPO script, evaluated by argmax.
                params = [(state[f"actor.{i}.weight"].numpy().T, state[f"actor.{i}.bias"].numpy())
                          for i in (0, 2, 4)]
                for mode in ("iid", "constant_bias"):
                    for level in LEVELS:
                        for episode in EPISODES:
                            obs, _ = env.reset(seed=episode)
                            rng = np.random.default_rng(np.random.SeedSequence([episode, 2027]))
                            bias = rng.normal() if mode == "constant_bias" else None
                            total = 0.
                            for _ in range(500):
                                x = obs.copy()
                                x[2] += level * (rng.normal() if bias is None else bias)
                                for w, b in params[:2]:
                                    x = np.tanh(x @ w + b)
                                w, b = params[2]
                                obs, reward, ended, capped, _ = env.step(int(np.argmax(x @ w + b)))
                                total += reward
                                if ended or capped:
                                    break
                            rows.append((train, seed, mode, level, episode, total, ended))
                print(f"Complete: training noise {train:.2f}, seed {seed}", flush=True)
    env.close()
    df = pd.DataFrame(rows, columns=["train_sd", "train_seed", "mode", "test_sd",
                                     "episode_seed", "episode_return", "terminated"])
    assert len(df) == 8640 and not df.duplicated(list(df.columns[:5])).any()
    df.to_csv(out / "episodes.csv", index=False)
    keys = ["train_sd", "train_seed", "mode", "test_sd"]
    seed = df.groupby(keys, as_index=False).agg(
        mean_return=("episode_return", "mean"), failure_rate=("terminated", "mean"))
    seed.to_csv(out / "seed_means.csv", index=False)
    summary = seed.groupby(["train_sd", "mode", "test_sd"], as_index=False).agg(
        mean_return=("mean_return", "mean"), sd_across_seeds=("mean_return", "std"),
        failure_rate=("failure_rate", "mean"))
    summary.to_csv(out / "summary.csv", index=False)
    auc = []
    for (train, s, mode), g in seed.groupby(keys[:3]):
        g = g.sort_values("test_sd")
        auc.append((train, s, mode, np.trapezoid(g.mean_return, g.test_sd) / max(LEVELS)))
    a = pd.DataFrame(auc, columns=keys[:3]+["normalised_auc"])
    a["delta_vs_baseline"] = a.normalised_auc - a.join(
        a[a.train_sd.eq(0)].set_index(["train_seed", "mode"]).normalised_auc.rename("base"),
        on=["train_seed", "mode"]).base
    a.to_csv(out / "paired_auc.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), sharey=True, layout="constrained")
    for ax, (mode, label) in zip(axes, [("iid", "Independent noise"), ("constant_bias", "Persistent bias")]):
        for train, g in summary[summary["mode"].eq(mode)].groupby("train_sd"):
            ax.errorbar(g.test_sd, g.mean_return, yerr=g.sd_across_seeds, marker="o",
                        capsize=2, label=f"{train:.2f}")
        ax.set(title=label, xlabel="Test noise SD (rad)", ylim=(0, 525))
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Mean episode return")
    axes[1].legend(title="Train SD (rad)", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"noise_transfer.{ext}", dpi=300)
    plt.close(fig)
    (out / "provenance.txt").write_text(
        f"Input SHA256: {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
        f"Gymnasium {gym.__version__}; NumPy {np.__version__}; PyTorch {torch.__version__}\n"
        "60 common evaluation seeds (20000-20059). Persistent bias is drawn once per "
        "episode; independent noise is drawn each step. Both have marginal SD sigma "
        "across the corresponding draws. Error bars: sample SD across 3 training seeds. "
        "Normalised AUC: trapezoidal integral divided by 0.45 rad, in return units. "
        "This is a follow-up to the original exploratory evaluation.\n")
    print(a.groupby(["mode","train_sd"])[["normalised_auc","delta_vs_baseline"]].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.archive, args.out)
