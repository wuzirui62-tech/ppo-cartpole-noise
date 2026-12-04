PPO on CartPole-v1: pole-angle observation noise
Run ID: 20261121_191809_887209
CleanRL commit: fe8d8a03c41a7ef5b523e2e354bd01c363e786bb
Python version: 3.13.18

Reproduction: open the companion CW.ipynb in a fresh Colab session
and run Steps 1 through 6 in order.

Training: 4 observation-noise levels, 3 training seeds per level,
and 500224 environment steps per training seed.
Evaluation: greedy actor, 5 test noise levels, and 30 episodes
per model per test level. Test seeds 10000-10029 are shared.
Error bars: sample SD of the three training-seed means.

episode_returns.csv: all 1800 evaluation episodes
seed_means.csv: mean return per model and test noise level
summary.csv: results aggregated across training seeds
robustness.pdf and robustness.png: report figure
