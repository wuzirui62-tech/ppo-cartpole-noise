CartPole-v1 PPO: transfer across sensor-noise patterns

Input: PPO_CartPole_20261121_191809_887209(1).zip (the original model archive).
Run:
  python evaluate_noise_transfer.py ORIGINAL_RESULTS.zip results

Dependencies: Gymnasium 1.4.0, NumPy >= 2, PyTorch, pandas and Matplotlib.
The script reads actor weights from the 12 existing checkpoints and uses the
same greedy action selection. It does not retrain or overwrite any model.

Independent Gaussian noise: a new offset on each step.
Persistent Gaussian bias: one offset per episode, held fixed throughout.
Both have the same marginal Gaussian standard deviation at a given level,
but their temporal structure differs. Offsets are added only to the angle
observation passed to the policy.

The two noise patterns share initial-state seeds. Each intensity and policy
uses the same set of 60 evaluation seeds. The 0-rad condition appears under
both labels as a consistency check; those two rows are not independent.
Independent training replicates: three per training condition. Error bars
show sample SD over the three seed means, not a confidence interval.
Paired AUC differences match each noisy model with the clean model of the
same training seed. AUC is divided by the 0.45-rad interval width and is in
episode return units. The episode records are not treated as independent
training replicates. Failure rate is the fraction of episodes for which
Gymnasium reported termination, even if truncation also occurred.
