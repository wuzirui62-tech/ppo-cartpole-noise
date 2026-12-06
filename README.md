# PPO robustness to pole-angle observation noise on CartPole-v1

**Author:** Zirui Wu  
**Coursework repository:** [wuzirui62-tech/ppo-cartpole-noise](https://github.com/wuzirui62-tech/ppo-cartpole-noise)

This supplement asks whether PPO policies trained with Gaussian noise in the pole-angle observation perform better at evaluation under (i) independent noise or (ii) a persistent bias sampled once per episode. The simulator state transitions and rewards are not perturbed.

## 1. Sources and contribution

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017), [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).
- Huang et al., *CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms* (2022), [JMLR 23(274)](https://jmlr.org/papers/v23/21-1342.html). This work uses the [CleanRL PPO source at commit fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py); the vendored file is byte-identical in the two original experiment archives. See [licence and attribution](LICENSES.md).
- Gymnasium's [CartPole-v1 documentation](https://gymnasium.farama.org/environments/classic_control/cart_pole/).
- The project contribution is the observation-noise wrapper, the controlled training and evaluation design, and the analysis comparing noise-trained policies with matched clean controls. PPO itself comes from CleanRL.
- The CleanRL documentation archived with the source includes a CartPole-v1 benchmark of 490.04 ± 6.12. That benchmark is a reference for interpreting the clean learning curves. Returns from separate greedy evaluation episodes and smoothed training returns should not be treated as identical statistics.

## 2. Verify the reported results from the CSVs

Extract the ZIP and run the following from the directory containing this README. The raw data are included; no simulator, checkpoint, account or online data download is needed for this step.

```bash
python -m pip install -r requirements.txt
python scripts/rebuild_results.py --out rebuilt
```

The script checks the archived evaluation records, regenerates Figures 3–5 and recomputes the numerical results. Table 1 is based on `rebuilt/extended_paired_auc_summary.csv`, which gives the three seed-paired AUC differences, their mean and their sample standard deviation. The paper rounds the values to one decimal place. The supplement also includes a ready-to-view PDF of the table and its LaTeX source in `figures/`.

The two schematics are supplied as static images. In the paper, Figure 1 shows observation error patterns (`figures/figure_2_noise_patterns.png`), and Figure 2 shows the workflow (`figures/figure_1_experiment_overview.png`). These filenames are retained from the original archive. Rebuilt Figures 3–5 may differ from the archived versions in styling. The additional clean-control CSV describes policies from the main training grid evaluated at 0 rad; it does not use the three separate baseline reproduction runs.

The initial evaluation contains 1,800 episode records and all returns were 500. The extended evaluation contains 8,640 episode records. At 0.02 rad training noise, the paired AUC differences were +56.78 (sample SD 52.52) for constant bias and -12.52 (sample SD 16.36) for independent noise. Each comparison uses three paired training seeds. AUC is the trapezoidal integral of mean return across test noise levels divided by 0.45 rad. The 0-rad case appears under both noise labels and those records should not be interpreted as independent tests.

## 3. Run the experiments from scratch

The command-line entry point uses the archived Python scripts in `src/` and does not require the original Colab notebook. The configurations in `configs/` document all four stages; training arguments are read from the JSON files, and the fixed evaluation levels and seeds are encoded in the archived evaluation scripts. Install the training dependencies in a clean environment that matches the original Colab CPU run. The original training pip freeze is retained as a record, not intended as an installation file.

```bash
python3.13 -m venv .venv-train
.venv-train/bin/python -m pip install -r environment/requirements-training.txt
.venv-train/bin/python scripts/run_experiments.py baseline --work rerun
.venv-train/bin/python scripts/run_experiments.py train --work rerun
.venv-train/bin/python scripts/run_experiments.py initial --work rerun
```

Use a separate compatible CPU environment for the extended evaluation:

```bash
python -m venv .venv-extended
.venv-extended/bin/python -m pip install -r environment/requirements-extended.txt
.venv-extended/bin/python scripts/run_experiments.py extended --work rerun
```

Each stage creates a new directory below `rerun/`. Use a fresh work directory for reruns, or move failed output aside before restarting the same stage. The original PPO script contains the defaults for its learning-rate schedule, discount, GAE, entropy term, clipping, rollout length and other training settings.

| Stage | Protocol | Archived evidence |
|---|---|---|
| Baseline reproduction | Three clean training runs, seeds 1–3, 500,224 environment steps each; 20-episode rolling mean for Figure 3. | `results/raw/baseline/` |
| Main training | Observation noise SDs 0, 0.01, 0.02, 0.04 rad; three seeds per group and 500,224 environment steps per policy. | `results/raw/main/` |
| Initial evaluation | Five test noise SDs: 0, 0.01, 0.02, 0.04, 0.08 rad. Shared evaluation seeds 10000–10029. | `results/raw/initial/` |
| Extended evaluation | Independent noise and persistent bias, each at 0, 0.08, 0.12, 0.20, 0.30, 0.45 rad. Shared evaluation seeds 20000–20059. | `results/raw/extended/` |

The original training logs indicate CPU execution in Google Colab. Final logged throughput implies roughly 2.4–2.5 minutes per separate baseline run and about 3.0–3.1 minutes per main training run, excluding startup and installation. The CPU model and evaluation runtimes were not preserved in the inspected archives. These are estimates from logged steps per second, not separately measured wall-clock durations.

Original checkpoints are omitted. The commands regenerate weights. If the original `PPO_CartPole_20261121_191809_887209.zip` is already available, the extended evaluator can instead use it with `--checkpoint-archive /path/to/original.zip` and a fresh `--work` directory. The source hash is recorded under `provenance/`. Refit policies and different software builds may not give byte-identical outputs; the archived CSVs are the source of the reported figures. The turn that prepared this supplement verified the saved-data analysis and syntax of the relaunch scripts; training and simulation were not rerun here.

## 4. Limitations and acknowledgements

CartPole is a small simulated system. The study used only three training seeds per setting; results do not establish transfer to other tasks or to physical sensors. The initial sweep hit the score ceiling, limiting its usefulness for comparing policies. Differences within the extended sweep should be read alongside the variation across seeds.

I used ChatGPT (OpenAI, https://chatgpt.com/) to help find some of the references, reorganise the report, correct grammatical errors, refine the wording, and translate parts of the text. I also used it to format Table 1 from the archived results and to help assemble the supplementary archive.
