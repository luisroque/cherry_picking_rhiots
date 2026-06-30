# Towards a Theory of Cherry-Picking in Experimental ML

## Overview

This repository contains the code and datasets used for the experiments in the paper "Towards a Theory of Cherry-Picking in Experimental ML: How to Choose the Datasets to Make Your Algorithm Shine." The paper investigates the impact of dataset selection bias, particularly the practice of cherry-picking datasets, on the evaluation and ranking of time series forecasting models. We demonstrate how selectively choosing datasets can significantly skew the perceived performance of models, potentially leading to misleading conclusions.


## Key Contributions

### 1. Cherry-Picking Framework

We propose a systematic framework to assess the impact of cherry-picking in time series forecasting evaluations. The framework involves:
- **Dataset Selection**: We compile a diverse set of benchmark datasets to represent different forecasting challenges.
- **Model Evaluation**: Models are evaluated across various dataset subsets to observe how rankings change with different dataset selections.
- **Ranking Analysis**: We track model rankings based on SMAPE (Symmetric Mean Absolute Percentage Error) and demonstrate how cherry-picking can inflate the perceived performance of certain models.

### 2. Empirical Findings

- **Impact of Cherry-Picking**: Our experiments show that cherry-picking specific datasets can lead to significant biases in model rankings. For instance, with only 4 carefully selected datasets, 54% of the models could be reported as the best performer in our setup, and 85% could be presented within the top 3.
  
- **Robustness of Models**: NHITS consistently emerged as the most robust model across various scenarios. However, we also observed that even the best-performing models exhibited considerable variability when applied to their ideal use cases.

## Repository Structure
 
- `codebase/`: Contains the core code for data loading, feature engineering, and model evaluation.
  - `evaluation/`: Code for evaluating model performance, generating plots, and assessing the impact of cherry-picking.
  - `features/`: Code for feature extraction and processing.
  - `load_data/`: Scripts for loading and preparing the benchmark datasets.

- `experiments/`: Contains scripts for running the experiments.
  - `analysis/`: Scripts for analyzing experimental results, including rank distribution and cherry-picking effects.
  - `run/`: Scripts for executing the experiments, including both classical and deep learning forecasting models.
    - `7_run_neural_conditions.py`: Runs the deep-learning models on the **base / control / augmented** conditions (see below).

- `requirements.txt`: Lists the Python packages required to run the code in this repository.

## Base / Control / Augmented robustness experiment

To separate the effect of *data augmentation* from the effect of merely *adding
data volume*, each dataset/group is evaluated under three size-matched conditions:

- **base** — the original panel, unchanged (native series count and lengths).
- **control** — base **plus** `k` real series bootstrap-sampled (with
  replacement) from the originals. Adds volume but no new signal.
- **augmented** — base **plus** `k` series sampled from the transformed pool
  (`jitter`, `scaling`, `magnitude_warp`, `time_warp` × versions; see
  `5_transform_dataset.py`).

The number of appended series `k` follows a schedule on the original series
count `N` (`codebase/load_data/conditions.py`):

| series `N` | appended `k` | augmented/control share of total |
| --- | --- | --- |
| `N < 5000` | `N` (double) | 50% |
| `N ≥ 5000` | `round(0.25·N)` | 20% |

All sampling is seeded and deterministic; appended series get fresh
`unique_id`s and the originals are never modified. Each condition is
cross-validated (last window, `test_size = h`) with the six `Auto*` models tuned
at `num_samples = 20` HPO trials (`codebase/modeling/neural.py`), and per-series
forecasts versus the test window are written to one CSV per
`(dataset, group, condition)`.

Run from the repository root with the root on `PYTHONPATH`:

```bash
# full run (all datasets/groups, 20 HPO samples per model)
PYTHONPATH=. python experiments/run/7_run_neural_conditions.py

# fast check: build the conditions and print sizes without training
PYTHONPATH=. python experiments/run/7_run_neural_conditions.py --datasets M3 --dry-run
```
