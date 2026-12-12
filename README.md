# HCSM-Explainer

Core implementation for **HCSM-Explainer: Explaining Graph Neural Networks via High-Order Causality-Guided Reinforcement Learning**.

HCSM-Explainer builds a subgraph that preserves a frozen graph neural network's prediction. It measures how much a group of nodes adds beyond their individual contributions. A pairwise probe guides the policy in choosing between individual nodes and larger connected structures.

## Setup

Use Python 3.10 or later. From the repository root, install the dependencies and inspect the default configuration.

```sh
python -m pip install -r requirements.txt
python -m hcsm_core config --device cpu
```

For a GPU, install a PyTorch build compatible with your CUDA environment and use `--device cuda`.

## Train and evaluate

Run the three stages in order. The data loader downloads the selected dataset on first use.

```sh
python -m hcsm_core train-target --dataset Mutagenicity --device cpu --seed 0
python -m hcsm_core train-explainer --dataset Mutagenicity --device cpu --seed 0
python -m hcsm_core evaluate --dataset Mutagenicity --device cpu --seed 0
```

The CLI supports Mutagenicity, BBBP, BACE, and REDDIT-MULTI-5K. It writes checkpoints and metrics under `artifacts/`. The default checkpoint paths are shared across runs. To keep runs separate, pass the same JSON file via `--config` to all three stages and set distinct `target_checkpoint` and `explainer_checkpoint` paths for each dataset and seed.

## Implementation

- [Causal scores](hcsm_core/causal.py) compute individual effects, aggregate synergy, and pairwise probe scores.
- [Structure proposals](hcsm_core/structures.py) generate cycle, clique, and core candidates.
- [Policy rollouts](hcsm_core/rollout.py) choose actions and assign rewards. [PPO](hcsm_core/ppo.py) trains the policy.
- [Edge ranking](hcsm_core/ranking.py) maps trajectories to edge scores. [Evaluation](hcsm_core/evaluation.py) measures prediction agreement over edge retention ratios from 0 to 1 and computes ACC-AUC.

This repository covers the core method and faithfulness evaluation. Datasets, trained weights, baseline implementations, and the separate full-episode plausibility experiments are outside this release.

## Tests

```sh
python -m pip install pytest
python -m pytest -q
```

The tests run on CPU using small in-memory graphs.
