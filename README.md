# HCSM-Explainer

Official repository for our paper **HCSM-Explainer: Explaining Graph Neural Networks via High-Order Causality-Guided Reinforcement Learning**.

## How it works

HCSM-Explainer searches for a connected subgraph that preserves a graph neural network's prediction. It measures how much a group of nodes contributes beyond the sum of their individual effects. When a pairwise probe detects strong synergy at the boundary of the current subgraph, the policy can add a group of nodes in one step or continue adding individual nodes.

## Code

This release covers target model training, explainer training, and faithfulness evaluation with ACC-AUC.

- [Target model training](hcsm_core/target_training.py) fits the graph classifier before the explainer learns its policy.
- [Causal scoring](hcsm_core/causal.py) computes individual effects, group synergy, and pairwise probe scores.
- [Structure proposals](hcsm_core/structures.py) generate candidate actions from cycles, cliques, and 2-cores.
- [Policy rollouts](hcsm_core/rollout.py) record the actions and rewards used to train the policy with [PPO](hcsm_core/ppo.py).
- [Edge ranking](hcsm_core/ranking.py) converts each trajectory into edge scores. [Evaluation](hcsm_core/evaluation.py) computes ACC-AUC by integrating prediction agreement over edge retention ratios from 0 to 1.

The code uses Python 3.10 or later. See [requirements.txt](requirements.txt) for dependencies.

## Questions and issues

For questions about the paper, implementation, or experimental settings, please [open a GitHub issue](https://github.com/Xiaotong-Huang01/HCSM-Explainer/issues/new). When reporting a bug, please include the dataset, software versions, and a minimal example or error message.
