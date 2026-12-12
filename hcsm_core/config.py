from dataclasses import dataclass, field


@dataclass
class DatasetConfig:
    name: str = "Mutagenicity"
    root: str = "data"
    split_path: str = "artifacts/splits"
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    split_seed: int = 0
    batch_size: int = 32
    num_workers: int = 0


@dataclass
class TargetConfig:
    hidden_dim: int = 64
    layers: int = 3
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    max_epochs: int = 200
    patience: int = 20


@dataclass
class SearchConfig:
    max_steps: int = 10
    switch_threshold: float = 0.5
    probe_budget: int = 3
    max_ring_size: int = 6
    candidate_cap: int = 5


@dataclass
class RewardConfig:
    fidelity_reward: float = 1.0
    fidelity_penalty: float = 0.5
    action_weight: float = 1.0
    synergy_weight: float = 1.0


@dataclass
class PPOConfig:
    policy_lr: float = 1e-3
    value_lr: float = 5e-3
    batch_size: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    epochs: int = 4


@dataclass
class HCSMConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    seed: int = 0
    device: str = "cuda"
    explainer_iterations: int = 1000
    target_checkpoint: str = "artifacts/target.pt"
    explainer_checkpoint: str = "artifacts/explainer.pt"


def config_from_dict(values: dict) -> HCSMConfig:
    return HCSMConfig(
        dataset=DatasetConfig(**values.get("dataset", {})),
        target=TargetConfig(**values.get("target", {})),
        search=SearchConfig(**values.get("search", {})),
        reward=RewardConfig(**values.get("reward", {})),
        ppo=PPOConfig(**values.get("ppo", {})),
        seed=values.get("seed", 0),
        device=values.get("device", "cuda"),
        explainer_iterations=values.get("explainer_iterations", 1000),
        target_checkpoint=values.get(
            "target_checkpoint",
            "artifacts/target.pt",
        ),
        explainer_checkpoint=values.get(
            "explainer_checkpoint",
            "artifacts/explainer.pt",
        ),
    )
