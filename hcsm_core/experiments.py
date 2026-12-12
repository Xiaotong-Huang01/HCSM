import json
from pathlib import Path

from .checkpoints import load_checkpoint, save_checkpoint
from .config import HCSMConfig
from .data import build_dataloaders, single_graph_loader
from .evaluation import faithfulness_at_ratios
from .interventions import TargetIntervention
from .models import build_target_model
from .networks import ActorCritic
from .randomness import resolve_device, seed_everything
from .target_training import evaluate_target, train_target
from .trainer import HCSMTrainer


def save_json(path: str, value) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare(config: HCSMConfig):
    seed_everything(config.seed)
    device = resolve_device(config.device)
    data = build_dataloaders(config.dataset)
    target = build_target_model(
        config.dataset.name,
        data.input_dim,
        data.num_classes,
        config.target,
    ).to(device)
    return data, target, device


def train_target_stage(config: HCSMConfig):
    data, target, device = prepare(config)
    history, optimizer = train_target(
        target,
        data.train_loader,
        data.validation_loader,
        config.target,
        device,
    )
    test_metrics = evaluate_target(target, data.test_loader, device)
    save_checkpoint(
        config.target_checkpoint,
        target,
        config,
        optimizer,
        {"test": test_metrics},
    )
    save_json(
        str(Path(config.target_checkpoint).with_suffix(".history.json")),
        history,
    )
    return test_metrics


def load_target_stage(config: HCSMConfig):
    data, target, device = prepare(config)
    load_checkpoint(config.target_checkpoint, target, device)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    intervention = TargetIntervention(
        target,
        data.feature_baseline,
        device,
    )
    return data, target, intervention, device


def train_explainer_stage(config: HCSMConfig):
    data, target, intervention, device = load_target_stage(config)
    actor_critic = ActorCritic(
        data.input_dim,
        config.target.hidden_dim,
        config.target.layers,
    ).to(device)
    trainer = HCSMTrainer(actor_critic, intervention, config)
    loader = single_graph_loader(
        data.train,
        True,
        config.dataset,
    )
    iterator = iter(loader)
    history = []
    for iteration in range(config.explainer_iterations):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        graph = batch.to_data_list()[0].to(device)
        metrics, explanation = trainer.train_step(graph)
        history.append(
            {
                "iteration": iteration + 1,
                **metrics,
                "explanation_size": len(explanation),
            }
        )
    save_checkpoint(
        config.explainer_checkpoint,
        actor_critic,
        config,
        metadata={"iterations": config.explainer_iterations},
    )
    save_json(
        str(Path(config.explainer_checkpoint).with_suffix(".history.json")),
        history,
    )
    return history[-1] if history else {}


def load_explainer_stage(config: HCSMConfig):
    data, target, intervention, device = load_target_stage(config)
    actor_critic = ActorCritic(
        data.input_dim,
        config.target.hidden_dim,
        config.target.layers,
    ).to(device)
    load_checkpoint(config.explainer_checkpoint, actor_critic, device)
    actor_critic.eval()
    trainer = HCSMTrainer(actor_critic, intervention, config)
    return data, trainer, intervention, device


def evaluate_stage(config: HCSMConfig):
    data, trainer, intervention, device = load_explainer_stage(config)
    loader = single_graph_loader(
        data.test,
        False,
        config.dataset,
    )
    graphs = [
        batch.to_data_list()[0].to(device)
        for batch in loader
    ]
    ratios = [index / 10 for index in range(11)]
    metrics = faithfulness_at_ratios(
        graphs,
        trainer,
        intervention,
        ratios,
    )
    save_json(
        str(Path(config.explainer_checkpoint).with_suffix(".metrics.json")),
        metrics,
    )
    return metrics
