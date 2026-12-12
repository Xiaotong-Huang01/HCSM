import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import HCSMConfig, config_from_dict
from .experiments import (
    evaluate_stage,
    train_explainer_stage,
    train_target_stage,
)


def load_config(path: str | None) -> HCSMConfig:
    if path is None:
        return HCSMConfig()
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    return config_from_dict(values)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(prog="hcsm-core")
    value.add_argument(
        "command",
        choices=["train-target", "train-explainer", "evaluate", "config"],
    )
    value.add_argument("--config")
    value.add_argument("--dataset")
    value.add_argument("--device")
    value.add_argument("--seed", type=int)
    value.add_argument("--iterations", type=int)
    return value


def main() -> None:
    arguments = parser().parse_args()
    config = load_config(arguments.config)
    if arguments.dataset is not None:
        config.dataset.name = arguments.dataset
    if arguments.device is not None:
        config.device = arguments.device
    if arguments.seed is not None:
        config.seed = arguments.seed
    if arguments.iterations is not None:
        config.explainer_iterations = arguments.iterations
    if arguments.command == "train-target":
        result = train_target_stage(config)
    elif arguments.command == "train-explainer":
        result = train_explainer_stage(config)
    elif arguments.command == "evaluate":
        result = evaluate_stage(config)
    else:
        result = asdict(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
