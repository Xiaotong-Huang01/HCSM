from dataclasses import asdict
from pathlib import Path

import torch


def save_checkpoint(
    path: str,
    model,
    config,
    optimizer=None,
    metadata=None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "config": asdict(config),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, destination)


def load_checkpoint(
    path: str,
    model,
    device,
    optimizer=None,
):
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
