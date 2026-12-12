from copy import deepcopy

import torch
from torch import nn

from .config import TargetConfig


def targets(batch) -> torch.Tensor:
    return batch.y.view(-1).long()


def target_epoch(model, loader, optimizer, device) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    for batch in loader:
        batch = batch.to(device)
        labels = targets(batch)
        logits = model(batch)
        loss = nn.functional.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach()) * labels.numel()
        correct += int((logits.argmax(dim=-1) == labels).sum())
        count += labels.numel()
    return {
        "loss": loss_sum / max(count, 1),
        "accuracy": correct / max(count, 1),
    }


@torch.no_grad()
def evaluate_target(model, loader, device) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    for batch in loader:
        batch = batch.to(device)
        labels = targets(batch)
        logits = model(batch)
        loss = nn.functional.cross_entropy(logits, labels)
        loss_sum += float(loss) * labels.numel()
        correct += int((logits.argmax(dim=-1) == labels).sum())
        count += labels.numel()
    return {
        "loss": loss_sum / max(count, 1),
        "accuracy": correct / max(count, 1),
    }


def train_target(
    model,
    train_loader,
    validation_loader,
    config: TargetConfig,
    device,
):
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state = deepcopy(model.state_dict())
    best_loss = float("inf")
    stale = 0
    history = []
    for epoch in range(config.max_epochs):
        train_metrics = target_epoch(model, train_loader, optimizer, device)
        validation_metrics = evaluate_target(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train": train_metrics,
                "validation": validation_metrics,
            }
        )
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    return history, optimizer
