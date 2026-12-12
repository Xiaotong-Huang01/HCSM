import torch
from torch import nn

from .config import PPOConfig
from .networks import ActorCritic
from .rollout import RolloutBuffer


class PPO:
    def __init__(self, actor_critic: ActorCritic, config: PPOConfig):
        self.actor_critic = actor_critic
        self.config = config
        policy_parameters = (
            list(actor_critic.encoder.parameters())
            + list(actor_critic.policy.parameters())
        )
        self.policy_optimizer = torch.optim.Adam(
            policy_parameters,
            lr=config.policy_lr,
        )
        self.value_optimizer = torch.optim.Adam(
            actor_critic.value.parameters(),
            lr=config.value_lr,
        )

    def compute_gae(self, buffer: RolloutBuffer) -> None:
        advantage = buffer.steps[0].reward.new_zeros(())
        for step in reversed(buffer.steps):
            continuation = 1.0 - float(step.done)
            delta = (
                step.reward
                + self.config.gamma * continuation * step.next_value
                - step.old_value
            )
            advantage = (
                delta
                + self.config.gamma
                * self.config.gae_lambda
                * continuation
                * advantage
            )
            step.advantage = advantage
            step.value_target = advantage + step.old_value
        advantages = torch.stack([step.advantage for step in buffer.steps])
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )
        for step, normalized in zip(buffer.steps, advantages):
            step.advantage = normalized

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        if not buffer.steps:
            return {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        self.compute_gae(buffer)
        totals = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        for _ in range(self.config.epochs):
            for start in range(0, len(buffer.steps), self.config.batch_size):
                batch = buffer.steps[start : start + self.config.batch_size]
                policy_losses = []
                value_losses = []
                entropies = []
                for step in batch:
                    distribution, value = self.actor_critic.distribution_and_value(
                        step.graph,
                        step.selected,
                        step.actions,
                    )
                    action = torch.tensor(
                        step.action_index,
                        device=value.device,
                    )
                    log_prob = distribution.log_prob(action)
                    ratio = (log_prob - step.old_log_prob).exp()
                    clipped = ratio.clamp(
                        1.0 - self.config.clip_ratio,
                        1.0 + self.config.clip_ratio,
                    )
                    policy_losses.append(
                        -torch.minimum(
                            ratio * step.advantage,
                            clipped * step.advantage,
                        )
                    )
                    value_losses.append(
                        nn.functional.mse_loss(value, step.value_target)
                    )
                    entropies.append(distribution.entropy())
                policy_loss = torch.stack(policy_losses).mean()
                value_loss = torch.stack(value_losses).mean()
                entropy = torch.stack(entropies).mean()
                self.policy_optimizer.zero_grad()
                self.value_optimizer.zero_grad()
                total = (
                    policy_loss
                    + self.config.value_weight * value_loss
                    - self.config.entropy_weight * entropy
                )
                total.backward()
                self.policy_optimizer.step()
                self.value_optimizer.step()
                totals["policy"] += float(policy_loss.detach())
                totals["value"] += float(value_loss.detach())
                totals["entropy"] += float(entropy.detach())
        return totals
