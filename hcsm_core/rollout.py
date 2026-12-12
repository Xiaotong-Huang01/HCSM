from dataclasses import dataclass, field

import torch
from torch import Tensor

from .causal import CausalValue, NodeSet
from .config import RewardConfig, SearchConfig
from .networks import ActorCritic
from .structures import frontier, probe_pairs, structure_actions, to_networkx


@dataclass
class RolloutStep:
    graph: object
    selected: NodeSet
    actions: list[NodeSet]
    action_index: int
    action_reward: Tensor
    reward: Tensor
    done: bool
    old_log_prob: Tensor
    old_value: Tensor
    next_value: Tensor
    advantage: Tensor | None = None
    value_target: Tensor | None = None


@dataclass
class RolloutBuffer:
    steps: list[RolloutStep] = field(default_factory=list)

    def append(self, step: RolloutStep) -> None:
        self.steps.append(step)


def initial_actions(causal: CausalValue) -> list[NodeSet]:
    empty = frozenset()
    scored = [(node, causal.ice(node, empty)) for node in causal.nodes]
    positive = [frozenset({node}) for node, score in scored if float(score) > 0]
    if positive:
        return positive
    best_node = max(scored, key=lambda item: float(item[1]))[0]
    return [frozenset({best_node})]


def reward_terms(
    causal: CausalValue,
    selected: NodeSet,
    action: NodeSet,
    config: RewardConfig,
) -> tuple[Tensor, Tensor]:
    next_selected = selected | action
    gain = causal.value(next_selected) - causal.value(selected)
    action_reward = gain + config.synergy_weight * causal.synergy(action, selected)
    if causal.label(next_selected) == causal.original_label:
        state_reward = gain.new_tensor(config.fidelity_reward)
    else:
        state_reward = gain.new_tensor(-config.fidelity_penalty)
    total = state_reward + config.action_weight * action_reward
    return action_reward, total


def adaptive_rollout(
    graph,
    actor_critic: ActorCritic,
    intervene,
    search: SearchConfig,
    rewards: RewardConfig,
    training: bool,
) -> tuple[RolloutBuffer, NodeSet]:
    topology = to_networkx(graph)
    causal = CausalValue(graph, intervene)
    selected: NodeSet = frozenset()
    actions = initial_actions(causal)
    buffer = RolloutBuffer()
    for step_index in range(search.max_steps):
        if step_index > 0:
            boundary = frontier(topology, selected)
            pairs = probe_pairs(
                topology,
                selected,
                boundary,
                search.probe_budget,
            )
            score = causal.probe_score(pairs, selected)
            actions = [frozenset({node}) for node in sorted(boundary)]
            if score >= search.switch_threshold:
                actions += structure_actions(
                    topology,
                    selected,
                    boundary,
                    search.max_ring_size,
                    search.candidate_cap,
                )
        if not actions:
            break
        distribution, state_value = actor_critic.distribution_and_value(
            graph,
            selected,
            actions,
        )
        action_index = (
            int(distribution.sample())
            if training
            else int(distribution.probs.argmax())
        )
        action = actions[action_index]
        next_selected = selected | action
        action_reward, step_reward = reward_terms(
            causal,
            selected,
            action,
            rewards,
        )
        next_boundary = frontier(topology, next_selected)
        done = step_index == search.max_steps - 1 or not next_boundary
        if done:
            next_value = state_value.new_zeros(())
        else:
            next_actions = [frozenset({node}) for node in sorted(next_boundary)]
            _, next_value = actor_critic.distribution_and_value(
                graph,
                next_selected,
                next_actions,
            )
        buffer.append(
            RolloutStep(
                graph=graph,
                selected=selected,
                actions=actions,
                action_index=action_index,
                action_reward=action_reward.detach(),
                reward=step_reward.detach(),
                done=done,
                old_log_prob=distribution.log_prob(
                    torch.tensor(action_index, device=state_value.device)
                ).detach(),
                old_value=state_value.detach(),
                next_value=next_value.detach(),
            )
        )
        selected = next_selected
        if done:
            break
    return buffer, selected
