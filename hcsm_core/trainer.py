from .config import HCSMConfig
from .networks import ActorCritic
from .ppo import PPO
from .rollout import adaptive_rollout


class HCSMTrainer:
    def __init__(
        self,
        actor_critic: ActorCritic,
        intervene,
        config: HCSMConfig,
    ):
        self.actor_critic = actor_critic
        self.intervene = intervene
        self.config = config
        self.ppo = PPO(actor_critic, config.ppo)

    def train_step(self, graph) -> tuple[dict[str, float], frozenset[int]]:
        buffer, explanation = adaptive_rollout(
            graph,
            self.actor_critic,
            self.intervene,
            self.config.search,
            self.config.reward,
            training=True,
        )
        metrics = self.ppo.update(buffer)
        return metrics, explanation

    def explain(self, graph) -> frozenset[int]:
        _, explanation = self.explain_with_trace(graph)
        return explanation

    def explain_with_trace(self, graph):
        buffer, explanation = adaptive_rollout(
            graph,
            self.actor_critic,
            self.intervene,
            self.config.search,
            self.config.reward,
            training=False,
        )
        return buffer, explanation
