from collections.abc import Callable

import torch
from torch import Tensor


NodeSet = frozenset[int]


class CausalValue:
    def __init__(
        self,
        graph,
        intervene: Callable[[object, NodeSet], Tensor],
        eps: float = 1e-6,
    ):
        self.graph = graph
        self.intervene = intervene
        self.eps = eps
        self.nodes = frozenset(range(graph.num_nodes))
        self.cache: dict[NodeSet, tuple[Tensor, Tensor]] = {}
        self.full_probs = self._probabilities(self.nodes).detach()
        self.original_label = int(self.full_probs.argmax())

    def _probabilities(self, selected: NodeSet) -> Tensor:
        logits = self.intervene(self.graph, selected)
        probs = logits.softmax(dim=-1).clamp_min(self.eps)
        return probs / probs.sum(dim=-1, keepdim=True)

    def distribution(self, selected: NodeSet) -> Tensor:
        if selected not in self.cache:
            probs = self._probabilities(selected)
            value = (self.full_probs * probs.log()).sum()
            self.cache[selected] = probs, value
        return self.cache[selected][0]

    def value(self, selected: NodeSet) -> Tensor:
        self.distribution(selected)
        return self.cache[selected][1]

    def label(self, selected: NodeSet) -> int:
        return int(self.distribution(selected).argmax())

    def ice(self, node: int, context: NodeSet) -> Tensor:
        return self.value(context | {node}) - self.value(context)

    def synergy(self, block: NodeSet, context: NodeSet) -> Tensor:
        if len(block) < 2:
            return self.value(context).new_zeros(())
        total_gain = self.value(context | block) - self.value(context)
        first_order = torch.stack(
            [self.ice(node, context) for node in block]
        ).sum()
        return total_gain - first_order

    def pair_synergy(self, a: int, b: int, context: NodeSet) -> Tensor:
        pair = frozenset({a, b})
        return (
            self.value(context | pair)
            - self.value(context | {a})
            - self.value(context | {b})
            + self.value(context)
        )

    def probe_score(
        self,
        pairs: list[tuple[int, int]],
        context: NodeSet,
    ) -> float:
        if not pairs:
            return 0.0
        scores = []
        for a, b in pairs:
            denominator = self.ice(a, context).abs() + self.ice(b, context).abs()
            score = self.pair_synergy(a, b, context) / (denominator + self.eps)
            scores.append(score.clamp(0.0, 1.0))
        return float(torch.stack(scores).max())
