import math

from .causal import CausalValue, NodeSet
from .rollout import RolloutBuffer


Edge = tuple[int, int]


def canonical_edges(graph) -> list[Edge]:
    return sorted(
        {
            tuple(sorted((int(source), int(target))))
            for source, target in graph.edge_index.t().tolist()
            if source != target
        }
    )


def induced_edges(edges: list[Edge], nodes: NodeSet) -> set[Edge]:
    return {
        edge
        for edge in edges
        if edge[0] in nodes and edge[1] in nodes
    }


def trajectory_edge_scores(
    graph,
    buffer: RolloutBuffer,
    explanation: NodeSet,
    causal: CausalValue,
) -> dict[Edge, float]:
    edges = canonical_edges(graph)
    scores: dict[Edge, float] = {}
    for step in buffer.steps:
        action = step.actions[step.action_index]
        next_selected = step.selected | action
        before = induced_edges(edges, step.selected)
        after = induced_edges(edges, next_selected)
        introduced = sorted(after - before)
        if introduced:
            share = float(step.action_reward) / len(introduced)
            scores.update({edge: share for edge in introduced})
    reached = induced_edges(edges, explanation)
    terminal_value = causal.value(explanation)
    for edge in edges:
        if edge in reached:
            continue
        extended = explanation | frozenset(edge)
        scores[edge] = float(causal.value(extended) - terminal_value)
    return scores


def ranked_edges(scores: dict[Edge, float]) -> list[Edge]:
    return sorted(scores, key=lambda edge: (-scores[edge], edge))


def normalized_edge_scores(scores: dict[Edge, float]) -> dict[Edge, float]:
    ranked = ranked_edges(scores)
    denominator = max(len(ranked) - 1, 1)
    return {
        edge: 1.0 - index / denominator
        for index, edge in enumerate(ranked)
    }


def top_edges(scores: dict[Edge, float], ratio: float) -> set[Edge]:
    ranked = ranked_edges(scores)
    count = min(len(ranked), max(0, math.ceil(ratio * len(ranked))))
    return set(ranked[:count])
