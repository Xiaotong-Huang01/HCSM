import numpy as np

try:
    from numpy import trapezoid
except ImportError:  # NumPy 1.x
    from numpy import trapz as trapezoid

from .causal import CausalValue
from .ranking import top_edges, trajectory_edge_scores


def explain_and_score(graph, trainer, intervention):
    buffer, explanation = trainer.explain_with_trace(graph)
    causal = CausalValue(graph, intervention)
    scores = trajectory_edge_scores(
        graph,
        buffer,
        explanation,
        causal,
    )
    return explanation, scores, causal.original_label


def faithfulness_at_ratios(
    graphs,
    trainer,
    intervention,
    ratios,
):
    """Integrate ACC over [0, 1], evaluating the empty-edge baseline at zero."""
    ratios = sorted({0.0, 1.0, *ratios})
    if not all(0.0 <= ratio <= 1.0 for ratio in ratios):
        raise ValueError("Edge retention ratios must lie in [0, 1]")
    correct = {ratio: 0 for ratio in ratios}
    total = 0
    for graph in graphs:
        graph = graph.to(intervention.device)
        _, scores, original_label = explain_and_score(
            graph,
            trainer,
            intervention,
        )
        for ratio in ratios:
            selected = top_edges(scores, ratio)
            prediction = int(
                intervention.on_edges(graph, selected).argmax()
            )
            correct[ratio] += int(prediction == original_label)
        total += 1
    accuracy = {
        ratio: correct[ratio] / max(total, 1)
        for ratio in ratios
    }
    auc = float(trapezoid([accuracy[ratio] for ratio in ratios], ratios))
    return {"accuracy": accuracy, "auc": auc}


def plausibility_at_ratio(
    graphs,
    trainer,
    intervention,
    ratio: float,
    ground_truth,
):
    precision = []
    recall = []
    for index, graph in enumerate(graphs):
        motif = ground_truth(index, graph)
        if not motif:
            continue
        graph = graph.to(intervention.device)
        _, scores, _ = explain_and_score(graph, trainer, intervention)
        selected = top_edges(scores, ratio)
        overlap = selected & motif
        precision.append(len(overlap) / max(len(selected), 1))
        recall.append(len(overlap) / len(motif))
    return {
        "precision": float(np.mean(precision)) if precision else 0.0,
        "recall": float(np.mean(recall)) if recall else 0.0,
    }
