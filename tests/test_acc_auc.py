from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from hcsm_core import evaluation, interventions as intervention


@pytest.mark.parametrize("empty_correct, expected", [(True, 1.0), (False, 0.95)])
def test_acc_auc_includes_empty_baseline(empty_correct, expected):

    class Predictor(torch.nn.Module):
        def forward(self, graph):
            if graph.num_edges == 0 and not empty_correct:
                return torch.tensor([[0.0, 1.0]])
            return torch.tensor([[1.0, 0.0]])

    graph = Data(x=torch.ones(2, 1), edge_index=torch.tensor([[0, 1], [1, 0]]))
    trainer = SimpleNamespace(
        explain_with_trace=lambda graph: (SimpleNamespace(steps=[]), frozenset())
    )
    target = intervention.TargetIntervention(Predictor(), torch.zeros(1), torch.device("cpu"))
    # Even callers using the old 10% through 100% grid need the zero endpoint.
    metrics = evaluation.faithfulness_at_ratios(
        [graph], trainer, target, [i / 10 for i in range(1, 11)]
    )
    assert list(metrics["accuracy"]) == [i / 10 for i in range(11)]
    assert metrics["accuracy"][0.0] == float(empty_correct)
    assert metrics["accuracy"][0.1] == 1.0
    assert metrics["auc"] == pytest.approx(expected)
