import torch
from torch_geometric.data import Data

from hcsm_core.causal import CausalValue
from hcsm_core.config import HCSMConfig
from hcsm_core.interventions import TargetIntervention
from hcsm_core.models import GINClassifier
from hcsm_core.networks import ActorCritic
from hcsm_core.trainer import HCSMTrainer


def test_pair_synergy_matches_block_and_empty_probe():
    graph = Data(x=torch.ones(2, 1))

    def intervene(graph, nodes):
        return torch.tensor([float(len(nodes) == 2), 0.0])

    score = CausalValue(graph, intervene)
    empty = frozenset()
    assert score.probe_score([], empty) == 0.0
    assert score.synergy(frozenset({0}), empty).item() == 0.0
    pair = score.pair_synergy(0, 1, empty)
    assert pair.item() > 0.0
    torch.testing.assert_close(score.synergy(frozenset({0, 1}), empty), pair)


def test_integer_node_features_in_training_and_inference():
    torch.manual_seed(0)
    graph = Data(
        x=torch.tensor([[1, 2], [2, 1], [1, 1]], dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]]),
    )
    cfg = HCSMConfig(device="cpu")
    cfg.target.hidden_dim = 8
    cfg.ppo.epochs = 1
    model = GINClassifier(2, 2, cfg.target).eval()
    target = TargetIntervention(model, torch.zeros(2), torch.device("cpu"))
    policy = ActorCritic(2, cfg.target.hidden_dim)
    trainer = HCSMTrainer(policy, target, cfg)
    metrics, selected = trainer.train_step(graph)
    assert selected and all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert trainer.explain(graph) <= frozenset(range(graph.num_nodes))
