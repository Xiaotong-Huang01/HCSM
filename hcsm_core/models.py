import torch
from torch import Tensor, nn
from torch_geometric.nn import GINConv, GraphConv, global_mean_pool

from .config import TargetConfig


class GINClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        config: TargetConfig,
    ):
        super().__init__()
        self.input = nn.Linear(input_dim, config.hidden_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(config.layers):
            network = nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim),
            )
            self.layers.append(GINConv(network))
            self.norms.append(nn.BatchNorm1d(config.hidden_dim))
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_dim, num_classes)

    def encode(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> tuple[Tensor, Tensor]:
        hidden = self.input(x.float())
        for layer, norm in zip(self.layers, self.norms):
            hidden = norm(hidden + layer(hidden, edge_index)).relu()
        graph_embedding = global_mean_pool(hidden, batch)
        return hidden, graph_embedding

    def forward(self, graph) -> Tensor:
        batch = getattr(
            graph,
            "batch",
            torch.zeros(graph.num_nodes, dtype=torch.long, device=graph.x.device),
        )
        _, graph_embedding = self.encode(graph.x, graph.edge_index, batch)
        return self.classifier(self.dropout(graph_embedding))


class KGraphClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        config: TargetConfig,
    ):
        super().__init__()
        self.input = nn.Linear(input_dim, config.hidden_dim)
        self.first_order = nn.ModuleList(
            GraphConv(config.hidden_dim, config.hidden_dim)
            for _ in range(config.layers)
        )
        self.second_order = nn.ModuleList(
            GraphConv(config.hidden_dim, config.hidden_dim)
            for _ in range(config.layers)
        )
        self.gates = nn.ModuleList(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim)
            for _ in range(config.layers)
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_dim, num_classes)

    def encode(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> tuple[Tensor, Tensor]:
        hidden = self.input(x.float())
        for first, second, gate in zip(
            self.first_order,
            self.second_order,
            self.gates,
        ):
            one_hop = first(hidden, edge_index).relu()
            two_hop = second(one_hop, edge_index).relu()
            hidden = hidden + gate(torch.cat([one_hop, two_hop], dim=-1)).relu()
        graph_embedding = global_mean_pool(hidden, batch)
        return hidden, graph_embedding

    def forward(self, graph) -> Tensor:
        batch = getattr(
            graph,
            "batch",
            torch.zeros(graph.num_nodes, dtype=torch.long, device=graph.x.device),
        )
        _, graph_embedding = self.encode(graph.x, graph.edge_index, batch)
        return self.classifier(self.dropout(graph_embedding))


def build_target_model(
    dataset_name: str,
    input_dim: int,
    num_classes: int,
    config: TargetConfig,
) -> nn.Module:
    if dataset_name.lower().replace("_", "-") in {
        "reddit",
        "reddit-multi-5k",
    }:
        return KGraphClassifier(input_dim, num_classes, config)
    return GINClassifier(input_dim, num_classes, config)
