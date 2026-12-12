import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from .causal import NodeSet


class TargetIntervention:
    def __init__(
        self,
        model,
        feature_baseline: Tensor,
        device: torch.device,
    ):
        self.model = model
        self.feature_baseline = feature_baseline.to(device)
        self.device = device

    def selected_graph(self, graph, selected: NodeSet) -> Data:
        graph = graph.to(self.device)
        if not selected:
            x = self.feature_baseline.view(1, -1)
            edge_index = torch.empty(
                (2, 0),
                dtype=torch.long,
                device=self.device,
            )
            return Data(x=x, edge_index=edge_index)
        nodes = torch.tensor(
            sorted(selected),
            dtype=torch.long,
            device=self.device,
        )
        edge_index, _ = subgraph(
            nodes,
            graph.edge_index,
            relabel_nodes=True,
            num_nodes=graph.num_nodes,
        )
        return Data(x=graph.x[nodes], edge_index=edge_index)

    def __call__(self, graph, selected: NodeSet) -> Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(self.selected_graph(graph, selected)).squeeze(0)

    def edge_graph(
        self,
        graph,
        selected_edges: set[tuple[int, int]],
    ) -> Data:
        graph = graph.to(self.device)
        if not selected_edges:
            return self.selected_graph(graph, frozenset())
        nodes = sorted({node for edge in selected_edges for node in edge})
        mapping = {node: index for index, node in enumerate(nodes)}
        edges = []
        attributes = []
        has_attributes = getattr(graph, "edge_attr", None) is not None
        for index, (source, target) in enumerate(graph.edge_index.t().tolist()):
            canonical = tuple(sorted((source, target)))
            if canonical in selected_edges:
                edges.append((mapping[source], mapping[target]))
                if has_attributes:
                    attributes.append(graph.edge_attr[index])
        edge_index = torch.tensor(
            edges,
            dtype=torch.long,
            device=self.device,
        ).t().contiguous()
        data = Data(
            x=graph.x[
                torch.tensor(nodes, dtype=torch.long, device=self.device)
            ],
            edge_index=edge_index,
        )
        if has_attributes:
            data.edge_attr = torch.stack(attributes)
        return data

    def on_edges(
        self,
        graph,
        selected_edges: set[tuple[int, int]],
    ) -> Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(
                self.edge_graph(graph, selected_edges)
            ).squeeze(0)
