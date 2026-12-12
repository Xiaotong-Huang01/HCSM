import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch_geometric.nn import GINConv

from .causal import NodeSet


class GraphEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, layers: int = 3):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GINConv(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                )
                for _ in range(layers)
            ]
        )

    def forward(self, graph) -> Tensor:
        hidden = self.input(graph.x.float())
        for layer in self.layers:
            hidden = hidden + layer(hidden, graph.edge_index)
        return hidden


class ActorCritic(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, layers: int = 3):
        super().__init__()
        self.encoder = GraphEncoder(input_dim, hidden_dim, layers)
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def readout(self, nodes: Tensor, selected: NodeSet) -> Tensor:
        if not selected:
            return nodes.new_zeros(nodes.size(-1))
        index = torch.tensor(sorted(selected), device=nodes.device)
        return nodes[index].mean(dim=0)

    def representations(
        self,
        graph,
        selected: NodeSet,
        actions: list[NodeSet],
    ) -> tuple[Tensor, Tensor]:
        nodes = self.encoder(graph)
        current = self.readout(nodes, selected)
        global_graph = nodes.mean(dim=0)
        state = torch.cat([current, global_graph])
        action_embeddings = torch.stack(
            [self.readout(nodes, action) for action in actions]
        )
        return state, action_embeddings

    def distribution_and_value(
        self,
        graph,
        selected: NodeSet,
        actions: list[NodeSet],
        mask: Tensor | None = None,
    ) -> tuple[Categorical, Tensor]:
        state, action_embeddings = self.representations(graph, selected, actions)
        repeated_state = state.expand(len(actions), -1)
        logits = self.policy(
            torch.cat([repeated_state, action_embeddings], dim=-1)
        ).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
        return Categorical(logits=logits), self.value(state).squeeze(-1)
