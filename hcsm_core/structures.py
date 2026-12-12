from itertools import combinations

import networkx as nx

from .causal import NodeSet


def to_networkx(graph) -> nx.Graph:
    topology = nx.Graph()
    topology.add_nodes_from(range(graph.num_nodes))
    topology.add_edges_from(graph.edge_index.t().tolist())
    return topology


def frontier(topology: nx.Graph, selected: NodeSet) -> NodeSet:
    boundary = set()
    for node in selected:
        boundary.update(topology.neighbors(node))
    return frozenset(boundary - selected)


def probe_pairs(
    topology: nx.Graph,
    selected: NodeSet,
    boundary: NodeSet,
    budget: int,
) -> list[tuple[int, int]]:
    adjacent = [
        tuple(sorted(pair))
        for pair in combinations(boundary, 2)
        if topology.has_edge(*pair)
    ]
    cycle_closing = [
        pair
        for pair in adjacent
        if any(topology.has_edge(pair[0], node) for node in selected)
        and any(topology.has_edge(pair[1], node) for node in selected)
    ]
    ranked = sorted(
        adjacent,
        key=lambda pair: (
            -(topology.degree(pair[0]) + topology.degree(pair[1])),
            pair,
        ),
    )
    ordered = cycle_closing + [pair for pair in ranked if pair not in cycle_closing]
    return ordered[:budget]


def internal_density(topology: nx.Graph, nodes: NodeSet) -> float:
    if len(nodes) < 2:
        return 0.0
    subgraph = topology.subgraph(nodes)
    return 2.0 * subgraph.number_of_edges() / (len(nodes) * (len(nodes) - 1))


def structure_actions(
    topology: nx.Graph,
    selected: NodeSet,
    boundary: NodeSet,
    max_ring_size: int,
    candidate_cap: int,
) -> list[NodeSet]:
    local = topology.subgraph(selected | boundary).copy()
    blocks: list[set[int]] = []
    blocks.extend(
        set(cycle)
        for cycle in nx.cycle_basis(local)
        if len(cycle) <= max_ring_size
    )
    frontier_graph = topology.subgraph(boundary).copy()
    blocks.extend(set(clique) for clique in nx.find_cliques(frontier_graph))
    core = nx.k_core(frontier_graph, k=2)
    blocks.extend(set(component) for component in nx.connected_components(core))
    actions = {
        frozenset(block - selected)
        for block in blocks
        if len(block - selected) >= 2
    }
    ranked = sorted(
        actions,
        key=lambda action: (
            -internal_density(topology, action),
            len(action),
            tuple(sorted(action)),
        ),
    )
    return ranked[:candidate_cap]
