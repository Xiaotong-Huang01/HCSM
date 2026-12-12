import json
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.nn.functional import one_hot
from torch.utils.data import Subset
from torch_geometric.datasets import MoleculeNet, TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree

from .config import DatasetConfig


@dataclass
class DatasetBundle:
    dataset: object
    train: Subset
    validation: Subset
    test: Subset
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    input_dim: int
    num_classes: int
    feature_baseline: Tensor


class DegreeFeatures:
    def __init__(self, max_degree: int):
        self.max_degree = max_degree

    def __call__(self, graph):
        graph = graph.clone()
        values = degree(graph.edge_index[0], graph.num_nodes, dtype=torch.long)
        values = values.clamp_max(self.max_degree)
        graph.x = one_hot(values, self.max_degree + 1).float()
        return graph


def canonical_name(name: str) -> str:
    normalized = name.lower().replace("_", "-")
    aliases = {
        "mutagen": "Mutagenicity",
        "mutagenicity": "Mutagenicity",
        "bbbp": "BBBP",
        "bace": "BACE",
        "reddit": "REDDIT-MULTI-5K",
        "reddit-multi-5k": "REDDIT-MULTI-5K",
    }
    if normalized not in aliases:
        raise ValueError(name)
    return aliases[normalized]


def load_dataset(config: DatasetConfig):
    name = canonical_name(config.name)
    root = str(Path(config.root) / name)
    if name in {"BBBP", "BACE"}:
        return MoleculeNet(root, name)
    dataset = TUDataset(root, name)
    if name == "REDDIT-MULTI-5K":
        max_degree = max(
            int(degree(graph.edge_index[0], graph.num_nodes).max())
            for graph in dataset
        )
        dataset.transform = DegreeFeatures(max_degree)
    return dataset


def graph_label(graph) -> int:
    return int(graph.y.view(-1)[0])


def stratified_indices(
    labels: list[int],
    config: DatasetConfig,
) -> dict[str, list[int]]:
    indices = list(range(len(labels)))
    train, remaining = train_test_split(
        indices,
        train_size=config.train_ratio,
        random_state=config.split_seed,
        stratify=labels,
    )
    remaining_labels = [labels[index] for index in remaining]
    validation_share = config.validation_ratio / (
        config.validation_ratio + config.test_ratio
    )
    validation, test = train_test_split(
        remaining,
        train_size=validation_share,
        random_state=config.split_seed,
        stratify=remaining_labels,
    )
    return {
        "train": sorted(train),
        "validation": sorted(validation),
        "test": sorted(test),
    }


def molecule_scaffold(smiles: str) -> str:
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return MurckoScaffold.MurckoScaffoldSmiles(
        smiles=smiles,
        includeChirality=True,
    )


def scaffold_indices(dataset, config: DatasetConfig) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, graph in enumerate(dataset):
        scaffold = molecule_scaffold(graph.smiles)
        groups.setdefault(scaffold, []).append(index)
    ordered = sorted(
        groups.values(),
        key=lambda group: (-len(group), group[0]),
    )
    train_limit = config.train_ratio * len(dataset)
    validation_limit = (
        config.train_ratio + config.validation_ratio
    ) * len(dataset)
    split = {"train": [], "validation": [], "test": []}
    for group in ordered:
        if len(split["train"]) + len(group) <= train_limit:
            split["train"].extend(group)
        elif (
            len(split["train"]) + len(split["validation"]) + len(group)
            <= validation_limit
        ):
            split["validation"].extend(group)
        else:
            split["test"].extend(group)
    return {key: sorted(value) for key, value in split.items()}


def build_indices(dataset, config: DatasetConfig) -> dict[str, list[int]]:
    name = canonical_name(config.name)
    has_smiles = len(dataset) > 0 and hasattr(dataset[0], "smiles")
    if name in {"Mutagenicity", "BBBP", "BACE"} and has_smiles:
        return scaffold_indices(dataset, config)
    labels = [graph_label(graph) for graph in dataset]
    return stratified_indices(labels, config)


def split_file(config: DatasetConfig) -> Path:
    name = canonical_name(config.name).lower().replace("-", "_")
    return Path(config.split_path) / f"{name}_{config.split_seed}.json"


def load_or_create_indices(dataset, config: DatasetConfig):
    path = split_file(config)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    indices = build_indices(dataset, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(indices, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return indices


def feature_baseline(dataset: Subset) -> Tensor:
    total = None
    count = 0
    for graph in dataset:
        current = graph.x.float().sum(dim=0)
        total = current if total is None else total + current
        count += graph.num_nodes
    return total / max(count, 1)


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    config: DatasetConfig,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_dataloaders(config: DatasetConfig) -> DatasetBundle:
    dataset = load_dataset(config)
    indices = load_or_create_indices(dataset, config)
    train = Subset(dataset, indices["train"])
    validation = Subset(dataset, indices["validation"])
    test = Subset(dataset, indices["test"])
    baseline = feature_baseline(train)
    sample = dataset[0]
    labels = [graph_label(graph) for graph in dataset]
    num_classes = max(labels) + 1
    return DatasetBundle(
        dataset=dataset,
        train=train,
        validation=validation,
        test=test,
        train_loader=make_loader(
            train,
            config.batch_size,
            True,
            config,
        ),
        validation_loader=make_loader(
            validation,
            config.batch_size,
            False,
            config,
        ),
        test_loader=make_loader(
            test,
            config.batch_size,
            False,
            config,
        ),
        input_dim=sample.x.size(-1),
        num_classes=num_classes,
        feature_baseline=baseline,
    )


def single_graph_loader(
    dataset,
    shuffle: bool,
    config: DatasetConfig,
) -> DataLoader:
    return make_loader(dataset, 1, shuffle, config)
