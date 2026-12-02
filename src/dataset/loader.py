"""Load standard knowledge graph benchmark splits with shared entity/relation IDs."""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.datasets import FB15k_237, WordNet18RR


DATASET_NAMES = ("FB15k-237", "WN18RR")


def portable_path(value: str | Path) -> Path:
    """Accept paths saved by either Windows or POSIX experiment hosts."""
    return Path(str(value).replace("\\", "/"))


def normalize_dataset_name(name: str | None, dataset_dir: str | Path | None = None) -> str:
    candidate = name or (portable_path(dataset_dir).name if dataset_dir is not None else "FB15k-237")
    normalized = candidate.lower().replace("_", "").replace("-", "")
    if normalized in {"fb15k237", "fb15k237dataset"}:
        return "FB15k-237"
    if normalized in {"wn18rr", "wordnet18rr"}:
        return "WN18RR"
    raise ValueError(f"Unsupported dataset {candidate!r}; choose from {DATASET_NAMES}")


def wordnet_graph_to_splits(graph) -> dict[str, torch.Tensor]:
    """Split PyG's shared-ID WordNet graph using its train/val/test masks."""
    heads, tails = graph.edge_index
    triples = torch.stack((heads, graph.edge_type, tails), dim=1).long()
    masks = {
        "train": graph.train_mask,
        "val": graph.val_mask,
        "test": graph.test_mask,
    }
    if any(mask is None or mask.numel() != len(triples) for mask in masks.values()):
        raise ValueError("WordNet18RR must provide one split mask per triple")
    if any(mask.dtype != torch.bool for mask in masks.values()):
        raise ValueError("WordNet18RR split masks must be boolean")
    if not torch.stack(list(masks.values())).sum(dim=0).eq(1).all():
        raise ValueError("WordNet18RR split masks must partition all triples")
    return {name: triples[mask] for name, mask in masks.items()}


def load_kg_dataset(dataset_name: str, root: str | Path) -> dict[str, torch.Tensor]:
    """Load FB15k-237 or WN18RR in (head, relation, tail) tensor format."""
    dataset_name = normalize_dataset_name(dataset_name, root)
    root = portable_path(root)
    if dataset_name == "FB15k-237":
        splits = {}
        for split in ("train", "val", "test"):
            data = FB15k_237(root=str(root), split=split)[0]
            heads, tails = data.edge_index
            splits[split] = torch.stack((heads, data.edge_type, tails), dim=1).long()
        return splits

    graph = WordNet18RR(root=str(root))[0]
    return wordnet_graph_to_splits(graph)
