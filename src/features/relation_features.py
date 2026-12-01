"""Compute training-only count and structural features by relation."""

import argparse
import csv
from pathlib import Path
from torch import Tensor
from src.dataset.loader import DATASET_NAMES, load_kg_dataset, normalize_dataset_name
from src.dataset.loader_fb15k_237 import DATA_DIR


def group_train_pairs(train: Tensor) -> dict[int, set[tuple[int, int]]]:
    # Sets remove duplicate triples before feature counts are calculated.
    pairs_by_relation: dict[int, set[tuple[int, int]]] = {}

    for head_id, relation_id, tail_id in train.tolist():
        pairs = pairs_by_relation.setdefault(relation_id, set())
        pairs.add((head_id, tail_id))

    return pairs_by_relation

def tails_per_head(pairs: dict[int, set[tuple[int, int]]]) -> dict[int, float]:
    # Average each relation's number of distinct tails per distinct head.
    scores: dict[int, float] = {}
    for id, relations in pairs.items():
        scores[id] = len(relations) / len({head for (head, _) in relations})
    return scores

def symmetry(pairs: dict[int, set[tuple[int, int]]]) -> dict[int, float]:
    # Count relation pairs whose reversed entity pair occurs under the same relation.
    scores: dict[int, float] = {}
    for id, relations in pairs.items():
        reversed_pairs = {(tail, head) for head, tail in relations}
        scores[id] = len(reversed_pairs & relations) / len(relations)
    return scores

def inversion(pairs: dict[int, set[tuple[int, int]]]) -> dict[int, float]:
    # For each relation, retain its strongest reversed-pair match with another relation.
    scores: dict[int, float] = {}
    for id_a, relations_a in pairs.items():
        reversed_pairs = {(tail, head) for head, tail in relations_a}
        scores[id_a] = 0.0
        for id_b, relations_b in pairs.items():
            if id_a == id_b:
                continue
            scores[id_a] = max(scores[id_a], len(reversed_pairs & relations_b) / len(relations_a))
    return scores


def write_base_feature_table(
    pairs_by_relation: dict[int, set[tuple[int, int]]], output: Path
) -> dict[int, int]:
    """Write training-only relation counts and three structural features."""
    train_counts = {
        relation_id: len(pairs) for relation_id, pairs in pairs_by_relation.items()
    }
    symmetry_scores = symmetry(pairs_by_relation)
    inversion_scores = inversion(pairs_by_relation)
    tails_per_head_scores = tails_per_head(pairs_by_relation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["relation_id", "train_count", "symmetry", "inversion", "tails_per_head"])
        for relation_id in sorted(train_counts):
            writer.writerow([
                relation_id,
                train_counts[relation_id],
                symmetry_scores[relation_id],
                inversion_scores[relation_id],
                tails_per_head_scores[relation_id],
            ])
    return train_counts

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="FB15k-237")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset_name = normalize_dataset_name(args.dataset)
    dataset_dir = DATA_DIR / dataset_name
    splits = load_kg_dataset(dataset_name, dataset_dir)

    # Build the shared set-based pair table once for all feature calculations.
    pairs_by_relation = group_train_pairs(splits['train'])
    train_counts = {relation_id: len(pairs) for relation_id, pairs in pairs_by_relation.items()}

    print(f"Relation types: {len(train_counts):,}")
    print(f"Unique train triples: {sum(train_counts.values()):,}")

    output = args.output or dataset_dir / "relation_features_base.csv"
    write_base_feature_table(pairs_by_relation, output)

    print(f'Saved relation features to {output}')

if __name__ == "__main__":
    main()
