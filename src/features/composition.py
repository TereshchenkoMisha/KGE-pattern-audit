"""Measure relation composition confidence from training-only paths."""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from src.dataset.loader import DATASET_NAMES, load_kg_dataset, normalize_dataset_name
from src.dataset.loader_fb15k_237 import DATA_DIR
from src.features.relation_features import group_train_pairs
import csv

@dataclass
class CompositionResult:
    scores: dict[int, float]
    any_eligible_body: bool
    best_bodies: dict[int, tuple[tuple[int, int] , int, int]]
    candidate_body_count: int
    eligible_body_count: int


def build_adjacency(
    pairs_by_relation: dict[int, set[tuple[int, int]]],
) -> tuple[dict[int, dict[int, set[int]]], dict[int, dict[int, set[int]]]]:
    """Index incoming and outgoing edges by node and relation"""
    incoming: dict[int, dict[int, set[int]]] = {}
    outcoming: dict[int, dict[int, set[int]]] = {}
    for id, relations in pairs_by_relation.items():
        for (head, tail) in relations:
            incoming.setdefault(tail, {}).setdefault(id, set()).add(head)
            outcoming.setdefault(head, {}).setdefault(id, set()).add(tail)
    return (incoming, outcoming)


def find_candidate_bodies(
    incoming: dict[int, dict[int, set[int]]],
    outgoing: dict[int, dict[int, set[int]]],
    min_support: int,
) -> dict[tuple[int, int] , list[int]]:
    """Keep bodies that have at least min_support paths before deduplication"""
    path_counts: dict[tuple[int, int], int] = {}
    middle_nodes: dict[tuple[int, int], list[int]] = {}

    for middle in incoming.keys() & outgoing.keys():
        for p, heads in incoming[middle].items():
            for q, tails in outgoing[middle].items():
                body = (p, q)
                # This count is a fast candidate filter; endpoint pairs are deduplicated later.
                new_paths = len(heads) * len(tails)
                path_counts[body] = path_counts.get(body, 0) + new_paths
                middle_nodes.setdefault(body, []).append(middle)

    return {
        body: nodes # body is pair of two relations, nodes is a list of points through which these realtions/edges pass
        for body, nodes in middle_nodes.items()
        if path_counts[body] >= min_support
    }


def collect_supported_pairs(
    body: tuple[int, int], # p, q - relations
    middle_nodes: list[int],
    incoming: dict[int, dict[int, set[int]]],
    outgoing: dict[int, dict[int, set[int]]],
) -> set[tuple[int, int]]:
    """Join edges at the middle nodes and deduplicate their endpoint pairs"""
    p, q = body
    supported_pairs = set()

    for middle in middle_nodes:
        heads = incoming[middle][p]
        tails = outgoing[middle][q]
        supported_pairs.update((head, tail) for head in heads for tail in tails)
    return supported_pairs


def composition_scores(
    pairs_by_relation: dict[int, set[tuple[int, int]]],
    min_support: int = 10,
) -> CompositionResult:
    """Find the best composition confidence for each target relation"""
    incoming, outgoing = build_adjacency(pairs_by_relation)
    candidates = find_candidate_bodies(incoming, outgoing, min_support)

    relations_by_pair: dict[tuple[int, int], list[int]] = {}
    for relation_id, pairs in pairs_by_relation.items():
        for pair in pairs:
            relations_by_pair.setdefault(pair, []).append(relation_id)

    scores = {relation_id: 0.0 for relation_id in pairs_by_relation}
    best_bodies: dict[int, tuple[tuple[int, int], int, int]] = {}
    any_eligible_body = False
    eligible_body_count = 0

    for body, middle_nodes in sorted(candidates.items()):
        supported_pairs = collect_supported_pairs(body, middle_nodes, incoming, outgoing)
        support = len(supported_pairs)

        if support >= min_support:
            any_eligible_body = True
            eligible_body_count += 1
            matches_by_relation: dict[int, int] = {}

            # A pair can support multiple target relations, so count each match by relation.
            for pair in supported_pairs:
                for relation_id in relations_by_pair.get(pair, ()):
                    matches_by_relation[relation_id] = (matches_by_relation.get(relation_id, 0) + 1)

            for relation_id, matches in matches_by_relation.items():
                confidence = matches / support
                if confidence > scores[relation_id]:
                    scores[relation_id] = confidence
                    best_bodies[relation_id] = (body, matches, support)

        del supported_pairs

    return CompositionResult(
        scores=scores,
        any_eligible_body=any_eligible_body,
        best_bodies=best_bodies,
        candidate_body_count=len(candidates),
        eligible_body_count=eligible_body_count,
    )


def write_feature_table(
    base_path: Path,
    output_path: Path,
    result: CompositionResult,
) -> None:
    """Add composition scores and best-body support details to the feature table."""
    with base_path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        if fieldnames is None or "relation_id" not in fieldnames:
            raise ValueError(f"Missing relation_id column in {base_path}")
        rows = list(reader)

    relation_ids = [int(row["relation_id"]) for row in rows]
    if len(relation_ids) != len(set(relation_ids)):
        raise ValueError(f"Duplicate relation IDs in {base_path}")
    if set(relation_ids) != set(result.scores):
        raise ValueError("Base features and composition scores have different relation IDs")

    with output_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=[
                *fieldnames,
                "composition",
                "composition_body_available",
                "composition_body_p",
                "composition_body_q",
                "composition_matches",
                "composition_support",
            ],
        )
        writer.writeheader()

        for row, relation_id in zip(rows, relation_ids, strict=True):
            # Store the strongest body and its numerator/denominator for auditability.
            best = result.best_bodies.get(relation_id)
            if best is None:
                body_p = body_q = matches = support = 0
            else:
                (body_p, body_q), matches, support = best
            writer.writerow({
                **row,
                "composition": result.scores[relation_id],
                # Availability is target-relation specific: the best-body table
                # contains only relations with at least one matched target pair.
                "composition_body_available": int(relation_id in result.best_bodies),
                "composition_body_p": body_p,
                "composition_body_q": body_q,
                "composition_matches": matches,
                "composition_support": support,
            })

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="FB15k-237")
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.min_support < 1:
        parser.error("--min-support must be positive")

    dataset_name = normalize_dataset_name(args.dataset)
    dataset_dir = DATA_DIR / dataset_name
    splits = load_kg_dataset(dataset_name, dataset_dir)
    pairs_by_relation = group_train_pairs(splits["train"])
    started = time.perf_counter()
    result = composition_scores(pairs_by_relation, min_support=args.min_support)
    elapsed = time.perf_counter() - started

    base_path = args.base or dataset_dir / "relation_features_base.csv"
    output_path = args.output or dataset_dir / "relation_features.csv"
    write_feature_table(
        base_path=base_path,
        output_path=output_path,
        result=result,
    )

    print(
        f"Composition for {dataset_name}: {result.eligible_body_count} eligible bodies "
        f"from {result.candidate_body_count} candidates in {elapsed:.3f}s; saved to {output_path}"
    )


if __name__ == "__main__":
    main()
