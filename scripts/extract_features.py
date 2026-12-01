"""Extract and audit training-only relation features on either benchmark dataset."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from src.dataset.loader import DATASET_NAMES, load_kg_dataset, normalize_dataset_name
from src.dataset.loader_fb15k_237 import DATA_DIR
from src.features.composition import (
    build_adjacency,
    collect_supported_pairs,
    composition_scores,
    write_feature_table,
)
from src.features.relation_features import group_train_pairs, write_base_feature_table


def extract_and_audit(dataset: str, output_dir: Path, min_support: int = 10) -> dict:
    dataset = normalize_dataset_name(dataset)
    if min_support < 1:
        raise ValueError("min_support must be positive")
    splits = load_kg_dataset(dataset, DATA_DIR / dataset)
    train_triples = splits["train"]
    pairs_by_relation = group_train_pairs(train_triples)
    train_counts = {relation_id: len(pairs) for relation_id, pairs in pairs_by_relation.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / "relation_features_base.csv"
    feature_path = output_dir / "relation_features.csv"
    support_path = output_dir / "relation_support.csv"
    below_threshold_path = output_dir / "relations_below_50.csv"
    bodies_path = output_dir / "best_composition_bodies.csv"
    write_base_feature_table(pairs_by_relation, base_path)

    started = time.perf_counter()
    result = composition_scores(pairs_by_relation, min_support=min_support)
    composition_seconds = time.perf_counter() - started
    write_feature_table(base_path, feature_path, result)

    with support_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(["relation_id", "train_count", "ridge_eligible_ge_50"])
        for relation_id in sorted(train_counts):
            writer.writerow([relation_id, train_counts[relation_id], int(train_counts[relation_id] >= 50)])

    with below_threshold_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(["relation_id", "train_count"])
        for relation_id in sorted(train_counts):
            if train_counts[relation_id] < 50:
                writer.writerow([relation_id, train_counts[relation_id]])

    with bodies_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow([
            "relation_id", "body_p", "body_q", "target_r", "matches", "support",
            "confidence", "composition_body_available",
        ])
        for relation_id in sorted(train_counts):
            best = result.best_bodies.get(relation_id)
            if best is None:
                body_p = body_q = matches = support = 0
            else:
                (body_p, body_q), matches, support = best
            writer.writerow([
                relation_id, body_p, body_q, relation_id, matches, support,
                result.scores[relation_id], int(relation_id in result.best_bodies),
            ])

    # Manually verify one saved best body against its deduplicated endpoint-pair set.
    manual_check = None
    if result.best_bodies:
        relation_id = min(result.best_bodies)
        (body_p, body_q), numerator, denominator = result.best_bodies[relation_id]
        incoming, outgoing = build_adjacency(pairs_by_relation)
        middle_nodes = [
            middle
            for middle in incoming.keys() & outgoing.keys()
            if body_p in incoming[middle] and body_q in outgoing[middle]
        ]
        supported_pairs = collect_supported_pairs((body_p, body_q), middle_nodes, incoming, outgoing)
        manual_support = len(supported_pairs)
        manual_matches = len(supported_pairs & pairs_by_relation[relation_id])
        if manual_support != denominator or manual_matches != numerator:
            raise AssertionError("Saved best-body support does not match the deduplicated manual count")
        if manual_support < min_support:
            raise AssertionError("Saved best body does not meet the distinct-pair support threshold")
        manual_check = {
            "relation_id": relation_id,
            "body_p": body_p,
            "body_q": body_q,
            "distinct_pair_support": manual_support,
            "matched_target_pairs": manual_matches,
            "confidence": manual_matches / manual_support,
            "passed": True,
        }

    raw_train_count = int(train_triples.size(0))
    unique_train_count = int(sum(train_counts.values()))
    audit = {
        "dataset": dataset,
        "split_source": "PyG standard train/validation/test splits",
        "feature_source": "train split only",
        "raw_train_triples": raw_train_count,
        "unique_train_triples": unique_train_count,
        "duplicate_train_triples_removed": raw_train_count - unique_train_count,
        "relation_types": len(train_counts),
        "relations_with_at_least_50_train_triples": sum(count >= 50 for count in train_counts.values()),
        "relations_below_50_train_triples": sum(count < 50 for count in train_counts.values()),
        "minimum_composition_support_distinct_pairs": min_support,
        "candidate_bodies_before_distinct_support_check": result.candidate_body_count,
        "eligible_bodies_after_distinct_support_check": result.eligible_body_count,
        "relations_with_positive_best_composition": len(result.best_bodies),
        "composition_seconds": round(composition_seconds, 3),
        "manual_best_body_check": manual_check,
        "outputs": {
            "features": str(feature_path),
            "support": str(support_path),
            "relations_below_50": str(below_threshold_path),
            "best_composition_bodies": str(bodies_path),
        },
    }
    (output_dir / "composition_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--min-support", type=int, default=10)
    args = parser.parse_args()
    dataset = normalize_dataset_name(args.dataset)
    output_dir = args.output_dir or Path("results") / "features" / dataset
    print(json.dumps(extract_and_audit(dataset, output_dir, args.min_support), indent=2))


if __name__ == "__main__":
    main()
