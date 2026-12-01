"""Filtered per-relation MRR for a trained KGE checkpoint on the validation or test split.

Each triple gives two queries: tail prediction (h, r, ?) and head prediction (?, r, t).
Other known true answers are removed from the ranking; the query's own target is kept.
Filtering uses train+val for validation queries (test triples stay unseen during tuning)
and train+val+test for test queries (the standard filtered setting).

Usage (from the repository root):
    python -m scripts.evaluate_kge --model transe --seed 0 --split test
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from scripts.train_kge import get_device, load_graph, run_paths
from src.dataset.loader import DATASET_NAMES, normalize_dataset_name
from src.models.kge import MODEL_NAMES, build_model

FILTER_SPLITS = {"val": ("train", "val"), "test": ("train", "val", "test")}


class FilteredEvaluator:
    def __init__(self, model, known_triples: torch.Tensor, num_entities: int):
        self.model = model
        self.num_entities = num_entities
        self.true_tails = defaultdict(list)
        self.true_heads = defaultdict(list)
        for h, r, t in known_triples.tolist():
            self.true_tails[(h, r)].append(t)
            self.true_heads[(r, t)].append(h)

    @torch.no_grad()
    def all_scores(self, triples: torch.Tensor, prediction: str, candidate_batch_size: int) -> torch.Tensor:
        """Score every entity as the replaced endpoint; returns [batch, num_entities]."""
        column = {"tail": 2, "head": 0}[prediction]
        batch_size = triples.size(0)
        chunks = []
        for start in range(0, self.num_entities, candidate_batch_size):
            candidates = torch.arange(
                start, min(start + candidate_batch_size, self.num_entities), device=triples.device
            )
            candidate_triples = triples.unsqueeze(1).repeat(1, len(candidates), 1)
            candidate_triples[:, :, column] = candidates.unsqueeze(0)
            scores = self.model.score_triples(candidate_triples.reshape(-1, 3))
            chunks.append(scores.reshape(batch_size, len(candidates)))
        return torch.cat(chunks, dim=1)

    @torch.no_grad()
    def ranks(self, triples: list, prediction: str, candidate_batch_size: int = 1024) -> list[int]:
        """Filtered rank of the true endpoint for each triple (1 = best)."""
        device = next(self.model.parameters()).device
        target_triples = torch.tensor(triples, dtype=torch.long, device=device)
        scores = self.all_scores(target_triples, prediction, candidate_batch_size)

        target_column = 2 if prediction == "tail" else 0
        targets = target_triples[:, target_column]
        # The target score is read from the same matrix it is compared against.
        target_scores = scores.gather(1, targets.unsqueeze(1))

        rows, cols = [], []
        for i, (h, r, t) in enumerate(triples):
            known = self.true_tails[(h, r)] if prediction == "tail" else self.true_heads[(r, t)]
            rows.extend([i] * len(known))
            cols.extend(known)
        if rows:
            scores[torch.tensor(rows, device=device), torch.tensor(cols, device=device)] = -float("inf")

        # Optimistic tie handling (as in the pilot): only strictly higher scores outrank.
        # The target itself was masked above, so it never counts against itself.
        return ((scores > target_scores).sum(dim=1) + 1).cpu().tolist()


def evaluate_relations(model, splits: dict, split: str, num_entities: int, batch_size: int = 64):
    """Return {relation_id: [reciprocal ranks]} and the list of all ranks for one split."""
    known = torch.cat([splits[name] for name in FILTER_SPLITS[split]], dim=0)
    evaluator = FilteredEvaluator(model, known, num_entities)

    relation_rr = defaultdict(list)
    all_ranks = []
    triples = splits[split].tolist()
    for start in range(0, len(triples), batch_size):
        batch = triples[start:start + batch_size]
        tail_ranks = evaluator.ranks(batch, "tail")
        head_ranks = evaluator.ranks(batch, "head")
        for (_, r, _), tail_rank, head_rank in zip(batch, tail_ranks, head_ranks):
            relation_rr[r].extend((1.0 / tail_rank, 1.0 / head_rank))
            all_ranks.extend((tail_rank, head_rank))

    assert len(all_ranks) == 2 * len(triples), "every triple must yield a head and a tail query"
    return relation_rr, all_ranks


def summarize(all_ranks: list[int]) -> dict:
    ranks = torch.tensor(all_ranks, dtype=torch.float64)
    return {
        "mrr": float((1.0 / ranks).mean()),
        "hits@1": float((ranks <= 1).double().mean()),
        "hits@3": float((ranks <= 3).double().mean()),
        "hits@10": float((ranks <= 10).double().mean()),
        "n_queries": len(all_ranks),
    }


def relation_weighted_mrr(relation_rr: dict) -> float:
    """Return the query-count-weighted mean of per-relation reciprocal ranks."""
    total_queries = sum(len(values) for values in relation_rr.values())
    if not total_queries:
        raise ValueError("Cannot summarize an empty relation-MRR table")
    return sum(sum(values) for values in relation_rr.values()) / total_queries


def write_relation_mrr(
    relation_rr: dict, path: Path, dataset: str, model: str, seed: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["dataset", "model", "seed", "relation_id", "mrr", "n_queries"])
        for relation_id in sorted(relation_rr):
            values = relation_rr[relation_id]
            writer.writerow([
                dataset, model, seed, relation_id,
                f"{sum(values) / len(values):.8f}", len(values),
            ])


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["config"]
    model = build_model(config, checkpoint["num_entities"], checkpoint["num_relations"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="FB15k-237")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()

    device = get_device()
    model, config = load_checkpoint(
        run_paths(args.model, args.seed, args.dataset)["checkpoint"], device
    )
    dataset_name = normalize_dataset_name(config.get("dataset", args.dataset), config["dataset_dir"])
    if dataset_name != args.dataset:
        raise ValueError(f"Checkpoint is for {dataset_name}, not requested dataset {args.dataset}")
    splits, num_entities, _ = load_graph(config["dataset_dir"], dataset_name)

    relation_rr, all_ranks = evaluate_relations(model, splits, args.split, num_entities)
    global_summary = summarize(all_ranks)
    weighted_relation_mrr = relation_weighted_mrr(relation_rr)
    if abs(weighted_relation_mrr - global_summary["mrr"]) > 1e-12:
        raise AssertionError("Query-count-weighted relation MRR must equal global MRR")

    dataset_component = Path() if dataset_name == "FB15k-237" else Path(dataset_name)
    out_dir = Path("results") / "kge" / dataset_component / args.model
    csv_path = out_dir / f"seed{args.seed}_{args.split}_relation_mrr.csv"
    write_relation_mrr(relation_rr, csv_path, dataset_name, args.model, args.seed)

    summary = {
        "dataset": dataset_name,
        "model": args.model,
        "seed": args.seed,
        "split": args.split,
        "filter_splits": list(FILTER_SPLITS[args.split]),
        "n_triples": len(splits[args.split]),
        "n_relations": len(relation_rr),
        **global_summary,
        "query_weighted_relation_mrr": weighted_relation_mrr,
        "weighted_mrr_abs_difference": abs(weighted_relation_mrr - global_summary["mrr"]),
        "config": config,
    }
    json_path = out_dir / f"seed{args.seed}_{args.split}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))
    print(f"Per-relation MRR saved to: {csv_path}")


if __name__ == "__main__":
    main()
