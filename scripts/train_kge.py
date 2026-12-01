"""Train one supported KGE model on the dataset named in its config for one seed.

Usage (from the repository root):
    python -m scripts.train_kge --config configs/kge/transe.yaml --seed 0
"""

import argparse
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
import yaml

from src.dataset.loader import load_kg_dataset, normalize_dataset_name
from src.models.kge import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_graph(
    dataset_dir: str | Path, dataset_name: str | None = None
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Return the splits plus entity and relation counts taken over all splits."""
    dataset_name = normalize_dataset_name(dataset_name, dataset_dir)
    splits = {
        name: triples.long()
        for name, triples in load_kg_dataset(dataset_name, Path(dataset_dir)).items()
    }
    all_triples = torch.cat(list(splits.values()), dim=0)
    num_entities = int(torch.cat((all_triples[:, 0], all_triples[:, 2])).max()) + 1
    num_relations = int(all_triples[:, 1].max()) + 1
    return splits, num_entities, num_relations


def run_paths(model_name: str, seed: int, dataset_name: str = "FB15k-237") -> dict[str, Path]:
    dataset_name = normalize_dataset_name(dataset_name)
    dataset_component = Path() if dataset_name == "FB15k-237" else Path(dataset_name)
    return {
        "checkpoint": Path("checkpoints") / dataset_component / f"{model_name}_seed{seed}.pt",
        "log": Path("logs") / dataset_component / f"{model_name}_seed{seed}.log",
    }


def negative_sampling(positive: torch.Tensor, num_entities: int, num_negatives: int) -> torch.Tensor:
    # Corrupt exactly one endpoint (head or tail, 50/50) of each repeated positive.
    negatives = positive.repeat_interleave(num_negatives, dim=0).clone()
    n = negatives.size(0)
    random_entities = torch.randint(num_entities, (n,), device=positive.device)
    corrupt_head = torch.rand(n, device=positive.device) < 0.5
    negatives[corrupt_head, 0] = random_entities[corrupt_head]
    negatives[~corrupt_head, 2] = random_entities[~corrupt_head]
    return negatives


def compute_loss(model, config: dict, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    num_negatives = config["num_negatives"]
    positive_scores = model.score_triples(positive)
    negative_scores = model.score_triples(negative).view(positive.size(0), num_negatives)

    if config["loss"] == "margin":
        loss = F.relu(config["margin"] - positive_scores.unsqueeze(1) + negative_scores).mean()
    elif config["loss"] == "logistic":
        loss = F.softplus(-positive_scores).mean() + F.softplus(negative_scores).mean()
    else:
        raise ValueError(f"Unknown loss {config['loss']!r}; expected 'margin' or 'logistic'")

    l2_reg = config.get("l2_reg", 0.0)
    if l2_reg > 0:
        # L2 penalty on the embeddings used by the positive batch.
        loss = loss + l2_reg * sum(e.pow(2).mean() for e in model.embeddings(positive))
    return loss


def train(config: dict, seed: int, device: torch.device, log_path: Path | None = None):
    """Train a model from config with the given seed and return (model, graph info)."""
    set_seed(seed)
    dataset_name = normalize_dataset_name(config.get("dataset"), config["dataset_dir"])
    splits, num_entities, num_relations = load_graph(config["dataset_dir"], dataset_name)
    train_triples = splits["train"].to(device)

    model = build_model(config, num_entities, num_relations).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    log_file = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", encoding="utf-8")
        log_file.write(
            f"config={config} dataset={dataset_name} seed={seed} device={device} "
            f"python={sys.version.split()[0]} torch={torch.__version__} "
            f"torch_geometric={torch_geometric.__version__}\n"
        )

    num_epochs = config["epochs"]
    started = time.perf_counter()
    for epoch in range(1, num_epochs + 1):
        model.train()
        permutation = torch.randperm(train_triples.size(0), device=device)
        total_loss = 0.0
        num_batches = 0

        for indices in permutation.split(config["batch_size"]):
            positive = train_triples[indices]
            negative = negative_sampling(positive, num_entities, config["num_negatives"])
            loss = compute_loss(model, config, positive, negative)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if hasattr(model, "normalize_entities"):
                model.normalize_entities()

            total_loss += loss.item()
            num_batches += 1

        message = f"Epoch {epoch}/{num_epochs}, loss={total_loss / num_batches:.4f}"
        print(message)
        if log_file is not None:
            log_file.write(message + "\n")
            log_file.flush()

    training_seconds = time.perf_counter() - started
    if log_file is not None:
        log_file.write(f"training_seconds={training_seconds:.3f}\n")
        log_file.close()

    model.eval()
    return model, {
        "num_entities": num_entities,
        "num_relations": num_relations,
        "dataset": dataset_name,
        "training_seconds": training_seconds,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "device": str(device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_name = normalize_dataset_name(config.get("dataset"), config["dataset_dir"])
    config["dataset"] = dataset_name
    device = get_device()
    paths = run_paths(config["model"], args.seed, dataset_name)
    print(f"Dataset: {dataset_name}, model: {config['model']}, seed: {args.seed}, device: {device}")

    model, info = train(config, args.seed, device, log_path=paths["log"])

    # Save the validation result with each trained seed before any test evaluation.
    from scripts.evaluate_kge import (
        evaluate_relations,
        relation_weighted_mrr,
        summarize,
        write_relation_mrr,
    )

    splits, num_entities, _ = load_graph(config["dataset_dir"], dataset_name)
    relation_rr, ranks = evaluate_relations(model, splits, "val", num_entities)
    validation = summarize(ranks)
    weighted_mrr = relation_weighted_mrr(relation_rr)
    if abs(weighted_mrr - validation["mrr"]) > 1e-12:
        raise AssertionError("Query-count-weighted validation relation MRR must equal global MRR")
    dataset_component = Path() if dataset_name == "FB15k-237" else Path(dataset_name)
    validation_dir = Path("results") / "kge" / dataset_component / config["model"]
    validation_path = validation_dir / f"seed{args.seed}_val_relation_mrr.csv"
    write_relation_mrr(relation_rr, validation_path, dataset_name, config["model"], args.seed)
    validation_summary = {
        "dataset": dataset_name,
        "model": config["model"],
        "seed": args.seed,
        "split": "val",
        "filter_splits": ["train", "val"],
        "n_triples": len(splits["val"]),
        "n_relations": len(relation_rr),
        **validation,
        "query_weighted_relation_mrr": weighted_mrr,
        "weighted_mrr_abs_difference": abs(weighted_mrr - validation["mrr"]),
        "config": config,
        **info,
    }
    validation_dir.mkdir(parents=True, exist_ok=True)
    (validation_dir / f"seed{args.seed}_val_summary.json").write_text(
        json.dumps(validation_summary, indent=2) + "\n", encoding="utf-8"
    )
    info["validation_mrr"] = validation["mrr"]
    info["validation_queries"] = validation["n_queries"]

    paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "seed": args.seed,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **info,
        },
        paths["checkpoint"],
    )
    print(f"Checkpoint saved to: {paths['checkpoint']}")
    print(f"Log saved to: {paths['log']}")


if __name__ == "__main__":
    main()
