"""Checks for the KGE models, the filtered evaluator and seed aggregation.

Run from the repository root:
    python -m unittest tests.test_kge -v
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

import scripts.aggregate_seeds as aggregate_seeds
from scripts.evaluate_kge import (
    FilteredEvaluator,
    evaluate_relations,
    relation_weighted_mrr,
    summarize,
    write_relation_mrr,
)
from scripts.train_kge import compute_loss, negative_sampling
from src.dataset.loader import wordnet_graph_to_splits
from src.models.kge import MODEL_NAMES, ComplEx, RotatE, build_model


class TableModel(torch.nn.Module):
    """Scores come from a fixed lookup table, so expected ranks are known exactly."""

    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.table = torch.nn.Parameter(table, requires_grad=False)

    def score_triples(self, triples):
        return self.table[triples[:, 0], triples[:, 1], triples[:, 2]]


class FilteredEvaluatorTest(unittest.TestCase):
    def setUp(self):
        # 5 entities, 1 relation. Tail scores for head 0: entity 4 > 3 > 2 > 1 > 0.
        table = torch.zeros(5, 1, 5)
        table[0, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        self.model = TableModel(table)

    def test_known_answers_are_filtered_but_target_is_kept(self):
        # Query (0, 0, ?) with target 2. Entity 4 is another true answer -> filtered.
        # Entity 3 is not known -> still outranks the target. Expected rank 2.
        known = torch.tensor([[0, 0, 2], [0, 0, 4]])
        evaluator = FilteredEvaluator(self.model, known, num_entities=5)
        self.assertEqual(evaluator.ranks([[0, 0, 2]], "tail", candidate_batch_size=2), [2])

    def test_unfiltered_rank(self):
        evaluator = FilteredEvaluator(self.model, torch.tensor([[0, 0, 2]]), num_entities=5)
        self.assertEqual(evaluator.ranks([[0, 0, 2]], "tail"), [3])

    def test_top_target_has_rank_one(self):
        evaluator = FilteredEvaluator(self.model, torch.tensor([[0, 0, 4]]), num_entities=5)
        self.assertEqual(evaluator.ranks([[0, 0, 4]], "tail"), [1])

    def test_head_prediction(self):
        # Head scores for the query (?, 0, 1): head 0 > 4 > 2 > 3 > 1.
        table = torch.zeros(5, 1, 5)
        table[:, 0, 1] = torch.tensor([5.0, 1.0, 3.0, 2.0, 4.0])
        model = TableModel(table)
        # Target head 2 (score 3); heads 0 (5) and 4 (4) score higher; 4 is known -> filtered.
        known = torch.tensor([[2, 0, 1], [4, 0, 1]])
        evaluator = FilteredEvaluator(model, known, num_entities=5)
        self.assertEqual(evaluator.ranks([[2, 0, 1]], "head"), [2])

    def test_split_filters(self):
        # The same triple counts as known only in the splits used for filtering.
        splits = {
            "train": torch.tensor([[0, 0, 0]]),
            "val": torch.tensor([[0, 0, 2]]),
            "test": torch.tensor([[0, 0, 3], [0, 0, 4]]),
        }
        relation_rr, ranks = evaluate_relations(self.model, splits, "val", num_entities=5)
        # Val query (0,0,?) target 2: entities 3 and 4 are test triples -> not filtered.
        self.assertEqual(ranks[0], 3)
        self.assertEqual(len(relation_rr[0]), 2)  # head and tail query
        _, ranks = evaluate_relations(self.model, splits, "test", num_entities=5)
        # Test targets 3 and 4: the other test triple is filtered for both.
        self.assertEqual(ranks[0::2], [1, 1])

    def test_relation_weighted_mrr_and_export_metadata(self):
        splits = {
            "train": torch.tensor([[0, 0, 0]]),
            "val": torch.tensor([[0, 0, 2]]),
            "test": torch.tensor([[0, 0, 3], [0, 0, 4]]),
        }
        relation_rr, ranks = evaluate_relations(self.model, splits, "test", num_entities=5)
        self.assertAlmostEqual(relation_weighted_mrr(relation_rr), summarize(ranks)["mrr"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "relation_mrr.csv"
            write_relation_mrr(relation_rr, path, "FB15k-237", "transe", 0)
            row = pd.read_csv(path).iloc[0]
            self.assertEqual(row["dataset"], "FB15k-237")
            self.assertEqual(row["model"], "transe")
            self.assertEqual(row["seed"], 0)
            self.assertEqual(row["n_queries"], 4)


class ModelTest(unittest.TestCase):
    def test_all_models_score_and_train_step(self):
        torch.manual_seed(0)
        triples = torch.tensor([[0, 0, 1], [2, 1, 3], [4, 2, 0]])
        for name in MODEL_NAMES:
            loss_name = "margin" if name == "transe" else "logistic"
            config = {
                "model": name, "embedding_dim": 8, "loss": loss_name, "margin": 1.0,
                "num_negatives": 2, "l2_reg": 0.0 if name == "transe" else 0.01, "gamma": 6.0,
            }
            model = build_model(config, num_entities=5, num_relations=3)
            self.assertEqual(model.score_triples(triples).shape, (3,), name)
            negatives = negative_sampling(triples, 5, config["num_negatives"])
            loss = compute_loss(model, config, triples, negatives)
            loss.backward()
            self.assertTrue(torch.isfinite(loss), name)

    def test_complex_matches_complex_arithmetic(self):
        torch.manual_seed(0)
        model = ComplEx(4, 2, 6)
        triples = torch.tensor([[0, 1, 2], [3, 0, 1]])
        h = torch.complex(model.entity_re(triples[:, 0]), model.entity_im(triples[:, 0]))
        r = torch.complex(model.relation_re(triples[:, 1]), model.relation_im(triples[:, 1]))
        t = torch.complex(model.entity_re(triples[:, 2]), model.entity_im(triples[:, 2]))
        expected = (h * r * t.conj()).sum(dim=1).real
        torch.testing.assert_close(model.score_triples(triples), expected)

    def test_rotate_matches_complex_arithmetic(self):
        torch.manual_seed(0)
        model = RotatE(4, 2, 6, gamma=5.0)
        triples = torch.tensor([[0, 1, 2], [3, 0, 1]])
        h = torch.complex(model.entity_re(triples[:, 0]), model.entity_im(triples[:, 0]))
        t = torch.complex(model.entity_re(triples[:, 2]), model.entity_im(triples[:, 2]))
        r = torch.polar(torch.ones(2, 6), model.relation_phase(triples[:, 1]))
        expected = 5.0 - (h * r - t).abs().sum(dim=1)
        torch.testing.assert_close(model.score_triples(triples), expected, atol=1e-5, rtol=1e-5)


class AggregateSeedsTest(unittest.TestCase):
    def test_dataset_seed_defaults(self):
        self.assertEqual(aggregate_seeds.default_seeds("FB15k-237"), [0, 1, 2, 3, 4])
        self.assertEqual(aggregate_seeds.default_seeds("WN18RR"), [0, 1, 2])

    def test_dataset_model_defaults(self):
        self.assertEqual(aggregate_seeds.default_models("FB15k-237"), list(MODEL_NAMES))
        self.assertEqual(aggregate_seeds.default_models("WN18RR"), list(MODEL_NAMES))

    def test_mean_and_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = aggregate_seeds.RESULTS_DIR
            aggregate_seeds.RESULTS_DIR = Path(tmp)
            try:
                model_dir = Path(tmp) / "transe"
                model_dir.mkdir()
                for seed, mrr in [(0, 0.2), (1, 0.4)]:
                    pd.DataFrame(
                        {"relation_id": [0, 1], "mrr": [mrr, 0.5], "n_queries": [10, 4]}
                    ).to_csv(model_dir / f"seed{seed}_test_relation_mrr.csv", index=False)

                table = aggregate_seeds.aggregate_model("transe", [0, 1], "test")
                row = table.set_index("relation_id").loc[0]
                self.assertAlmostEqual(row["mrr"], 0.3)
                self.assertEqual(row["n_queries"], 10)
                self.assertEqual(row["n_seeds"], 2)

                with self.assertRaises(FileNotFoundError):
                    aggregate_seeds.aggregate_model("transe", [0, 1, 2], "test")

                pd.DataFrame({"relation_id": [0, 1], "mrr": [0.1, 0.1], "n_queries": [9, 4]}).to_csv(
                    model_dir / "seed2_test_relation_mrr.csv", index=False
                )
                with self.assertRaises(ValueError):
                    aggregate_seeds.aggregate_model("transe", [0, 1, 2], "test")
            finally:
                aggregate_seeds.RESULTS_DIR = original

    def test_wordnet_masks_preserve_shared_ids(self):
        graph = Data(
            edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
            edge_type=torch.tensor([0, 1, 0]),
            train_mask=torch.tensor([True, False, False]),
            val_mask=torch.tensor([False, True, False]),
            test_mask=torch.tensor([False, False, True]),
        )
        splits = wordnet_graph_to_splits(graph)
        self.assertEqual(list(splits), ["train", "val", "test"])
        self.assertEqual(splits["train"].tolist(), [[0, 0, 1]])
        self.assertEqual(splits["val"].tolist(), [[1, 1, 2]])
        self.assertEqual(splits["test"].tolist(), [[2, 0, 0]])


if __name__ == "__main__":
    unittest.main()
