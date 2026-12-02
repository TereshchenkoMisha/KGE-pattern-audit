"""Checks that composition support uses distinct endpoint pairs."""

import unittest
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from src.features.composition import composition_scores, write_feature_table
from scripts.extract_features import extract_and_audit


class CompositionSupportTest(unittest.TestCase):
    def test_feature_extraction_ignores_held_out_triples_and_checks_saved_body(self):
        train = torch.tensor(
            [[h, 0, 100 + h] for h in range(10)]
            + [[100 + h, 1, 200 + h] for h in range(10)]
            + [[h, 2, 200 + h] for h in range(10)]
        )
        splits = {"train": train, "val": torch.tensor([[999, 3, 998]]),
                  "test": torch.tensor([[200, 2, 0]])}
        with tempfile.TemporaryDirectory() as temporary, \
             patch("scripts.extract_features.load_kg_dataset", return_value=splits):
            output = Path(temporary)
            audit = extract_and_audit("WN18RR", output)
            self.assertEqual(audit["unique_train_triples"], 30)
            self.assertEqual(audit["relation_types"], 3)
            check = audit["manual_best_body_check"]
            self.assertEqual(check["method"], "independent_join_of_train_pairs")
            self.assertEqual((check["relation_id"], check["matched_target_pairs"],
                              check["distinct_pair_support"]), (2, 10, 10))
            self.assertEqual(check["confidence"], 1.)

    def test_many_paths_to_one_pair_do_not_meet_support_threshold(self):
        pairs = {
            0: {(0, 100 + middle) for middle in range(10)},
            1: {(100 + middle, 1000) for middle in range(10)},
            2: {(0, 1000)},
        }
        result = composition_scores(pairs, min_support=10)
        self.assertGreater(result.candidate_body_count, 0)
        self.assertEqual(result.eligible_body_count, 0)
        self.assertFalse(result.any_eligible_body)
        self.assertEqual(result.scores[2], 0.0)

    def test_ten_distinct_pairs_meet_support_threshold(self):
        pairs = {
            0: {(head, 100 + head) for head in range(10)},
            1: {(100 + head, 200 + head) for head in range(10)},
            2: {(head, 200 + head) for head in range(10)},
        }
        result = composition_scores(pairs, min_support=10)
        self.assertGreaterEqual(result.eligible_body_count, 1)
        self.assertTrue(result.any_eligible_body)
        body, matches, support = result.best_bodies[2]
        self.assertEqual(body, (0, 1))
        self.assertEqual(matches, 10)
        self.assertEqual(support, 10)
        self.assertEqual(result.scores[2], 1.0)

    def test_composition_availability_is_target_relation_specific(self):
        pairs = {
            0: {(head, 100 + head) for head in range(10)},
            1: {(100 + head, 200 + head) for head in range(10)},
            2: {(head, 200 + head) for head in range(10)},
            3: {(500, 600)},
        }
        result = composition_scores(pairs, min_support=10)

        with tempfile.TemporaryDirectory() as temporary_directory:
            base_path = Path(temporary_directory) / "base.csv"
            output_path = Path(temporary_directory) / "features.csv"
            with base_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["relation_id", "train_count"])
                writer.writerows((relation_id, len(relation_pairs)) for relation_id, relation_pairs in pairs.items())
            write_feature_table(base_path, output_path, result)
            with output_path.open(encoding="utf-8", newline="") as file:
                rows = {int(row["relation_id"]): row for row in csv.DictReader(file)}

        self.assertEqual(rows[2]["composition_body_available"], "1")
        self.assertEqual(rows[3]["composition_body_available"], "0")
        self.assertEqual(rows[3]["composition"], "0.0")


if __name__ == "__main__":
    unittest.main()
