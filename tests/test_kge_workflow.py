"""Exercise the actual CLI entry points without downloading benchmark data."""

import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch_geometric.data import Data

import scripts.evaluate_kge as evaluation
import scripts.train_kge as training
import scripts.evaluate_transe as pilot
from scripts.evaluate_transe import FilteredEvaluator as PilotEvaluator
from src.dataset.loader import normalize_dataset_name, wordnet_graph_to_splits
from src.models.kge import MODEL_NAMES, build_model


SPLITS = {
    "train": torch.tensor([[0, 0, 1], [1, 0, 2], [2, 1, 3], [3, 1, 4], [4, 0, 0]]),
    "val": torch.tensor([[0, 0, 2], [1, 1, 3]]),
    "test": torch.tensor([[2, 0, 4], [3, 1, 0]]),
}


def tiny_graph(*args):
    return SPLITS, 5, 2


def tiny_config(model="transe", dataset="FB15k-237"):
    return {
        "model": model, "dataset": dataset, "dataset_dir": f"data/{dataset}",
        "embedding_dim": 8, "loss": "margin" if model == "transe" else "logistic",
        "margin": 1., "gamma": 6., "learning_rate": .001, "num_negatives": 2,
        "l2_reg": 0. if model == "transe" else .01, "epochs": 1, "batch_size": 4,
    }


class KGEWorkflowTest(unittest.TestCase):
    def run_training(self, root, config):
        config_path = root / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with patch.object(training, "load_graph", tiny_graph), \
             patch.object(training, "get_device", return_value=torch.device("cpu")), \
             patch("sys.argv", ["train", "--config", str(config_path), "--seed", "0",
                                "--output-root", str(root)]):
            training.main()
        return training.run_paths(config["model"], 0, config["dataset"], root)

    def test_train_save_reload_and_evaluate_all_models_and_datasets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for dataset in ("FB15k-237", "WN18RR"):
                for name in MODEL_NAMES:
                    with self.subTest(dataset=dataset, model=name):
                        config = tiny_config(name, dataset)
                        paths = self.run_training(root, config)
                        checkpoint = torch.load(paths["checkpoint"], weights_only=True)
                        self.assertIs(type(checkpoint["torch_version"]), str)
                        self.assertEqual(checkpoint["validation_queries"], 4)
                        metadata = json.loads(paths["config"].read_text())
                        self.assertEqual(metadata["config"], config)
                        self.assertGreaterEqual(metadata["training_seconds"], 0)
                        with patch.object(evaluation, "load_graph", tiny_graph), \
                             patch.object(evaluation, "get_device", return_value=torch.device("cpu")), \
                             patch("sys.argv", ["eval", "--model", name, "--dataset", dataset,
                                                "--seed", "0", "--split", "test",
                                                "--output-root", str(root)]):
                            evaluation.main()
                        summary = json.loads((paths["results"] / "seed0_test_summary.json").read_text())
                        self.assertEqual(summary["n_queries"], 4)
                        self.assertEqual(summary["filter_splits"], ["train", "val", "test"])
                        self.assertLess(summary["weighted_mrr_abs_difference"], 1e-12)
                        self.assertEqual(len(summary["checkpoint_sha256"]), 64)
                        with self.assertRaises(FileExistsError):
                            self.run_training(root, config)

    def test_training_survives_validation_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(evaluation, "evaluate_relations", side_effect=RuntimeError("interrupted validation")):
                with self.assertRaisesRegex(RuntimeError, "interrupted validation"):
                    self.run_training(root, tiny_config())
            paths = training.run_paths("transe", 0, output_root=root)
            restored, config = evaluation.load_checkpoint(paths["checkpoint"], torch.device("cpu"))
            self.assertEqual(restored.score_triples(SPLITS["test"]).shape, (2,))
            self.assertEqual(config["model"], "transe")

    def test_legacy_version_metadata_and_wrong_run_identity(self):
        config = tiny_config()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.pt"
            torch.save({"config": config, "seed": 0, "num_entities": 5, "num_relations": 2,
                        "torch_version": torch.torch_version.TorchVersion("2.12.0"),
                        "model_state_dict": build_model(config, 5, 2).state_dict()}, path)
            evaluation.load_checkpoint(path, torch.device("cpu"), expected_model="transe", expected_seed=0)
            with self.assertRaisesRegex(ValueError, "seed"):
                evaluation.load_checkpoint(path, torch.device("cpu"), expected_seed=1)
            with self.assertRaisesRegex(ValueError, "model"):
                evaluation.load_checkpoint(path, torch.device("cpu"), expected_model="rotate")

    def test_windows_paths_and_pilot_isolation(self):
        self.assertEqual(normalize_dataset_name(None, "data\\WN18RR"), "WN18RR")
        self.assertNotEqual(training.run_paths("transe", 0)["checkpoint"], Path("checkpoints/transe_seed0.pt"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text("dataset_dir: data\\WN18RR\n")
            self.assertEqual(training.load_config(path)["dataset_dir"], "data/WN18RR")

    def test_overlapping_wordnet_masks_are_rejected(self):
        graph = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]), edge_type=torch.tensor([0, 0, 0]),
                     train_mask=torch.tensor([True, False, False]),
                     val_mask=torch.tensor([True, False, False]),
                     test_mask=torch.tensor([False, True, False]))
        with self.assertRaisesRegex(ValueError, "partition"):
            wordnet_graph_to_splits(graph)

    def test_optimistic_ties_and_pilot_use_the_same_ranks(self):
        from test_kge import TableModel
        model = TableModel(torch.ones(5, 1, 5))
        known = torch.tensor([[0, 0, 1], [0, 0, 2]])
        for cls in (evaluation.FilteredEvaluator, PilotEvaluator):
            evaluator = cls(model, known, 5)
            self.assertEqual(evaluator.ranks([[0, 0, 1]], "tail", 2), [1])
            if isinstance(evaluator, PilotEvaluator):
                self.assertEqual(evaluator.evaluate_batch([[0, 0, 1]], "tail", 2), [1])

    def test_pilot_cli_preserves_its_legacy_interface(self):
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            config = tiny_config()
            config["p_norm"] = 1
            config["checkpoint_path"] = "pilot.pt"
            Path("configs").mkdir()
            Path("configs/transe.yaml").write_text(yaml.safe_dump(config))
            torch.save({"model_state_dict": build_model(config, 5, 2).state_dict()}, "pilot.pt")
            with patch.object(pilot, "load_fb15k_237", return_value=SPLITS), \
                 patch("torch.backends.mps.is_available", return_value=False), \
                 patch("torch.cuda.is_available", return_value=False):
                pilot.main()
            import pandas as pd
            frame = pd.read_csv("relation_mrr_val.csv")
            self.assertEqual(int(frame["n_queries"].sum()), 4)


if __name__ == "__main__":
    unittest.main()
