"""Detect incomplete runs and stale result/checkpoint combinations."""

import json
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import scripts.evaluate_kge as evaluation
import scripts.tune_kge as tuning
from scripts.check_final_runs import audit_run
from scripts.run_final_kge import commands_for_run
from scripts.tune_kge import read_finished, validate_finished
import test_kge_workflow as workflow


class FinalRunsTest(unittest.TestCase):
    def test_complete_run_and_stale_results_are_distinguished(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = workflow.tiny_config()
            selected = root / "configs/kge/transe_selected.yaml"
            selected.parent.mkdir(parents=True)
            import yaml
            selected.write_text(yaml.safe_dump(config))
            paths = workflow.KGEWorkflowTest().run_training(root, config)
            with patch.object(evaluation, "load_graph", workflow.tiny_graph), \
                 patch.object(evaluation, "get_device", return_value=torch.device("cpu")), \
                 patch("sys.argv", ["eval", "--model", "transe", "--seed", "0", "--split", "test",
                                    "--output-root", str(root)]):
                evaluation.main()
            sizes = {"val": 2, "test": 2}
            result = audit_run("FB15k-237", "transe", 0, root, root, sizes)
            self.assertTrue(result["complete"], result)
            path = paths["results"] / "seed0_test_summary.json"
            summary = json.loads(path.read_text())
            summary["checkpoint_sha256"] = "0" * 64
            path.write_text(json.dumps(summary))
            result = audit_run("FB15k-237", "transe", 0, root, root, sizes)
            self.assertFalse(result["complete"])
            self.assertTrue(result["test_results_valid"])
            self.assertTrue(any("not linked" in error for error in result["errors"]))

    def test_runner_preserves_existing_outcomes_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = commands_for_run("WN18RR", "transe", 0, root)
            self.assertEqual(len(commands), 2)
            self.assertIn("scripts.train_kge", commands[0])
            results = root / "results/kge/WN18RR/transe"
            results.mkdir(parents=True)
            (results / "seed0_test_relation_mrr.csv").write_text("existing outcome\n")
            with self.assertRaisesRegex(FileNotFoundError, "Recover"):
                commands_for_run("WN18RR", "transe", 0, root)

    def test_tuning_resume_rejects_extra_duplicate_and_invalid_trials(self):
        trials = [{"embedding_dim": 100}]
        valid = {0: {"params": json.dumps(trials[0]), "val_mrr": "0.2"}}
        validate_finished(valid, trials)
        with self.assertRaisesRegex(ValueError, "budget"):
            validate_finished({**valid, 1: valid[0]}, trials)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            validate_finished({0: {**valid[0], "val_mrr": "nan"}}, trials)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trials.csv"
            path.write_text("trial,params,val_mrr\n0,{},0.1\n0,{},0.2\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_finished(path)

    def test_completed_tuning_selects_earliest_tie_without_loading_data(self):
        from contextlib import chdir
        import yaml
        config = workflow.tiny_config()
        budget = {"trials_per_model": 2, "sampling_seed": 0, "tuning_seed": 0,
                  "grids": {"transe": {"embedding_dim": [8, 16]}}}
        trials = tuning.sample_trials(budget["grids"]["transe"], 2, 0)
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            directory = Path("results/tuning/transe")
            directory.mkdir(parents=True)
            with (directory / "trials.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["trial", "params", "val_mrr"])
                writer.writeheader()
                for index in (1, 0):
                    writer.writerow({"trial": index, "params": json.dumps(trials[index]), "val_mrr": .2})
            with patch.object(tuning, "load_config", side_effect=[budget, config]), \
                 patch.object(tuning, "get_device", return_value=torch.device("cpu")), \
                 patch.object(tuning, "load_graph", side_effect=AssertionError("Unexpected data loading")), \
                 patch("sys.argv", ["tune", "--model", "transe"]):
                tuning.main()
            selected = yaml.safe_load(Path("configs/kge/transe_selected.yaml").read_text())
            self.assertEqual(selected["embedding_dim"], trials[0]["embedding_dim"])
            self.assertTrue((directory / "budget.json").exists())


if __name__ == "__main__":
    unittest.main()
