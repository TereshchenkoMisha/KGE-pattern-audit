"""Checks the frozen relation folds and paired Ridge sensitivity analysis."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.compare_ridge import compare, synthetic_input
from scripts.freeze_folds import freeze_folds, validate_frozen_folds


class RidgeAnalysisTest(unittest.TestCase):
    def test_freeze_validation_accepts_crlf_and_rejects_changed_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = root / "features.csv"
            folds = root / "folds.csv"
            synthetic_input()[["relation_id", "train_count"]].to_csv(features, index=False)
            expected = freeze_folds(features, folds)
            for path in (features, folds):
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertTrue(validate_frozen_folds(features, folds).equals(expected))
            frame = pd.read_csv(features)
            frame.loc[0, "train_count"] += 1
            frame.to_csv(features, index=False)
            with self.assertRaisesRegex(ValueError, "Feature snapshot"):
                validate_frozen_folds(features, folds)

    def test_frozen_map_and_weighted_bootstrap_and_ablations(self):
        data = synthetic_input()
        with tempfile.TemporaryDirectory() as tmp:
            feature_path = Path(tmp) / "features.csv"
            fold_path = Path(tmp) / "folds.csv"
            data[["relation_id", "train_count"]].to_csv(feature_path, index=False)
            fold_map = freeze_folds(feature_path, fold_path)

        predictions, folds, metrics, ablations, ablation_rows = compare(
            data, fold_map=fold_map, run_ablations=True
        )
        self.assertEqual(len(predictions), len(data))
        self.assertTrue(predictions["relation_id"].is_unique)
        self.assertTrue(predictions["baseline_prediction"].notna().all())
        self.assertTrue(predictions["pattern_prediction"].notna().all())
        self.assertEqual(predictions.set_index("relation_id")["fold"].to_dict(),
                         fold_map.set_index("relation_id")["fold"].to_dict())
        self.assertEqual(len(folds), 5)
        self.assertEqual(len(ablations), 4)
        self.assertEqual(len(ablation_rows), 4 * len(data))
        self.assertIn("paired_abs_error_improvement", ablation_rows)
        self.assertIn("query_weighted_mae_improvement", metrics)
        self.assertIn("query_weighted_mae_improvement_ci95_low", metrics)
        self.assertEqual(metrics["bootstrap_resamples"], 10_000)

    def test_fold_freeze_rejects_duplicate_relation_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            feature_path = Path(tmp) / "features.csv"
            pd.DataFrame(
                {"relation_id": list(range(10)) + [0], "train_count": [100] * 11}
            ).to_csv(feature_path, index=False)
            with self.assertRaisesRegex(ValueError, "one row per relation_id"):
                freeze_folds(feature_path, Path(tmp) / "folds.csv")


if __name__ == "__main__":
    unittest.main()
