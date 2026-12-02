"""Regression checks for stale analysis and published checkpoint restoration."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import pandas as pd

from scripts.export_report_tables import build_tables
from scripts.verify_checkpoint_archive import sha256_file, verify_archive

REPO = Path(__file__).resolve().parents[1]


class ReportFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        for path in ["results/features/FB15k-237", "results/kge/transe",
                     "results/fb15k237_confirmatory/transe"]:
            shutil.copytree(REPO / path, self.repo / path)
        fold = "results/fb15k237_confirmatory/fold_assignment.csv"
        shutil.copy2(REPO / fold, self.repo / fold)

    def build(self):
        return build_tables(self.repo, datasets=("FB15k-237",), models=("transe",))

    def test_current_inputs_export_paired_rows_and_ablations(self):
        tables = self.build()
        self.assertEqual(len(tables["fb15k237_oof_predictions.csv"]), 223)
        self.assertEqual(len(tables["fb15k237_ablations.csv"]), 4)
        self.assertEqual(tables["fb15k237_main_results.csv"].analysis_status.iloc[0], "exploratory_rerun")

    def test_stale_seed_standard_deviation_is_rejected(self):
        path = self.repo / "results/kge/transe/test_relation_mrr_mean.csv"
        table = pd.read_csv(path)
        table.loc[0, "mrr_std"] += .01
        table.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Stale seed means.*mrr_std"):
            self.build()

    def test_stale_oof_targets_are_rejected(self):
        path = self.repo / "results/fb15k237_confirmatory/transe/predictions.csv"
        table = pd.read_csv(path)
        table.loc[0, "true_mrr"] += .01
        table.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Stale OOF targets"):
            self.build()

    def test_stale_interval_is_rejected(self):
        path = self.repo / "results/fb15k237_confirmatory/transe/metrics.json"
        metrics = json.loads(path.read_text())
        metrics["mae_improvement_ci95_low"] += .01
        path.write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "Inconsistent bootstrap"):
            self.build()

    def test_changed_frozen_fold_is_rejected(self):
        path = self.repo / "results/fb15k237_confirmatory/transe/predictions.csv"
        table = pd.read_csv(path)
        table.loc[0, "fold"] = int(table.loc[0, "fold"]) % 5 + 1
        table.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "OOF folds differ"):
            self.build()


class PublishedArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / "weights.zip"
        self.weights = {"checkpoints/final/FB15k-237/transe_seed0.pt": b"first weight",
                        "checkpoints/final/WN18RR/complex_seed0.pt": b"second weight"}
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, data in self.weights.items():
                archive.writestr(name, data)
            archive.writestr("__MACOSX/._transe_seed0.pt", b"resource fork")
            archive.writestr("checkpoints/.DS_Store", b"finder metadata")
        self.manifest = {"archive": {"bytes": self.archive.stat().st_size,
                                     "sha256": sha256_file(self.archive)},
                         "files": [{"path": name, "bytes": len(data),
                                    "sha256": hashlib.sha256(data).hexdigest()}
                                   for name, data in self.weights.items()]}
        self.output = self.root / "restored"

    def test_restore_only_verified_weights_and_keep_matching_files(self):
        result = verify_archive(self.archive, self.manifest, self.output)
        self.assertEqual(result["restored"], 2)
        self.assertEqual({p.relative_to(self.output).as_posix() for p in self.output.rglob("*") if p.is_file()}, set(self.weights))
        for name, data in self.weights.items():
            self.assertEqual((self.output / name).read_bytes(), data)
        self.assertEqual(verify_archive(self.archive, self.manifest, self.output)["already_matching"], 2)

    def test_bad_archive_hash_prevents_all_writes(self):
        broken = copy.deepcopy(self.manifest)
        broken["archive"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Archive SHA-256"):
            verify_archive(self.archive, broken, self.output)
        self.assertFalse(self.output.exists())

    def test_bad_individual_hash_prevents_all_writes(self):
        broken = copy.deepcopy(self.manifest)
        broken["files"][-1]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Incorrect weight SHA-256"):
            verify_archive(self.archive, broken, self.output)
        self.assertFalse(self.output.exists())

    def test_existing_different_model_is_preserved_before_any_extraction(self):
        name = list(self.weights)[-1]
        target = self.output / name
        target.parent.mkdir(parents=True)
        target.write_bytes(b"my other model")
        with self.assertRaises(FileExistsError):
            verify_archive(self.archive, self.manifest, self.output)
        self.assertEqual(target.read_bytes(), b"my other model")
        self.assertFalse((self.output / list(self.weights)[0]).exists())

    def test_path_escape_in_manifest_is_rejected(self):
        broken = copy.deepcopy(self.manifest)
        broken["files"][0]["path"] = "checkpoints/final/../../outside.pt"
        with self.assertRaisesRegex(ValueError, "Invalid manifest weight path"):
            verify_archive(self.archive, broken, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
