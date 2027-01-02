import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from src.features.dataset_paths import observation_path
from src.evaluation.validate_dataset import TARGETS, check_labels, validate


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.table = pd.DataFrame([[0, .5, 1] * 3], columns=TARGETS)
        self.table["ID"] = "case"
        self.table["sequence_path"] = "inputs/case.npz"

    def test_paths(self):
        for name in ("inputs/case.npz", r"inputs\case.npz"):
            self.assertEqual(observation_path("batch", name), Path("batch/inputs/case.npz"))
        self.assertEqual(observation_path("data/processed", r"generated\inputs\case.npz"),
                         Path("generated/inputs/case.npz"))

    def test_valid(self):
        check_labels(self.table)

    def test_bad_labels(self):
        for value in (np.nan, 2, .123, .75):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_labels(self.table.assign(risk_forward_1s=value))

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            check_labels(pd.concat([self.table, self.table]))

    def test_missing_and_malformed(self):
        with TemporaryDirectory() as tmp:
            csv = Path(tmp) / "Train.csv"
            self.table.to_csv(csv, index=False)
            with self.assertRaises(FileNotFoundError):
                validate(csv)
            (csv.parent / "inputs").mkdir()
            np.savez(csv.parent / "inputs/case.npz", rgb=np.zeros(1))
            with self.assertRaisesRegex(ValueError, "Invalid rgb"):
                validate(csv)
