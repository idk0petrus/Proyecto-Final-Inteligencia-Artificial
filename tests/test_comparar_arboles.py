"""Unit tests for the supervised tree-model comparison.
The small synthetic matrix is only a software fixture, never a reported project result.
"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "06_comparar_arboles.py"
spec = importlib.util.spec_from_file_location("tree_experiment", SCRIPT)
experiment = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(experiment)


class TreeExperimentTests(unittest.TestCase):
    def test_four_expected_supervised_estimators(self):
        models = experiment.make_estimators()
        self.assertEqual(set(models), {"DecisionTree", "RandomForest", "ExtraTrees", "HistGradientBoosting"})
        self.assertEqual(len(models), 4)

    def test_all_models_fit_and_predict_proba(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(72, 24)).astype(np.float32)
        y = np.array(["oleo", "acuarela", "temple"] * 24)
        X[:, 0] += np.where(y == "oleo", 2.0, np.where(y == "acuarela", -1.0, 0.0))
        for name, model in experiment.make_estimators().items():
            with self.subTest(model=name):
                if isinstance(model, HistGradientBoostingClassifier):
                    model.fit(X[:54], y[:54], sample_weight=compute_sample_weight("balanced", y[:54]))
                else:
                    model.fit(X[:54], y[:54])
                prediction = model.predict(X[54:])
                probability = model.predict_proba(X[54:])
                self.assertEqual(prediction.shape, (18,))
                self.assertEqual(probability.shape, (18, 3))
                self.assertTrue(np.isfinite(probability).all())
                self.assertGreaterEqual(accuracy_score(y[54:], prediction), 0.0)

    def test_task_splits_and_dataset_files_exist(self):
        for task in experiment.TASKS:
            df, label_col = experiment._load_task(task)
            self.assertIn(label_col, df.columns)
            self.assertEqual(set(df["split"]), {"train", "val", "test"})
            self.assertTrue(df["ruta_abs"].map(lambda p: Path(p).is_file()).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
