import unittest
from unittest.mock import patch

import pandas as pd

from src.preprocessing.missing_handler import prepare_numeric_data
from src.services.model_service import train_baseline


class TrainBaselineTests(unittest.TestCase):
    def test_examples_preserve_labels_and_limit_display_without_limiting_scoring(self):
        training_labels = ["yes"] * 6 + ["no"] * 6
        validation_labels = ["yes"] * 10 + ["no", "no"]
        data = pd.DataFrame({
            "feature": ([0] * 6 + [1] * 6) * 2,
            "target": training_labels + validation_labels,
        })

        def split(labeled, **kwargs):
            return labeled.iloc[:12], labeled.iloc[12:]

        with patch("src.services.model_service.train_test_split", side_effect=split):
            result = train_baseline(data, target_index=1)

        self.assertEqual(result["validation_rows"], 12)
        self.assertEqual(result["prediction_examples"], [{"Actual": "yes", "Predicted": "yes"}] * 6
                         + [{"Actual": "yes", "Predicted": "no"}] * 4)
        self.assertAlmostEqual(result["score"], 8 / 12)

    def test_baseline_learns_from_training_targets_and_scores_on_held_out_rows(self):
        cases = (
            (["yes", "yes", "yes", "no", "no", "no", "no"], 0.0),
            ([1, 2, 3, 4, 20, 30, 40], 27.5),
        )
        for targets, expected_score in cases:
            with self.subTest(targets=targets):
                data = pd.DataFrame({"feature": range(len(targets)), "target": targets})

                def split(labeled, **kwargs):
                    return labeled.iloc[:4], labeled.iloc[4:]

                with patch("src.services.model_service.train_test_split", side_effect=split):
                    result = train_baseline(data, target_index=1)

                self.assertEqual(result["baseline_score"], expected_score)
                self.assertEqual(result["validation_rows"], 3)

    def test_imputation_uses_only_labeled_training_rows(self):
        data = pd.DataFrame({
            "price": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000, 2000],
            "sales": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, None],
        })

        with patch("src.services.model_service.prepare_numeric_data", wraps=prepare_numeric_data) as prepare:
            result = train_baseline(data, target_index=1)

        training, held_out, target, _ = prepare.call_args.args
        self.assertTrue(training.index.intersection(held_out.index).empty)
        self.assertTrue(training[target].notna().all())
        self.assertTrue(held_out[target].notna().all())
        self.assertEqual(result["training_rows"], 8)
        self.assertEqual(result["validation_rows"], 2)
        self.assertEqual(result["excluded_rows"], 1)
        self.assertEqual(result["metric"], "Mean absolute error")
