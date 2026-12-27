import unittest

from src.evaluate import calculate_metrics, report_metrics


class MetricsTests(unittest.TestCase):
    def test_known_absolute_errors(self):
        result = calculate_metrics([10, 10, 10, 10], [11, 11, 11, 19])
        self.assertEqual(result["mae_cm"], 3.0)
        self.assertAlmostEqual(result["rmse_cm"], 4.58, places=2)

    def test_metrics_include_requested_error_statistics(self):
        result = calculate_metrics([10, 20], [11, 18])
        self.assertAlmostEqual(result["mape_percent"], 10.0)
        self.assertEqual(result["within_10_percent"], 1.0)
        self.assertEqual(result["bias_cm"], -0.5)
        self.assertAlmostEqual(result["error_std_cm"], 1.5)
        self.assertEqual(result["median_absolute_error_cm"], 1.5)

    def test_report_groups_by_dbh_and_condition(self):
        result = report_metrics(
            [5, 15, 25],
            [6, 15, 23],
            [{"Lighting": "dim"}, {"Lighting": "normal"}, {"Lighting": "normal"}],
            [
                {"name": "<10", "min": 0, "max": 10},
                {"name": "10-<20", "min": 10, "max": 20},
                {"name": "20-<30", "min": 20, "max": 30},
            ],
            site_labels=["A", "B", "B"],
        )
        self.assertEqual(result["by_dbh_band"]["<10"]["n"], 1)
        self.assertEqual(result["by_condition"]["Lighting"]["normal"]["n"], 2)
        self.assertEqual(result["by_site"]["B"]["n"], 2)

    def test_mape_rejects_zero_truth(self):
        with self.assertRaises(ValueError):
            calculate_metrics([0], [1])


if __name__ == "__main__":
    unittest.main()
