import unittest

from scripts.compare_final_candidates import _choose_simple_within_five_percent


class FinalComparisonTests(unittest.TestCase):
    def test_prefers_simpler_candidate_within_five_percent(self):
        metrics = {
            "simple": {"overall": {"mae_cm": 10.0}},
            "complex": {"overall": {"mae_cm": 9.8}},
        }

        selected, close = _choose_simple_within_five_percent(
            metrics,
            {"simple": 0, "complex": 1},
        )

        self.assertEqual(selected, "simple")
        self.assertEqual(set(close), {"simple", "complex"})

    def test_selects_lower_mae_outside_five_percent(self):
        metrics = {
            "simple": {"overall": {"mae_cm": 10.6}},
            "complex": {"overall": {"mae_cm": 10.0}},
        }

        selected, close = _choose_simple_within_five_percent(
            metrics,
            {"simple": 0, "complex": 1},
        )

        self.assertEqual(selected, "complex")
        self.assertEqual(close, ["complex"])


if __name__ == "__main__":
    unittest.main()
