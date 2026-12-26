import unittest

from src.data.splits import build_splits


class SplitTests(unittest.TestCase):
    def test_site_holdout_and_leave_one_site_out_folds(self):
        sites = [
            ("Test Site", "China", 2),
            ("Site A", "China", 3),
            ("Site B", "Thailand", 4),
            ("Site C", "Canada", 5),
            ("Site D", "Thailand", 6),
        ]
        rows = []
        sample_id = 0
        for site, country, count in sites:
            for _ in range(count):
                rows.append(
                    {"sample_id": sample_id, "site": site, "country": country}
                )
                sample_id += 1
        config = {
            "split": {
                "holdout_site": "Test Site",
                "expected_holdout_samples": 2,
                "expected_holdout_fraction": 0.1,
                "cv_folds": 4,
                "seed": 42,
            }
        }
        result = build_splits(config, rows)
        test_rows = [row for row in result if row["split"] == "test"]
        train_rows = [row for row in result if row["split"] == "train"]
        self.assertEqual(len(test_rows), 2)
        self.assertEqual({row["site"] for row in test_rows}, {"Test Site"})
        self.assertEqual(
            {row["site"] for row in train_rows},
            {"Site A", "Site B", "Site C", "Site D"},
        )
        self.assertEqual({row["fold"] for row in train_rows}, {1, 2, 3, 4})
        self.assertEqual(
            {row["country"] for row in test_rows},
            {row["country"] for row in train_rows if row["country"] == "China"},
        )


if __name__ == "__main__":
    unittest.main()
