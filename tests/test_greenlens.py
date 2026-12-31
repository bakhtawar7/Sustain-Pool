import unittest
from unittest.mock import patch

from src.data import greenlens


class GuardedRow:
    def __init__(self, values, allowed_indices):
        self.values = values
        self.allowed_indices = allowed_indices

    def __getitem__(self, index):
        if index not in self.allowed_indices:
            raise AssertionError(f"Unexpected access to workbook column {index}")
        return self.values[index]


class FakeSheet:
    def __init__(self, rows):
        self.rows = rows

    def iter_rows(self, **kwargs):
        return iter(self.rows)


class FakeWorkbook:
    def close(self):
        pass


class TrainingLabelFilterTests(unittest.TestCase):
    def test_sample_id_filter_runs_before_reading_other_label_columns(self):
        training_row = GuardedRow(
            [1, "training", "country", 20.0, "condition"],
            set(range(5)),
        )
        excluded_row = GuardedRow([999], {0})
        sheet = FakeSheet([excluded_row, training_row])
        indices = {
            "Index": 0,
            "Site": 1,
            "Country": 2,
            "DBH": 3,
            "Condition": 4,
        }
        config = {
            "columns": {
                "sample_id": "Index",
                "group": "Site",
                "country": "Country",
                "dbh": "DBH",
                "conditions": ["Condition"],
                "integer_conditions": [],
            },
            "split": {"holdout_site": "excluded"},
        }

        with patch.object(
            greenlens,
            "_workbook_and_sheet",
            return_value=(FakeWorkbook(), sheet),
        ):
            with patch.object(
                greenlens,
                "_column_indices",
                return_value=([], indices),
            ):
                records = greenlens.read_label_records(
                    config,
                    sample_ids={1},
                )

        self.assertEqual([record["sample_id"] for record in records], [1])
        self.assertEqual(records[0]["dbh"], 20.0)


if __name__ == "__main__":
    unittest.main()
