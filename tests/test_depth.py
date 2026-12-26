import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.depth import load_depth_file


class DepthMapTests(unittest.TestCase):
    def test_rows_are_placed_by_xy_in_depth_and_confidence_maps(self):
        rows = np.array(
            [
                [1, 1, 4.0, 0.8],
                [0, 0, 1.0, 0.2],
                [1, 0, 2.0, 0.4],
                [0, 1, 3.0, 0.6],
            ],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.txt"
            np.savetxt(path, rows, delimiter=",")
            depth, confidence = load_depth_file(path, width=2, height=2)

        np.testing.assert_array_equal(depth, [[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(confidence, [[0.2, 0.4], [0.6, 0.8]])

    def test_duplicate_coordinates_are_rejected(self):
        rows = np.array(
            [
                [0, 0, 1.0, 1.0],
                [1, 0, 2.0, 1.0],
                [0, 1, 3.0, 1.0],
                [0, 1, 4.0, 1.0],
            ],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.txt"
            np.savetxt(path, rows, delimiter=",")
            with self.assertRaisesRegex(ValueError, "incomplete or has duplicate"):
                load_depth_file(path, width=2, height=2)


if __name__ == "__main__":
    unittest.main()
