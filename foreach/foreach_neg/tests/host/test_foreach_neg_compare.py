import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

COMPARE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "ut"
    / "op_kernel"
    / "neg_data"
    / "compare_data.py"
)
SPEC = importlib.util.spec_from_file_location("neg_compare_data", COMPARE_SCRIPT)
COMPARE_DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE_DATA)


class ForeachNegCompareTest(unittest.TestCase):
    def compare_arrays(self, golden, output):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            golden_path = root / "case_golden.bin"
            output_path = root / "case_output.bin"
            np.asarray(golden, dtype=np.int32).tofile(golden_path)
            np.asarray(output, dtype=np.int32).tofile(output_path)
            with contextlib.redirect_stdout(io.StringIO()):
                return COMPARE_DATA.compare_data(
                    [str(golden_path)], [str(output_path)], "int32"
                )

    def test_rejects_broadcastable_truncated_output(self):
        self.assertFalse(self.compare_arrays([7, 7], [7]))

    def test_rejects_output_with_extra_elements(self):
        self.assertFalse(self.compare_arrays([7, 7], [7, 7, 7]))

    def test_accepts_matching_arrays(self):
        self.assertTrue(self.compare_arrays([7, 9], [7, 9]))

    def test_rejects_values_that_differ(self):
        self.assertFalse(self.compare_arrays([7, 9], [7, 8]))


if __name__ == "__main__":
    unittest.main()
