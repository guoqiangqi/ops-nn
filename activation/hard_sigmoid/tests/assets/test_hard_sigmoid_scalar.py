import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


spec = importlib.util.spec_from_file_location("hard_sigmoid_reference", Path(__file__).with_name("golden.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class HardSigmoidScalarTest(unittest.TestCase):
    def test_numpy_scalar_preserves_shape_dtype_and_value(self):
        dtypes = [np.float16, np.float32, np.int32]
        if ml_dtypes is not None:
            dtypes.append(ml_dtypes.bfloat16)
        for dtype in dtypes:
            for value in (-4, 0, 4):
                with self.subTest(dtype=dtype, value=value):
                    x = np.array(value, dtype=dtype)
                    result = module.hard_sigmoid_golden(x, alpha=0.2, beta=0.5)
                    expected = np.array(np.clip(value * 0.2 + 0.5, 0, 1), dtype=dtype)
                    self.assertIsInstance(result, np.ndarray)
                    self.assertEqual(result.shape, ())
                    self.assertEqual(result.dtype, x.dtype)
                    self.assertAlmostEqual(float(result), float(expected), delta=0.01)

    def test_matrix_noncontiguous_and_empty_inputs(self):
        samples = [np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::-1],
                   np.array([], dtype=np.float16).reshape(0, 2)]
        for x in samples:
            with self.subTest(shape=x.shape, dtype=x.dtype):
                result = module.hard_sigmoid_golden(x)
                expected = np.clip(x.astype(np.float64) / 6 + 0.5, 0, 1).astype(x.dtype)
                self.assertEqual(result.shape, x.shape)
                self.assertEqual(result.dtype, x.dtype)
                np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_scalar_torch_tensor_remains_scalar(self):
        x = torch.tensor(1.0, dtype=torch.float32)
        result = module.HardSigmoidKernelSpec.golden(x)[0]
        self.assertEqual(result.shape, ())
        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(float(result), 2 / 3, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
