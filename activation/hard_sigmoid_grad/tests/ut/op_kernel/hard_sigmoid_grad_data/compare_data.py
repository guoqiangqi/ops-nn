import sys
import numpy as np

name, dtype_name = sys.argv[1:]
dtype = {"float32": np.float32, "float16": np.float16}.get(dtype_name)
if dtype is None:
    import ml_dtypes
    dtype = ml_dtypes.bfloat16
actual = np.fromfile(f"{name}_out.bin", dtype=dtype)
golden = np.fromfile(f"{name}_golden.bin", dtype=dtype)
np.testing.assert_allclose(actual.astype(np.float32), golden.astype(np.float32), rtol=1e-3, atol=1e-3)
