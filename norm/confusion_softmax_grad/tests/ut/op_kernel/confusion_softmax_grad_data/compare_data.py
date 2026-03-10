import sys

import numpy as np
from bfloat16 import bfloat16

def compare_data(grad_x_dtype):
    if grad_x_dtype == "bfloat16":
        grad_x = np.fromfile("./grad_x.bin", bfloat16).astype(np.float32)
        golden_grad_x = np.fromfile("./golden_grad_x.bin", bfloat16).astype(np.float32)
    else:
        grad_x = np.fromfile("./grad_x.bin", grad_x_dtype)
        golden_grad_x = np.fromfile("./golden_grad_x.bin", grad_x_dtype)

    check_golden = np.allclose(grad_x, golden_grad_x, 0.005, 0.005)
    if not check_golden:
        raise RuntimeError("grad_x compare failed")

if __name__ == "__main__":
    compare_data(*sys.argv[1:])