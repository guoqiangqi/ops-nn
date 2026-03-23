import sys
import torch
import numpy as np
from bfloat16 import bfloat16

def gen_golden_data(x_shape, x_dtype, axes):
    x_shape = eval(x_shape)

    if x_dtype == "bfloat16":
        grad = np.random.uniform(3, 3, x_shape).astype(bfloat16)
        x1 = np.random.uniform(3, 3, x_shape).astype(bfloat16)
        x2 = np.random.uniform(3, 3, x_shape).astype(bfloat16)
    else:
        grad = np.random.uniform(2, 2, x_shape).astype(x_dtype)
        x1 = np.random.uniform(3, 3, x_shape).astype(x_dtype)
        x2 = np.random.uniform(3, 3, x_shape).astype(x_dtype)

    grad.tofile("./grad.bin")
    x1.tofile("./x1.bin")
    x2.tofile("./x2.bin")

    promote_dtype = "float32"
    grad = grad.astype(promote_dtype)
    x1 = x1.astype(promote_dtype)
    x2 = x2.astype(promote_dtype)

    tensor_grad = torch.from_numpy(grad)
    tensor_x1 = torch.from_numpy(x1)
    tensor_x2 = torch.from_numpy(x2)

    y = torch.ops.aten._softmax_backward_data(tensor_x1, tensor_grad, dim=int(axes), input_dtype=torch.float32)
    y = torch.mul(y, tensor_x2)

    y =y.numpy().astype(grad.dtype)

    y.tofile("./golden_y.bin")

if __name__ == "__main__":
    gen_golden_data(*sys.argv[1:])