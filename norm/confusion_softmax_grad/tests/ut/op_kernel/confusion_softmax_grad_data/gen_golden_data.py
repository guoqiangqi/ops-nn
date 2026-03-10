import sys
import torch
import numpy as np
from bfloat16 import bfloat16

def gen_golden_data(x_shape, x_dtype):
    x_shape = eval(x_shape)

    if x_dtype == "bfloat16":
        softmax = np.random.uniform(2, 2, x_shape).astype(bfloat16)
        grad_softmax = np.random.uniform(3, 3, x_shape).astype(bfloat16)
    else:
        softmax = np.random.uniform(2, 2, x_shape).astype(x_dtype)
        grad_softmax = np.random.uniform(3, 3, x_shape).astype(x_dtype)

    softmax.tofile("./softmax.bin")
    grad_softmax.tofile("./grad_softmax.bin")

    promote_dtype = "float32"
    softmax = softmax.astype(promote_dtype)
    grad_softmax = grad_softmax.astype(promote_dtype)

    tensor_softmax = torch.from_numpy(softmax)
    tensor_grad_softmax = torch.from_numpy(grad_softmax)

    mul0 = tensor_grad_softmax * tensor_softmax
    sum0 = torch.sum(mul0, dim=-1, keepdim=True)
    sub1 = tensor_grad_softmax - sum0
    
    res = sub1.numpy().astype(softmax.dtype)
    res.tofile("./golden_grad_x.bin")

if __name__ == "__main__":
    gen_golden_data(*sys.argv[1:])