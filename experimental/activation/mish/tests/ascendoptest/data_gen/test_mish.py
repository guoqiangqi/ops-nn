import torch
import torch.nn as nn
import numpy as np
from ml_dtypes import bfloat16

softplus = nn.Softplus(beta=1.0, threshold=20)

def mish(x):
    # return x * tf.tanh(tf.math.softplus(x))
    if(x.dtype == np.float32):
        input_x = torch.from_numpy(x)

        tmp1 = softplus(input_x)
        mish = input_x * torch.tanh(tmp1)
        return mish.numpy()
    if(x.dtype == bfloat16):
        print("bfloat16")
        input_x = torch.from_numpy(x.astype(np.float32))
        tmp1 = softplus(input_x)
        mish = input_x * torch.tanh(tmp1)
        return mish.numpy().astype(bfloat16)
    if(x.dtype == np.float16):
        print("float16")
        input_x = torch.from_numpy(x.astype(np.float32))
        tmp1 = softplus(input_x)
        mish = input_x * torch.tanh(tmp1)
        return mish.numpy().astype(np.float16)


def mish_test(x):
    res = mish(x)
    return res


def calc_expect_func(x): 
    #res = mish_test(x["value"])
    res = mish_test(x)
    return [res]
