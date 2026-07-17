import numpy as np


def softplus_v2_grad_golden(input_gradients, input_features, **kwargs):
    beta = float(kwargs.get("beta", 1.0))
    threshold = float(kwargs.get("threshold", 20.0))
    feat = input_features.astype(np.float32)
    grad = input_gradients.astype(np.float32)
    z = beta * feat
    sigmoid_part = np.where(z >= 0,
                            1.0 / (1.0 + np.exp(-z)),
                            np.exp(z) / (1.0 + np.exp(z)))
    result = np.where(z > threshold, grad, grad * sigmoid_part)
    return [result]


__golden__ = {"kernel": {"softplus_v2_grad": "softplus_v2_grad_golden"}}
