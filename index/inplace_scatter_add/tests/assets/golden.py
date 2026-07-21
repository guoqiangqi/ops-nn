import torch
import copy
import numpy as np

__golden__ = {
    "kernel": {
        "inplace_scatter_add": "inplace_scatter_add_golden"
    }
}

def inplace_scatter_add_golden(var, indices, updates, **kwargs):
    var_t = torch.from_numpy(var).clone()
    indices_t = torch.from_numpy(indices)
    updates_t = torch.from_numpy(updates)
    var_t.index_add_(0, indices_t, updates_t)

    return var_t.numpy()