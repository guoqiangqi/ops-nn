# Standard Packages
import numpy
from typing import Optional, Tuple
# Third-Party Packages
import ttk
from .registry import register_input

# @register_input(["swiglu_mx_quant"])
def _swiglu_mx_quant_input(context: "ttk.UniversalTestcaseStructure") \
        -> Tuple[Tuple[Optional[numpy.ndarray], ...],
                 Tuple[Optional[numpy.ndarray], ...]]:
    input_x = context.input_arrays[0]
    group_idx = context.input_arrays[1]
    if group_idx is None:
        return (input_x,), (input_x,)
    else:
        x_shape = list(input_x.shape)
        x_dim = len(x_shape)
        max_row = 1
        for i in range (x_dim - 1):
            max_row = max_row * x_shape[i]
        group_num = group_idx.shape[0]
        group_dtype = group_idx.dtype
        group = numpy.zeros(group_num, dtype=group_dtype)

        total = 0
        for i in range (group_num):
            rand_val = numpy.random.randint(1, (max_row + 1) // 2)
            if total + rand_val <= max_row:
                group[i] = rand_val
                total += rand_val
            else:
                break
    return (input_x, group), (input_x, group)