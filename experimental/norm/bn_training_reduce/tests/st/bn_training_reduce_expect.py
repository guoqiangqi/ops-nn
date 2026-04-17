import numpy as np

def calc_expect_func(x):
    input_x = x
    
    fp32_x = input_x.astype(np.float32)
    fp32_sq_x = fp32_x * fp32_x
    
    axes = tuple(i for i in range(input_x.ndim) if i != 1)
        
    sum_res = np.sum(fp32_x, axis=axes, keepdims=True)
    sq_sum_res = np.sum(fp32_sq_x, axis=axes, keepdims=True)
    
    return [sum_res, sq_sum_res]
