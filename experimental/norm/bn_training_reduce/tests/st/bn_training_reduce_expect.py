import numpy as np

def calc_expect_func(x):
    """
    Calculate the expected result for BnTrainingReduce.
    
    Args:
        x (dict): Input dict representing tensor 'x', which contains:
            - 'value': numpy array
            - 'shape': tuple or list
            - 'format': string
    
    Returns:
        list of numpy arrays: [expected_sum, expected_square_sum]
    """
    if isinstance(x, dict):
        input_x = x.get("value")
        format_x = str(x.get("format", "NCHW")).upper()
    else:
        input_x = x
        format_x = "NCHW"
    
    # Cast to float32 to prevent overflow, as specified by the operator definition
    fp32_x = input_x.astype(np.float32)
    fp32_sq_x = fp32_x * fp32_x
    
    # Determine reduce axes based on the tensor format
    if format_x in ("NCHW", "NC1HWC0"):
        axes = (0, 2, 3)
    elif format_x in ("NHWC",):
        axes = (0, 1, 2)
    elif format_x in ("NCDHW",):
        axes = (0, 2, 3, 4)
    elif format_x in ("NDC1HWC0",):
        axes = (0, 1, 3, 4)
    else:
        # Fallback reduction, assuming 'channels' are not reduced (usually axis 1)
        axes = tuple(i for i in range(input_x.ndim) if i != 1)
        
    # Calculate sum and square-sum, keeping dimensions
    sum_res = np.sum(fp32_x, axis=axes, keepdims=True)
    sq_sum_res = np.sum(fp32_sq_x, axis=axes, keepdims=True)
    
    return [sum_res, sq_sum_res]

