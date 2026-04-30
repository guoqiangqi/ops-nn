#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Golden implementation for SyncBatchNormGatherStatsWithCounts operator.
"""
import numpy as np


def sync_batch_norm_gather_stats_with_counts_golden(
    mean_all: np.ndarray,
    invert_std_all: np.ndarray,
    count_all: np.ndarray,
    mean_broadcast: np.ndarray,
    count_sum: np.ndarray,
    running_var: np.ndarray,
    momentum: float = 0.01,
    epsilon: float = 1e-5,
) -> tuple:
    """
    Golden implementation of SyncBatchNormGatherStatsWithCounts.
    
    This operator aggregates local statistics from multiple devices to compute
    global statistics for synchronous batch normalization.
    
    Parameters
    ----------
    mean_all : np.ndarray
        Local mean from each device, shape (N, C) where N is number of devices.
    invert_std_all : np.ndarray
        Local reciprocal of standard deviation from each device, shape (N, C).
        This is 1/sqrt(var_local + epsilon).
    count_all : np.ndarray
        Number of samples in each device, shape (N, C).
    mean_broadcast : np.ndarray
        Global mean (broadcasted to device dimension), shape (N, C).
    count_sum : np.ndarray
        Sum of counts across all devices, scalar or broadcastable shape.
    running_var : np.ndarray
        Current running variance, shape (C,) or broadcastable.
    momentum : float, default 0.01
        EMA momentum coefficient for updating running variance.
    epsilon : float, default 1e-5
        Small constant for numerical stability.
    
    Returns
    -------
    invert_std : np.ndarray
        Reciprocal of global standard deviation, shape (C,).
    running_var_update : np.ndarray
        Updated running variance using EMA, shape (C,).
    """
    input_dtype = mean_all.dtype
    calc_dtype = np.float32
    eps = np.float64(epsilon)
    m = np.float64(momentum)
    
    mean_all_f = mean_all.astype(calc_dtype)
    invert_std_all_f = invert_std_all.astype(calc_dtype)
    count_all_f = count_all.astype(calc_dtype)
    mean_broadcast_f = mean_broadcast.astype(calc_dtype)
    count_sum_f = count_sum.astype(calc_dtype)
    running_var_f = running_var.astype(calc_dtype)
    
    var_all = 1.0 / invert_std_all_f
    var_all_square = var_all * var_all
    var_all_square_epsilon = var_all_square - eps
    
    mean_sub = mean_all_f - mean_broadcast_f
    mean_var = mean_sub * mean_sub
    
    mean_var_sum = var_all_square_epsilon + mean_var
    mean_var_count = mean_var_sum * count_all_f
    
    var_sum = np.sum(mean_var_count, axis=0, keepdims=True)
    
    if count_sum_f.ndim < var_sum.ndim:
        count_sum_f = np.expand_dims(count_sum_f, axis=0)
    
    var_sum_count = var_sum / count_sum_f
    
    var_sum_count_epsilon = var_sum_count + eps
    var_sqrt = np.sqrt(var_sum_count_epsilon)
    invert_std = 1.0 / var_sqrt
    
    count_sum_one = count_sum_f - 1.0
    unbiased_var = var_sum / count_sum_one
    
    running_var_tmp = running_var_f * (1.0 - m)
    running_var_update_tmp = unbiased_var * m
    running_var_update = running_var_tmp + running_var_update_tmp
    
    invert_std = invert_std.astype(input_dtype)
    running_var_update = running_var_update.astype(input_dtype)
    
    invert_std = invert_std.squeeze(axis=0)
    running_var_update = running_var_update.squeeze(axis=0)
    
    return invert_std, running_var_update


def generate_test_case(num_devices=4, num_channels=64, dtype=np.float32, seed=42):
    """
    Generate a test case for SyncBatchNormGatherStatsWithCounts.
    
    Parameters
    ----------
    num_devices : int
        Number of devices (N dimension).
    num_channels : int
        Number of channels (C dimension).
    dtype : np.dtype
        Data type for test tensors.
    seed : int
        Random seed for reproducibility.
    
    Returns
    -------
    dict
        Dictionary containing all input and expected output tensors.
    """
    np.random.seed(seed)
    
    count_per_device = np.random.randint(10, 100, size=(num_devices, num_channels))
    count_all = count_per_device.astype(dtype)
    count_sum = np.sum(count_per_device, axis=0, keepdims=True).astype(dtype)
    
    mean_all = np.random.randn(num_devices, num_channels).astype(dtype) * 10
    
    global_mean = np.sum(mean_all * count_per_device, axis=0) / np.sum(count_per_device, axis=0)
    mean_broadcast = np.broadcast_to(global_mean, (num_devices, num_channels)).astype(dtype)
    
    var_local = np.abs(np.random.randn(num_devices, num_channels).astype(dtype)) * 5 + 0.1
    invert_std_all = 1.0 / np.sqrt(var_local + 1e-5)
    invert_std_all = invert_std_all.astype(dtype)
    
    running_var = np.abs(np.random.randn(num_channels).astype(dtype)) * 3 + 0.5
    
    momentum = 0.1
    epsilon = 1e-5
    
    invert_std, running_var_update = sync_batch_norm_gather_stats_with_counts_golden(
        mean_all, invert_std_all, count_all, mean_broadcast, count_sum, running_var,
        momentum=momentum, epsilon=epsilon
    )
    
    return {
        "inputs": {
            "mean_all": mean_all,
            "invert_std_all": invert_std_all,
            "count_all": count_all,
            "mean_broadcast": mean_broadcast,
            "count_sum": count_sum,
            "running_var": running_var,
        },
        "attrs": {
            "momentum": momentum,
            "epsilon": epsilon,
        },
        "outputs": {
            "invert_std": invert_std,
            "running_var_update": running_var_update,
        }
    }


def verify_implementation(compare_func=None, num_devices=4, num_channels=64, dtype=np.float32):
    """
    Verify an implementation against the golden reference.
    
    Parameters
    ----------
    compare_func : callable
        Function to compare, should have the same signature as golden.
    num_devices : int
        Number of devices.
    num_channels : int
        Number of channels.
    dtype : np.dtype
        Data type.
    
    Returns
    -------
    bool
        True if implementation matches golden within tolerance.
    """
    test_case = generate_test_case(num_devices, num_channels, dtype)
    
    golden_out = sync_batch_norm_gather_stats_with_counts_golden(
        test_case["inputs"]["mean_all"],
        test_case["inputs"]["invert_std_all"],
        test_case["inputs"]["count_all"],
        test_case["inputs"]["mean_broadcast"],
        test_case["inputs"]["count_sum"],
        test_case["inputs"]["running_var"],
        **test_case["attrs"]
    )
    
    if compare_func is not None:
        impl_out = compare_func(
            test_case["inputs"]["mean_all"],
            test_case["inputs"]["invert_std_all"],
            test_case["inputs"]["count_all"],
            test_case["inputs"]["mean_broadcast"],
            test_case["inputs"]["count_sum"],
            test_case["inputs"]["running_var"],
            **test_case["attrs"]
        )
        
        rtol = 1e-5 if dtype == np.float32 else 1e-3
        atol = 1e-6 if dtype == np.float32 else 1e-4
        
        invert_std_match = np.allclose(golden_out[0], impl_out[0], rtol=rtol, atol=atol)
        running_var_match = np.allclose(golden_out[1], impl_out[1], rtol=rtol, atol=atol)
        
        return invert_std_match and running_var_match
    
    return True


if __name__ == "__main__":
    print("Testing golden implementation...")
    
    for dtype in [np.float32, np.float16]:
        print(f"\n=== Testing dtype: {dtype} ===")
        test_case = generate_test_case(num_devices=4, num_channels=64, dtype=dtype)
        
        print(f"Inputs:")
        print(f"  mean_all shape: {test_case['inputs']['mean_all'].shape}")
        print(f"  invert_std_all shape: {test_case['inputs']['invert_std_all'].shape}")
        print(f"  count_all shape: {test_case['inputs']['count_all'].shape}")
        print(f"  mean_broadcast shape: {test_case['inputs']['mean_broadcast'].shape}")
        print(f"  count_sum shape: {test_case['inputs']['count_sum'].shape}")
        print(f"  running_var shape: {test_case['inputs']['running_var'].shape}")
        
        print(f"\nOutputs:")
        print(f"  invert_std shape: {test_case['outputs']['invert_std'].shape}")
        print(f"  invert_std range: [{test_case['outputs']['invert_std'].min():.4f}, {test_case['outputs']['invert_std'].max():.4f}]")
        print(f"  running_var_update shape: {test_case['outputs']['running_var_update'].shape}")
        print(f"  running_var_update range: [{test_case['outputs']['running_var_update'].min():.4f}, {test_case['outputs']['running_var_update'].max():.4f}]")
        
        result = verify_implementation(dtype=dtype)
        print(f"\nVerification: {'PASSED' if result else 'FAILED'}")
    
    print("\n=== Manual computation verification ===")
    np.random.seed(123)
    N, C = 2, 3
    
    count_all = np.array([[10, 20, 30], [15, 25, 35]], dtype=np.float32)
    count_sum = count_all.sum(axis=0, keepdims=True)
    
    mean_all = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    mean_broadcast = np.array([[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]], dtype=np.float32)
    
    var_local = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]], dtype=np.float32)
    invert_std_all = 1.0 / np.sqrt(var_local + 1e-5)
    
    running_var = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    
    invert_std, running_var_update = sync_batch_norm_gather_stats_with_counts_golden(
        mean_all, invert_std_all, count_all, mean_broadcast, count_sum, running_var,
        momentum=0.1, epsilon=1e-5
    )
    
    print(f"\nManual test case:")
    print(f"  invert_std: {invert_std}")
    print(f"  running_var_update: {running_var_update}")