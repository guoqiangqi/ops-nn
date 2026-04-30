"""
Golden implementation of SyncBatchNormGatherStatsWithCounts.

Matches the Ascend implementation at:
  ops_legacy/dynamic/sync_batch_norm_gather_stats_with_counts.py

All internal computation is done in float64 for maximum precision.
"""

import numpy as np


def _as_float64(x):
    """Cast input to float64 for high-precision internal computation."""
    return np.asarray(x, dtype=np.float64)


def sync_batch_norm_gather_stats_with_counts(
    mean_all,
    invert_std_all,
    count_all,
    mean_broadcast,
    count_sum,
    running_var,
    momentum=0.01,
    epsilon=0.00001,
):
    """
    Aggregate per-device batch-norm statistics into global statistics.

    Parameters
    ----------
    mean_all : array_like, shape (N, C)
        Local means from each device.  Axis 0 is the device dimension.
    invert_std_all : array_like, shape (N, C)
        Reciprocal of the per-device standard deviation: 1/sqrt(var_local + epsilon).
    count_all : array_like, shape (N, C)
        Number of samples used to compute each device's local statistics.
    mean_broadcast : array_like, shape (N, C)
        Global mean broadcast to every device row.
    count_sum : array_like
        Total sample count across all devices (scalar or broadcast-compatible).
    running_var : array_like
        Current running variance, typically shape (C,) or (1, C).
    momentum : float
        EMA momentum coefficient for updating running_var.
    epsilon : float
        Small constant to avoid division by zero.

    Returns
    -------
    invert_std : ndarray, shape (1, C)
        Global reciprocal standard deviation: 1/sqrt(Var_global + epsilon).
    running_var_update : ndarray
        Updated running variance via EMA.
    """
    # --- cast all inputs to float64 for internal computation ---
    mean_all = _as_float64(mean_all)
    invert_std_all = _as_float64(invert_std_all)
    count_all = _as_float64(count_all)
    mean_broadcast = _as_float64(mean_broadcast)
    count_sum = _as_float64(count_sum)
    running_var = _as_float64(running_var)

    # Step 1 – recover per-device variance from invert_std
    #   invert_std_all = 1 / sqrt(var_local + epsilon)
    #   => var_all = 1 / invert_std_all = sqrt(var_local + epsilon)
    #   => var_all_square = var_local + epsilon
    #   => original_var = var_all_square - epsilon
    var_all = 1.0 / invert_std_all
    var_all_square = var_all * var_all
    var_all_square_epsilon = var_all_square - epsilon

    # Step 2 – parallel variance merge  (Var_global = sum_i n_i*(sigma_i^2 + (mu_i-mu_global)^2) / N)
    mean_sub = mean_all - mean_broadcast
    mean_var = mean_sub * mean_sub
    mean_var_sum = var_all_square_epsilon + mean_var
    mean_var_count = mean_var_sum * count_all
    var_sum = np.sum(mean_var_count, axis=0, keepdims=True)

    # Step 3 – global reciprocal standard deviation  (output 1)
    var_sum_count = var_sum / count_sum
    var_sum_count_epsilon = var_sum_count + epsilon
    var_sqrt = np.sqrt(var_sum_count_epsilon)
    invert_std = 1.0 / var_sqrt

    # Step 4 – unbiased variance estimate  (Bessel correction N-1)
    count_sum_one = count_sum - 1.0
    unbiased_var = var_sum / count_sum_one

    # Step 5 – EMA update of running variance  (output 2)
    running_var_tmp = running_var * (1.0 - momentum)
    running_var_update_tmp = unbiased_var * momentum
    running_var_update = running_var_tmp + running_var_update_tmp

    return invert_std, running_var_update


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 3 devices, 4 channels
    rng = np.random.RandomState(42)

    N, C = 3, 4
    mean_all = rng.randn(N, C).astype(np.float32)
    invert_std_all = 1.0 / np.sqrt(rng.rand(N, C).astype(np.float32) + 0.01)
    count_all = rng.randint(10, 100, size=(N, C)).astype(np.float32)
    mean_broadcast = np.mean(mean_all, axis=0, keepdims=True).repeat(N, axis=0)
    count_sum = np.sum(count_all, axis=0, keepdims=True).astype(np.float32)
    running_var = rng.rand(C).astype(np.float32) + 0.5

    inv_std, run_var_upd = sync_batch_norm_gather_stats_with_counts(
        mean_all, invert_std_all, count_all, mean_broadcast,
        count_sum, running_var,
        momentum=0.1, epsilon=1e-5,
    )

    print("invert_std shape:", inv_std.shape)
    print("invert_std:\n", inv_std)
    print("running_var_update shape:", run_var_upd.shape)
    print("running_var_update:\n", run_var_upd)
