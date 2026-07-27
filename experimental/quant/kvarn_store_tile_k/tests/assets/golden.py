import numpy as np


__golden__ = {
    "kernel": {
        "KvarnStoreTileKKernel": "kvarn_store_tile_k_golden",
    }
}


def _validate_input(k_tile_rotated, bits, sinkhorn_iters):
    if not isinstance(k_tile_rotated, np.ndarray) or k_tile_rotated.ndim != 3:
        raise ValueError("k_tile_rotated must be a rank-3 numpy array")
    if k_tile_rotated.shape[1] not in (128, 256) or k_tile_rotated.shape[2] != 128:
        raise ValueError("k_tile_rotated must have shape [N, D, 128] with D equal to 128 or 256")
    if k_tile_rotated.shape[0] <= 0:
        raise ValueError("k_tile_rotated must contain at least one tile")
    if bits not in (2, 4):
        raise ValueError("bits must be 2 or 4")
    if sinkhorn_iters < 0:
        raise ValueError("sinkhorn_iters must be non-negative")


def _pack_quantized(q, bits):
    pack = 8 // bits
    packed = np.zeros((q.shape[0], q.shape[1], q.shape[2] // pack), dtype=np.uint8)
    for pack_idx in range(pack):
        packed |= np.left_shift(q[:, :, pack_idx::pack], np.uint8(pack_idx * bits))
    return packed


def kvarn_store_tile_k_golden(k_tile_rotated, bits=2, sinkhorn_iters=16, **kwargs):
    """Independent CPU golden for the KVarN store-tile transform."""
    del kwargs
    _validate_input(k_tile_rotated, bits, sinkhorn_iters)
    tile = k_tile_rotated.astype(np.float32, copy=False)
    tile_count, tile_d, tile_g = tile.shape

    log_s_col = np.zeros((tile_count, 1, tile_g), dtype=np.float32)
    log_s_row = np.zeros((tile_count, tile_d, 1), dtype=np.float32)

    def imbalance(current):
        col_std = np.std(current, axis=1, ddof=1)
        row_std = np.std(current, axis=2, ddof=1)
        col_ratio = np.max(col_std, axis=1) / np.maximum(np.min(col_std, axis=1), 1.0e-8)
        row_ratio = np.max(row_std, axis=1) / np.maximum(np.min(row_std, axis=1), 1.0e-8)
        return col_ratio + row_ratio

    cur = tile / np.exp(log_s_col) / np.exp(log_s_row)
    imb_best = imbalance(cur)
    sc_best = np.exp(log_s_col).copy()
    sr_best = np.exp(log_s_row).copy()

    for _ in range(sinkhorn_iters):
        col_std = np.clip(np.std(cur, axis=1, keepdims=True, ddof=1), 1.0e-3, 1.0e3)
        log_s_col = np.clip(log_s_col + np.log(col_std), -0.3, 10.0)
        cur = tile / np.exp(log_s_col) / np.exp(log_s_row)
        row_std = np.clip(np.std(cur, axis=2, keepdims=True, ddof=1), 1.0e-3, 1.0e3)
        log_s_row = np.clip(log_s_row + np.log(row_std), -0.3, 10.0)
        cur = tile / np.exp(log_s_col) / np.exp(log_s_row)

        imb = imbalance(cur)
        better = imb <= imb_best
        mask = better[:, None, None]
        sc_best = np.where(mask, np.exp(log_s_col), sc_best)
        sr_best = np.where(mask, np.exp(log_s_row), sr_best)
        imb_best = np.where(better, imb, imb_best)

    balanced = tile / sc_best / sr_best
    lo = np.min(balanced, axis=2, keepdims=True)
    hi = np.max(balanced, axis=2, keepdims=True)
    scale = np.maximum((hi - lo) / ((1 << bits) - 1), 1.0e-10)
    q = np.rint((balanced - lo) / scale).clip(0, (1 << bits) - 1).astype(np.uint8)
    q_packed = _pack_quantized(q, bits)

    return (
        q_packed,
        (sr_best * scale).squeeze(2).astype(np.float16),
        (sr_best * lo).squeeze(2).astype(np.float16),
        sc_best.squeeze(1).astype(np.float16),
    )
