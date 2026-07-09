"""Golden (expect_func) for aclnnMaxUnpool2d / aclnnMaxUnpool3d.

MaxUnpool is a pure value-scatter (reduction="none"):
    out = zeros(outShape); out[..., indices[..., i]] = self[..., i]
i.e. each input value is copied verbatim to the position given by indices, the
rest stay 0. There is NO arithmetic, so the result is bit-exact for every dtype
(including bf16). Indices in the self-test are unique per row (real max-pool
indices are unique), so put_along_axis is an unambiguous exact reference.

aot's golden_gen calls calc_* with (inputs..., attrs...) in IR order.
"""
import numpy as np


def _scatter_rows(self_arr, idx_arr, rows, l, out_len):
    out = np.zeros((rows, out_len), dtype=self_arr.dtype)
    s = self_arr.reshape(rows, l)
    ix = idx_arr.reshape(rows, l).astype(np.int64)
    np.put_along_axis(out, ix, s, axis=1)
    return out


def calc_2d(self, indices, outputSize):
    a = self
    out_h, out_w = int(outputSize[0]), int(outputSize[1])
    out_len = out_h * out_w
    if a.ndim == 3:          # C, H, W
        c, h, w = a.shape
        out = _scatter_rows(a, indices, c, h * w, out_len)
        return [out.reshape(c, out_h, out_w)]
    n, c, h, w = a.shape     # N, C, H, W
    out = _scatter_rows(a, indices, n * c, h * w, out_len)
    return [out.reshape(n, c, out_h, out_w)]


def calc_3d(self, indices, outputSize, stride=None, padding=None):
    a = self
    out_d, out_h, out_w = int(outputSize[0]), int(outputSize[1]), int(outputSize[2])
    out_len = out_d * out_h * out_w
    if a.ndim == 4:          # N, D, H, W
        n, d, h, w = a.shape
        out = _scatter_rows(a, indices, n, d * h * w, out_len)
        return [out.reshape(n, out_d, out_h, out_w)]
    n, c, d, h, w = a.shape  # N, C, D, H, W
    out = _scatter_rows(a, indices, n * c, d * h * w, out_len)
    return [out.reshape(n, c, out_d, out_h, out_w)]
