/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include <cstdint>
#include <limits>
#include "../op_kernel/max_pool2d_with_mask_backward_tiling_data.h"
namespace maxpool_backward {
inline bool Multiply(int64_t a, int64_t b, int64_t& out)
{
    if (a <= 0 || b <= 0 || a > INT64_MAX / b) return false;
    out = a * b;
    return true;
}
inline int64_t FloorDiv(int64_t a, int64_t b)
{
    return a / b - (a % b < 0);
}
inline bool OutputDim(int64_t in, int64_t k, int64_t s, int64_t p, bool ceil, int64_t& out)
{
    if (in <= 0 || k <= 0 || s <= 0 || p < 0 || p > k || p > (INT64_MAX - in) / 2) return false;
    const int64_t a = in + 2 * p - k;
    out = FloorDiv(a, s);
    if (ceil && a % s != 0) ++out;
    if (out == INT64_MAX) return false;
    ++out;
    if (ceil && out > 0 && out - 1 >= ((in + p) / s + ((in + p) % s != 0))) --out;
    // Reject an all-padding first or last window. Interior starts are monotonic.
    if (out <= 0 || p >= k || out - 1 > INT64_MAX / s || (out - 1) * s >= in + p) return false;
    return true;
}
inline bool Geometry(const int64_t* x, const int64_t* g, const int64_t* m,
    const int64_t* k, const int64_t* s, const int64_t* p, const int64_t* d,
    bool ceil, MaxPool2dWithMaskBackwardTilingData& t)
{
    for (int i = 0; i < 4; ++i) if (x[i] <= 0 || g[i] <= 0 || m[i] <= 0) return false;
    if (d[0] != 1 || d[1] != 1 || x[0] != g[0] || x[1] != g[1]) return false;
    t.inputHeight = x[2]; t.inputWidth = x[3];
    t.kernelH = k[0]; t.kernelW = k[1]; t.strideH = s[0]; t.strideW = s[1];
    t.padH = p[0]; t.padW = p[1];
    if (!OutputDim(x[2], k[0], s[0], p[0], ceil, t.outputHeight) ||
        !OutputDim(x[3], k[1], s[1], p[1], ceil, t.outputWidth) ||
        g[2] != t.outputHeight || g[3] != t.outputWidth) return false;
    int64_t total, outputs, kernel, maskWidth, bytes;
    if (!Multiply(x[0], x[1], t.planes) || !Multiply(x[2], x[3], t.inputSpatial) ||
        t.inputSpatial > INT32_MAX || !Multiply(g[2], g[3], t.outputSpatial) ||
        !Multiply(t.planes, t.inputSpatial, total) || total > INT64_MAX / 4 ||
        !Multiply(t.planes, t.outputSpatial, outputs) || outputs > INT64_MAX / 4 ||
        !Multiply(k[0], k[1], kernel) || t.outputSpatial > INT64_MAX - 15) return false;
    if (!Multiply((t.outputSpatial + 15) / 16 + 1, 32, maskWidth) ||
        !Multiply(kernel, maskWidth, bytes) || !Multiply(bytes, t.planes, bytes)) return false;
    return m[0] == x[0] && m[1] == x[1] && m[2] == kernel && m[3] == maskWidth && bytes >= 4 * outputs;
}
}
