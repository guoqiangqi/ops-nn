/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file roi_pooling_simt.h
 * \brief SIMT kernel implementation for roi_pooling
 */
#ifndef ROI_POOLING_SIMT_H
#define ROI_POOLING_SIMT_H

#include <cstdint>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "simt_api/math_constants.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/vector_functions.h"
#include "roi_pooling_tiling_data.h"
#include "roi_pooling_tiling_key.h"

namespace NsRoiPooling {

using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;
constexpr int32_t ROI_COLS = 5; // [batch_idx, x1, y1, x2, y2]
constexpr int64_t ROI_POOLING_INT32_MAX = 2147483647; // INT32_MAX
constexpr uint32_t SLOT_ELEMS = 4;                    // 每槽元素数（fp32:16B / fp16:8B）

template <typename T>
__simt_callee__ __aicore__ inline float ToFloat(T val)
{
    if constexpr (std::is_same_v<T, float>) {
        return val;
    } else {
        return __half2float(val);
    }
}

template <typename T>
__simt_callee__ __aicore__ inline T FromFloat(float val)
{
    if constexpr (std::is_same_v<T, float>) {
        return val;
    } else {
        return __float2half(val);
    }
}

// ========== 辅助函数：clip 到 [0, upper] ==========
// val 和 upper 均为 int64_t：与 int64_t 的 H/W 及 float→int64 转换结果对齐。
__simt_callee__ __aicore__ inline int64_t ClipInt(int64_t val, int64_t upper)
{
    if (val < 0)
        return 0;
    if (val > upper)
        return upper;
    return val;
}

// ========== OPT-4：4 元素宽写（fp32: float4/16B；fp16: short4/8B） ==========
// 调用方保证 dst 地址按宽字对齐（槽基址 = 宽字对齐的 y 基址 + 槽号*宽字）
template <typename T>
__simt_callee__ __aicore__ inline void WideStore4(__gm__ T* dst, T v0, T v1, T v2, T v3)
{
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<__gm__ float4*>(dst) = make_float4(v0, v1, v2, v3);
    } else {
        *reinterpret_cast<__gm__ short4*>(dst) = make_short4(__half_as_short(v0), __half_as_short(v1),
                                                             __half_as_short(v2), __half_as_short(v3));
    }
}

// ========== Bin 区域 max 扫描 ==========
// 在 float 域做 max 比较，避免 half -INF 和 half > 比较的潜在问题
// bin 坐标为 IdxT（已 clip 到 [0, H]/[0, W]，安全范围由 Process 分派判据保证）
template <typename T, typename IdxT>
__simt_callee__ __aicore__ inline float ScanBinForMax(__gm__ T* x_gm, IdxT xBase, IdxT W, IdxT binY1, IdxT binY2,
                                                      IdxT binX1, IdxT binX2)
{
    // 单像素 bin 快速路径（退化/小 bin 场景常见，省去双层循环开销）
    if (binY2 - binY1 == 1 && binX2 - binX1 == 1) {
        return ToFloat(x_gm[xBase + binY1 * W + binX1]);
    }
    float maxVal = -ASCRT_INF_F; // float -INF
    for (IdxT h = binY1; h < binY2; h++) {
        IdxT rowBase = xBase + h * W;
        for (IdxT w = binX1; w < binX2; w++) {
            float val = ToFloat(x_gm[rowBase + w]);
            if (val > maxVal) {
                maxVal = val;
            }
        }
    }
    return maxVal;
}

// ========== 单个 bin 值计算（binY 行级外提后仅剩列向计算，int64 精确语义） ==========
template <typename T, typename IdxT>
__simt_callee__ __aicore__ inline float ComputeBinVal(IdxT pw, bool rowEmpty, IdxT binY1, IdxT binY2,
                                                      float binSizeW, int64_t roiStartW, int64_t W64,
                                                      __gm__ T* x_gm, IdxT xBase, IdxT W)
{
    if (rowEmpty) {
        return 0.0f;
    }
    int64_t bx1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(pw) * binSizeW)) + roiStartW, W64);
    int64_t bx2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(pw + 1) * binSizeW)) + roiStartW, W64);
    if (bx2 <= bx1) {
        return 0.0f;
    }
    return ScanBinForMax<T, IdxT>(x_gm, xBase, W, binY1, binY2, static_cast<IdxT>(bx1), static_cast<IdxT>(bx2));
}

// ========== OPT-2/3/4：槽位主循环（对齐宽写 + 槽内增量推进） ==========
// 工作项 = y 的第 slot 个 4 元素槽：[slot*4, slot*4+4)（末槽可能不足 4）
// 相邻线程槽地址连续 → warp 宽写合并；每槽 3 次除法分解 + rois/坐标外提
template <typename T, typename IdxT>
__simt_callee__ __aicore__ inline void RoiPoolingSlotLoop(IdxT totalElements, IdxT N, IdxT C, IdxT H, IdxT W,
                                                          IdxT pooledH, IdxT pooledW, float spatialScaleH,
                                                          float spatialScaleW, __gm__ T* x_gm, __gm__ T* rois_gm,
                                                          __gm__ T* y_gm, IdxT stride, IdxT tid)
{
    const IdxT pooledArea = pooledH * pooledW;
    const IdxT totalSlots = (totalElements + SLOT_ELEMS - 1) / SLOT_ELEMS;
    const IdxT CIdx = C;
    const IdxT pooledWIdx = pooledW;
    const IdxT pooledHIdx = pooledH;
    const IdxT WIdx = W;
    const IdxT xStrideC = H * W;
    const IdxT xStrideN = C * xStrideC;

    for (IdxT slot = tid; slot < totalSlots; slot += stride) {
        const IdxT j0 = slot * SLOT_ELEMS;
        IdxT jEnd = j0 + SLOT_ELEMS;
        if (jEnd > totalElements) {
            jEnd = totalElements;
        }
        // ---- 槽首状态分解：j0 → (n, c, ph, pw)，加载 rois/坐标/binY ----
        IdxT unit = j0 / pooledArea;
        IdxT rem = j0 - unit * pooledArea;
        IdxT n = unit / CIdx;
        IdxT c = unit - n * CIdx;
        IdxT ph = rem / pooledWIdx;
        IdxT pw = rem - ph * pooledWIdx;
        // OPT-3：rois 行读取（batchIdx 先读先判）
        float roiBatchF = ToFloat(rois_gm[n * ROI_COLS + 0]);
        int64_t batchIdx = static_cast<int64_t>(roiBatchF);
        bool curInvalid = batchIdx < 0 || batchIdx >= static_cast<int64_t>(N);
        // OPT-2：ROI 坐标映射（int64 精确语义）
        int64_t roiStartW = 0;
        int64_t roiStartH = 0;
        float binSizeW = 1.0f;
        float binSizeH = 1.0f;
        IdxT xBase = 0;
        if (!curInvalid) {
            float roiX1 = ToFloat(rois_gm[n * ROI_COLS + 1]);
            float roiY1 = ToFloat(rois_gm[n * ROI_COLS + 2]);
            float roiX2 = ToFloat(rois_gm[n * ROI_COLS + 3]);
            float roiY2 = ToFloat(rois_gm[n * ROI_COLS + 4]);
            int64_t roiEndW = static_cast<int64_t>(roundf(roiX2 * spatialScaleW));
            int64_t roiEndH = static_cast<int64_t>(roundf(roiY2 * spatialScaleH));
            roiStartW = static_cast<int64_t>(roundf(roiX1 * spatialScaleW));
            roiStartH = static_cast<int64_t>(roundf(roiY1 * spatialScaleH));
            int64_t roiWidth = roiEndW - roiStartW + 1;
            int64_t roiHeight = roiEndH - roiStartH + 1;
            if (roiWidth < 1) {
                roiWidth = 1;
            }
            if (roiHeight < 1) {
                roiHeight = 1;
            }
            binSizeW = static_cast<float>(roiWidth) / static_cast<float>(pooledW);
            binSizeH = static_cast<float>(roiHeight) / static_cast<float>(pooledH);
            xBase = static_cast<IdxT>(batchIdx) * xStrideN + c * xStrideC;
        }
        // 当前行 binY
        IdxT binY1 = 0;
        IdxT binY2 = 0;
        bool rowEmpty = true;
        if (!curInvalid) {
            int64_t by1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(ph) * binSizeH)) + roiStartH,
                                  static_cast<int64_t>(H));
            int64_t by2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(ph + 1) * binSizeH)) + roiStartH,
                                  static_cast<int64_t>(H));
            rowEmpty = by2 <= by1;
            binY1 = static_cast<IdxT>(by1);
            binY2 = static_cast<IdxT>(by2);
        }

        // ---- 槽内至多 4 个元素：取值 + 增量推进（推进逻辑编译期展开，无跨元素缓冲状态机） ----
        T v0 = FromFloat<T>(0.0f);
        T v1 = v0;
        T v2 = v0;
        T v3 = v0;
        {
            float val = 0.0f;
            if (!curInvalid) {
                val = ComputeBinVal<T, IdxT>(pw, rowEmpty, binY1, binY2, binSizeW, roiStartW,
                                             static_cast<int64_t>(W), x_gm, xBase, WIdx);
            }
            v0 = FromFloat<T>(val);
        }
        if (j0 + 1 < jEnd) {
            // 推进至 j0+1
            pw++;
            if (pw == pooledWIdx) {
                pw = 0;
                ph++;
                if (ph == pooledHIdx) {
                    ph = 0;
                    unit++;
                    c++;
                    if (c == CIdx) {
                        c = 0;
                        n++;
                    }
                    float rb = ToFloat(rois_gm[n * ROI_COLS + 0]);
                    batchIdx = static_cast<int64_t>(rb);
                    curInvalid = batchIdx < 0 || batchIdx >= static_cast<int64_t>(N);
                    roiStartW = 0;
                    roiStartH = 0;
                    binSizeW = 1.0f;
                    binSizeH = 1.0f;
                    xBase = 0;
                    if (!curInvalid) {
                        float rx1 = ToFloat(rois_gm[n * ROI_COLS + 1]);
                        float ry1 = ToFloat(rois_gm[n * ROI_COLS + 2]);
                        float rx2 = ToFloat(rois_gm[n * ROI_COLS + 3]);
                        float ry2 = ToFloat(rois_gm[n * ROI_COLS + 4]);
                        int64_t reW = static_cast<int64_t>(roundf(rx2 * spatialScaleW));
                        int64_t reH = static_cast<int64_t>(roundf(ry2 * spatialScaleH));
                        roiStartW = static_cast<int64_t>(roundf(rx1 * spatialScaleW));
                        roiStartH = static_cast<int64_t>(roundf(ry1 * spatialScaleH));
                        int64_t rw = reW - roiStartW + 1;
                        int64_t rh = reH - roiStartH + 1;
                        if (rw < 1) {
                            rw = 1;
                        }
                        if (rh < 1) {
                            rh = 1;
                        }
                        binSizeW = static_cast<float>(rw) / static_cast<float>(pooledW);
                        binSizeH = static_cast<float>(rh) / static_cast<float>(pooledH);
                        xBase = static_cast<IdxT>(batchIdx) * xStrideN + c * xStrideC;
                    }
                }
                rowEmpty = true;
                binY1 = 0;
                binY2 = 0;
                if (!curInvalid) {
                    int64_t by1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(ph) * binSizeH)) +
                                              roiStartH, static_cast<int64_t>(H));
                    int64_t by2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(ph + 1) * binSizeH)) +
                                              roiStartH, static_cast<int64_t>(H));
                    rowEmpty = by2 <= by1;
                    binY1 = static_cast<IdxT>(by1);
                    binY2 = static_cast<IdxT>(by2);
                }
            }
            float val = 0.0f;
            if (!curInvalid) {
                val = ComputeBinVal<T, IdxT>(pw, rowEmpty, binY1, binY2, binSizeW, roiStartW,
                                             static_cast<int64_t>(W), x_gm, xBase, WIdx);
            }
            v1 = FromFloat<T>(val);
        }
        if (j0 + 2 < jEnd) {
            pw++;
            if (pw == pooledWIdx) {
                pw = 0;
                ph++;
                if (ph == pooledHIdx) {
                    ph = 0;
                    unit++;
                    c++;
                    if (c == CIdx) {
                        c = 0;
                        n++;
                    }
                    float rb = ToFloat(rois_gm[n * ROI_COLS + 0]);
                    batchIdx = static_cast<int64_t>(rb);
                    curInvalid = batchIdx < 0 || batchIdx >= static_cast<int64_t>(N);
                    roiStartW = 0;
                    roiStartH = 0;
                    binSizeW = 1.0f;
                    binSizeH = 1.0f;
                    xBase = 0;
                    if (!curInvalid) {
                        float rx1 = ToFloat(rois_gm[n * ROI_COLS + 1]);
                        float ry1 = ToFloat(rois_gm[n * ROI_COLS + 2]);
                        float rx2 = ToFloat(rois_gm[n * ROI_COLS + 3]);
                        float ry2 = ToFloat(rois_gm[n * ROI_COLS + 4]);
                        int64_t reW = static_cast<int64_t>(roundf(rx2 * spatialScaleW));
                        int64_t reH = static_cast<int64_t>(roundf(ry2 * spatialScaleH));
                        roiStartW = static_cast<int64_t>(roundf(rx1 * spatialScaleW));
                        roiStartH = static_cast<int64_t>(roundf(ry1 * spatialScaleH));
                        int64_t rw = reW - roiStartW + 1;
                        int64_t rh = reH - roiStartH + 1;
                        if (rw < 1) {
                            rw = 1;
                        }
                        if (rh < 1) {
                            rh = 1;
                        }
                        binSizeW = static_cast<float>(rw) / static_cast<float>(pooledW);
                        binSizeH = static_cast<float>(rh) / static_cast<float>(pooledH);
                        xBase = static_cast<IdxT>(batchIdx) * xStrideN + c * xStrideC;
                    }
                }
                rowEmpty = true;
                binY1 = 0;
                binY2 = 0;
                if (!curInvalid) {
                    int64_t by1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(ph) * binSizeH)) +
                                              roiStartH, static_cast<int64_t>(H));
                    int64_t by2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(ph + 1) * binSizeH)) +
                                              roiStartH, static_cast<int64_t>(H));
                    rowEmpty = by2 <= by1;
                    binY1 = static_cast<IdxT>(by1);
                    binY2 = static_cast<IdxT>(by2);
                }
            }
            float val = 0.0f;
            if (!curInvalid) {
                val = ComputeBinVal<T, IdxT>(pw, rowEmpty, binY1, binY2, binSizeW, roiStartW,
                                             static_cast<int64_t>(W), x_gm, xBase, WIdx);
            }
            v2 = FromFloat<T>(val);
        }
        if (j0 + 3 < jEnd) {
            pw++;
            if (pw == pooledWIdx) {
                pw = 0;
                ph++;
                if (ph == pooledHIdx) {
                    ph = 0;
                    unit++;
                    c++;
                    if (c == CIdx) {
                        c = 0;
                        n++;
                    }
                    float rb = ToFloat(rois_gm[n * ROI_COLS + 0]);
                    batchIdx = static_cast<int64_t>(rb);
                    curInvalid = batchIdx < 0 || batchIdx >= static_cast<int64_t>(N);
                    roiStartW = 0;
                    roiStartH = 0;
                    binSizeW = 1.0f;
                    binSizeH = 1.0f;
                    xBase = 0;
                    if (!curInvalid) {
                        float rx1 = ToFloat(rois_gm[n * ROI_COLS + 1]);
                        float ry1 = ToFloat(rois_gm[n * ROI_COLS + 2]);
                        float rx2 = ToFloat(rois_gm[n * ROI_COLS + 3]);
                        float ry2 = ToFloat(rois_gm[n * ROI_COLS + 4]);
                        int64_t reW = static_cast<int64_t>(roundf(rx2 * spatialScaleW));
                        int64_t reH = static_cast<int64_t>(roundf(ry2 * spatialScaleH));
                        roiStartW = static_cast<int64_t>(roundf(rx1 * spatialScaleW));
                        roiStartH = static_cast<int64_t>(roundf(ry1 * spatialScaleH));
                        int64_t rw = reW - roiStartW + 1;
                        int64_t rh = reH - roiStartH + 1;
                        if (rw < 1) {
                            rw = 1;
                        }
                        if (rh < 1) {
                            rh = 1;
                        }
                        binSizeW = static_cast<float>(rw) / static_cast<float>(pooledW);
                        binSizeH = static_cast<float>(rh) / static_cast<float>(pooledH);
                        xBase = static_cast<IdxT>(batchIdx) * xStrideN + c * xStrideC;
                    }
                }
                rowEmpty = true;
                binY1 = 0;
                binY2 = 0;
                if (!curInvalid) {
                    int64_t by1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(ph) * binSizeH)) +
                                              roiStartH, static_cast<int64_t>(H));
                    int64_t by2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(ph + 1) * binSizeH)) +
                                              roiStartH, static_cast<int64_t>(H));
                    rowEmpty = by2 <= by1;
                    binY1 = static_cast<IdxT>(by1);
                    binY2 = static_cast<IdxT>(by2);
                }
            }
            float val = 0.0f;
            if (!curInvalid) {
                val = ComputeBinVal<T, IdxT>(pw, rowEmpty, binY1, binY2, binSizeW, roiStartW,
                                             static_cast<int64_t>(W), x_gm, xBase, WIdx);
            }
            v3 = FromFloat<T>(val);
        }

        // ---- 写出：整槽宽写（对齐保证），末槽不足 4 走标量 ----
        if (jEnd - j0 == SLOT_ELEMS) {
            WideStore4<T>(y_gm + j0, v0, v1, v2, v3);
        } else {
            for (IdxT j = j0; j < jEnd; j++) {
                y_gm[j] = (j == j0) ? v0 : ((j == j0 + 1) ? v1 : ((j == j0 + 2) ? v2 : v3));
            }
        }
    }
}

// ========== 对齐兜底：基线逐元素实现（访存合并标量路径，语义不变） ==========
template <typename T, typename IdxT>
__simt_callee__ __aicore__ inline void ProcessOneOutputElement(IdxT idx, IdxT N, IdxT C, IdxT H, IdxT W,
                                                               IdxT pooledH, IdxT pooledW, float spatialScaleH,
                                                               float spatialScaleW, IdxT strideC, IdxT strideN,
                                                               IdxT xStrideC, IdxT xStrideN, __gm__ T* x_gm,
                                                               __gm__ T* rois_gm, __gm__ T* y_gm)
{
    // 索引分解：idx → (n, c, ph, pw)
    IdxT n = idx / strideN;
    IdxT rem1 = idx - n * strideN;
    IdxT c = rem1 / strideC;
    IdxT rem2 = rem1 - c * strideC;
    IdxT ph = rem2 / pooledW;
    IdxT pw = rem2 - ph * pooledW;

    float roiBatchF = ToFloat(rois_gm[n * ROI_COLS + 0]);
    int64_t batchIdx = static_cast<int64_t>(roiBatchF);
    if (batchIdx < 0 || batchIdx >= static_cast<int64_t>(N)) {
        y_gm[idx] = FromFloat<T>(0.0f);
        return;
    }
    float roiX1 = ToFloat(rois_gm[n * ROI_COLS + 1]);
    float roiY1 = ToFloat(rois_gm[n * ROI_COLS + 2]);
    float roiX2 = ToFloat(rois_gm[n * ROI_COLS + 3]);
    float roiY2 = ToFloat(rois_gm[n * ROI_COLS + 4]);

    int64_t roiStartW = static_cast<int64_t>(roundf(roiX1 * spatialScaleW));
    int64_t roiStartH = static_cast<int64_t>(roundf(roiY1 * spatialScaleH));
    int64_t roiEndW = static_cast<int64_t>(roundf(roiX2 * spatialScaleW));
    int64_t roiEndH = static_cast<int64_t>(roundf(roiY2 * spatialScaleH));
    int64_t roiWidth = roiEndW - roiStartW + 1;
    int64_t roiHeight = roiEndH - roiStartH + 1;
    if (roiWidth < 1) {
        roiWidth = 1;
    }
    if (roiHeight < 1) {
        roiHeight = 1;
    }
    float binSizeW = static_cast<float>(roiWidth) / static_cast<float>(pooledW);
    float binSizeH = static_cast<float>(roiHeight) / static_cast<float>(pooledH);

    int64_t binX1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(pw) * binSizeW)) + roiStartW,
                            static_cast<int64_t>(W));
    int64_t binY1 = ClipInt(static_cast<int64_t>(floorf(static_cast<float>(ph) * binSizeH)) + roiStartH,
                            static_cast<int64_t>(H));
    int64_t binX2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(pw + 1) * binSizeW)) + roiStartW,
                            static_cast<int64_t>(W));
    int64_t binY2 = ClipInt(static_cast<int64_t>(ceilf(static_cast<float>(ph + 1) * binSizeH)) + roiStartH,
                            static_cast<int64_t>(H));
    if (binY2 <= binY1 || binX2 <= binX1) {
        y_gm[idx] = FromFloat<T>(0.0f);
        return;
    }
    IdxT xBase = static_cast<IdxT>(batchIdx) * xStrideN + c * xStrideC;
    float maxVal = ScanBinForMax<T, IdxT>(x_gm, xBase, W, static_cast<IdxT>(binY1), static_cast<IdxT>(binY2),
                                          static_cast<IdxT>(binX1), static_cast<IdxT>(binX2));
    y_gm[idx] = FromFloat<T>(maxVal);
}

template <typename T, typename IdxT>
__simt_callee__ __aicore__ inline void RoiPoolingElementLoop(IdxT totalElements, IdxT N, IdxT C, IdxT H, IdxT W,
                                                             IdxT pooledH, IdxT pooledW, float spatialScaleH,
                                                             float spatialScaleW, __gm__ T* x_gm, __gm__ T* rois_gm,
                                                             __gm__ T* y_gm, IdxT stride, IdxT tid)
{
    const IdxT strideC = pooledH * pooledW;
    const IdxT strideN = C * strideC;
    const IdxT xStrideC = H * W;
    const IdxT xStrideN = C * xStrideC;
    for (IdxT idx = tid; idx < totalElements; idx += stride) {
        ProcessOneOutputElement<T, IdxT>(idx, N, C, H, W, pooledH, pooledW, spatialScaleH, spatialScaleW, strideC,
                                         strideN, xStrideC, xStrideN, x_gm, rois_gm, y_gm);
    }
}

// ========== 主计算 VF：对齐走槽位宽写路径，未对齐走逐元素兜底 ==========
template <typename T, typename IdxT>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void OpRoiPoolingSimtKernel(
    int64_t totalElements, int64_t N, int64_t K, int64_t C, int64_t H, int64_t W, int64_t pooledH, int64_t pooledW,
    float spatialScaleH, float spatialScaleW, __gm__ T* x_gm, __gm__ T* rois_gm, __gm__ T* y_gm)
{
    const IdxT totalElems = static_cast<IdxT>(totalElements);
    const IdxT stride = static_cast<IdxT>(blockDim.x) * static_cast<IdxT>(gridDim.x);
    const IdxT tid =
        static_cast<IdxT>(blockIdx.x) * static_cast<IdxT>(blockDim.x) + static_cast<IdxT>(threadIdx.x);

    // OPT-4 对齐判据（VF 级统一分支）：y 基址按宽字对齐时槽基址恒对齐
    const bool yAligned = (reinterpret_cast<uintptr_t>(y_gm) % (SLOT_ELEMS * sizeof(T))) == 0;
    if (yAligned) {
        RoiPoolingSlotLoop<T, IdxT>(totalElems, static_cast<IdxT>(N), static_cast<IdxT>(C), static_cast<IdxT>(H),
                                    static_cast<IdxT>(W), static_cast<IdxT>(pooledH), static_cast<IdxT>(pooledW),
                                    spatialScaleH, spatialScaleW, x_gm, rois_gm, y_gm, stride, tid);
    } else {
        RoiPoolingElementLoop<T, IdxT>(totalElems, static_cast<IdxT>(N), static_cast<IdxT>(C), static_cast<IdxT>(H),
                                       static_cast<IdxT>(W), static_cast<IdxT>(pooledH), static_cast<IdxT>(pooledW),
                                       spatialScaleH, spatialScaleW, x_gm, rois_gm, y_gm, stride, tid);
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y, GM_ADDR workspace,
                               GM_ADDR tiling, const RoiPoolingTilingData* tilingData)
{
    __gm__ T* x_gm = (__gm__ T*)x;
    __gm__ T* rois_gm = (__gm__ T*)rois;
    __gm__ T* y_gm = (__gm__ T*)y;
    // roi_actual_num 本算子未使用（保留接口对齐），不取地址
    (void)roi_actual_num;
    (void)workspace;
    (void)tiling;
    // OPT-1 索引降位判据（int64 精确计算）：
    //   xTotal/yTotal 界定所有 x/y 访存偏移；K*ROI_COLS 界定 rois 偏移（n*5+4 ≤ 5K-1）；
    //   yTotal 收紧 3：槽位循环中 j0+SLOT_ELEMS 与 totalElements+SLOT_ELEMS-1 不得越 int32 界
    const int64_t xTotal = tilingData->N * tilingData->C * tilingData->H * tilingData->W;
    const bool int32Safe = (xTotal <= ROI_POOLING_INT32_MAX - 3) &&
                           (tilingData->totalElements <= ROI_POOLING_INT32_MAX - 3) &&
                           (tilingData->K * ROI_COLS <= ROI_POOLING_INT32_MAX);
    if (int32Safe) {
        asc_vf_call<OpRoiPoolingSimtKernel<T, int32_t>>(
            dim3(THREAD_NUM), tilingData->totalElements, tilingData->N, tilingData->K, tilingData->C, tilingData->H,
            tilingData->W, tilingData->pooledH, tilingData->pooledW, tilingData->spatialScaleH,
            tilingData->spatialScaleW, x_gm, rois_gm, y_gm);
    } else {
        asc_vf_call<OpRoiPoolingSimtKernel<T, int64_t>>(
            dim3(THREAD_NUM), tilingData->totalElements, tilingData->N, tilingData->K, tilingData->C, tilingData->H,
            tilingData->W, tilingData->pooledH, tilingData->pooledW, tilingData->spatialScaleH,
            tilingData->spatialScaleW, x_gm, rois_gm, y_gm);
    }
}

} // namespace NsRoiPooling

#endif
