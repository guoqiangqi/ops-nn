/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_matmul_situ_quant.cpp
 * \brief QuantMatmulSituQuant kernel entry —— **方案 B / 方案 C 可切换**。
 *
 * 两个方案的 host 契约（tiling 数据、Params 六个聚合字段的顺序与类型、GM 形参、模板参数）
 * **完全一致**，因此可以在同一套 tiling 下直接对拍与测性能，切换成本只有下面一个宏：
 *
 *   方案 C（默认）：`QuantMatmulSituQuantKernel`      —— Tensor 仓 kernel_qbmm_situ_mx_quant_c.h
 *                    block_mmad 内 ConcatN 拼带两片 GM 半带，做 **一次全宽 MMAD** 直落 concat 帧。
 *   方案 B       ：`QuantMatmulSituQuantKernelSchB`  —— Tensor 仓 kernel_qbmm_situ_mx_quant.h
 *                    走 block_mmad 既有单带路径，内核自己做 **两次半宽 MMAD**（gate / up）直落 concat 帧。
 *
 * ## 切换方法（只改下面这两行，其余代码不动）
 *
 *   走方案 C（默认）：保持 `QMSQ_USE_SCHEME_C` 那一行，取消 `QMSQ_USE_SCHEME_B` 那行的注释。
 *   走方案 B       ：把 `QMSQ_USE_SCHEME_C` 那一行注释掉，取消 `QMSQ_USE_SCHEME_B` 那行的注释。
 *
 * 两个 wrapper 头文件**同时 include**：它们只声明函数模板，未被调用时不会实例化，
 * 因此常开 include 不会带来编译开销，也避免切换时漏改 include。
 *
 * 其余约定：仅 fp8 通路；x2 为 fused 权重 [k, 2n]（左半 gate / 右半 up），ND 与 weight-NZ 均支持；
 * kernel 侧不做任何拦截，校验全部在 host 侧（situ_type 为拦截，其余为告警）。
 */
// ============================================================================
// 方案选择开关（性能对拍用）：**只需注释/取消注释下面两行之一**
//
//   方案 C（默认）：block_mmad 内 ConcatN 拼带两片 GM 半带 -> 一次全宽 MMAD
//   方案 B       ：block_mmad 走普通单带路径 -> 内核做两次半宽 MMAD
//
// 两方案 host 契约一致（problemShape.N 全宽、baseN 半宽、同一个 Situ epilogue），
// 切换不影响 tiling 数据、不影响 GM 形参、不影响模板参数，只换 BlockMmad 的 ScheduleType。
// ============================================================================
#define QMSQ_USE_SCHEME_C 1
// #define QMSQ_USE_SCHEME_B 1

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "quant_matmul_situ_quant_tiling_data.h"
#include "quant_matmul_situ_quant_tiling_key.h"
// 方案 C wrapper 与方案 B wrapper 同时包含：仅为函数模板声明，被调用才实例化
#include "quant_matmul_situ_quant.h"
#include "quant_matmul_situ_quant_sch_b.h"
#include "tensor_api/tensor.h"

namespace {
// 编译期 trans/format 到 layout 的映射：trait 偏特化，替代运行期不可用的 Std::conditional_t 组合。
template <int TPL_TRANS>
struct QmsqLayoutA;

template <>
struct QmsqLayoutA<0> {
    using Type = asc::te::nd_ext_layout_ptn;
};

template <>
struct QmsqLayoutA<1> {
    using Type = asc::te::dn_ext_layout_ptn;
};

template <int TPL_TRANS>
struct QmsqLayoutBNd;

template <>
struct QmsqLayoutBNd<0> {
    using Type = asc::te::nd_ext_layout_ptn;
};

template <>
struct QmsqLayoutBNd<1> {
    using Type = asc::te::dn_ext_layout_ptn;
};

template <int TPL_TRANS>
struct QmsqLayoutBNz;

template <>
struct QmsqLayoutBNz<0> {
    using Type = asc::te::nz_layout_ptn;
};

template <>
struct QmsqLayoutBNz<1> {
    using Type = asc::te::zn_layout_ptn;
};

} // namespace

template <int A_TRANS, int B_TRANS, int KERNEL_TYPE, int B_FORMAT>
__global__ __aicore__ void quant_matmul_situ_quant(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                  GM_ADDR x2_scale, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                                                  GM_ADDR tilingGM)
{
    AscendC::InitSocState();
    REGISTER_NONE_TILING;
    GET_TILING_DATA_WITH_STRUCT(QMSQ::QuantMatmulSituQuantTilingData, tilingData, tilingGM);

    constexpr uint64_t FULL_LOAD_MODE = (KERNEL_TYPE == 1) ? 1UL : 0UL; // 0: 不满载分块，1: A 侧满载分块
    using LayoutA = typename QmsqLayoutA<A_TRANS>::Type;
    using LayoutBNd = typename QmsqLayoutBNd<B_TRANS>::Type;
    using LayoutBNz = typename QmsqLayoutBNz<B_TRANS>::Type;
    using LayoutB = AscendC::Std::conditional_t<(B_FORMAT == 1), LayoutBNz, LayoutBNd>;

    // 方案分派：与文件头的 QMSQ_USE_SCHEME_C / QMSQ_USE_SCHEME_B 宏一一对应
#if defined(QMSQ_USE_SCHEME_B) && !defined(QMSQ_USE_SCHEME_C)
    // ---- 方案 B：两次半宽 MMAD（Tensor 仓 kernel_qbmm_situ_mx_quant.h）----
    QuantMatmulSituQuantKernelSchB<DTYPE_X1, DTYPE_X2, DTYPE_Y, LayoutA, LayoutB, asc::te::nd_ext_layout_ptn,
                                   FULL_LOAD_MODE>(x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace,
                                                   &tilingData);
#else
    // ---- 方案 C：拼带一次全宽 MMAD（Tensor 仓 kernel_qbmm_situ_mx_quant_c.h）----
    QuantMatmulSituQuantKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, LayoutA, LayoutB, asc::te::nd_ext_layout_ptn,
                               FULL_LOAD_MODE>(x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace, &tilingData);
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}
