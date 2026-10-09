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
 * \brief Ascend950 entry dispatch for Situ MX quantization.
 */

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "quant_matmul_situ_quant_tiling_data.h"
#include "quant_matmul_situ_quant_tiling_key.h"
#include "quant_matmul_situ_quant.h"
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

    QuantMatmulSituQuantKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, LayoutA, LayoutB, asc::te::nd_ext_layout_ptn,
                               FULL_LOAD_MODE>(x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace, &tilingData);
    AscendC::PipeBarrier<PIPE_ALL>();
}
