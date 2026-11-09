/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_v3_grad.cpp
 * \brief Kernel entry for MaxPoolV3Grad.
 *
 * MaxPoolV3Grad only adds attributes on top of MaxPoolGrad.  The host tiling
 * path normalizes those attributes to the common SIMT or NCHW small-kernel
 * tiling data, so the MaxPoolGrad implementations are reused as-is, including
 * their NaN-propagate max-selection semantics.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/max_pool_grad_struct.h"
#include "../pool_grad_common/arch35/max_pool_grad_simt.h"
#include "../pool_grad_common/arch35/max_pool_v3_grad_nchw_small_kernel.h"
#include "../pool_grad_common/arch35/max_pool_v3_grad_nchw_big_kernel.h"

using namespace AscendC;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData;
using namespace PoolGradNameSpace;
using MaxPoolV3GradNCHWSmallKernelNameSpace::PoolGradNCHWSmallKernelV3;
using MaxPoolV3GradNCHWBigKernelNameSpace::PoolGradNCHWBigKernelV3;

template <uint64_t KERNEL_MODE = TPL_SIMT_KERNEL, uint64_t FORMAT = TPL_NCHW_FORMAT, uint64_t INDICES_DTYPE = TPL_INT32,
          uint64_t IS_CHECK_RANGE = TPL_NO_CHECK_RANGE>
__global__ __aicore__ void max_pool_v3_grad(GM_ADDR orig_input, GM_ADDR orig_output, GM_ADDR grad, GM_ADDR out_grad,
                                            GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }

    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);

    // BIG 模式当前未配置；构建系统仍会实例化该模板组合，这里允许其编译通过，
    // 运行时 tiling 只会下发 SIMT 或 NCHW small-kernel key。
    static_assert(
        KERNEL_MODE == TPL_SIMT_KERNEL || KERNEL_MODE == TPL_NCHW_SMALL_KERNEL || KERNEL_MODE == TPL_NCHW_BIG_KERNEL,
        "MaxPoolV3Grad supports SIMT, NCHW small-kernel or reserved NCHW big-kernel mode");

    if constexpr (KERNEL_MODE == TPL_SIMT_KERNEL) {
        if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr) {
            return;
        }
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);

        if constexpr (INDICES_DTYPE == TPL_INT32) {
            MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_INPUT, int32_t, FORMAT> op(&pipe, &tilingData);
            op.Init(orig_input, orig_output, grad, out_grad, workspace);
            op.Process();
        } else {
            MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_INPUT, int64_t, FORMAT> op(&pipe, &tilingData);
            op.Init(orig_input, orig_output, grad, out_grad, workspace);
            op.Process();
        }
    } else if constexpr (KERNEL_MODE == TPL_NCHW_SMALL_KERNEL) {
        // 统一tiling模板: 大小核实现按tiling数据中的ksize在kernel入口运行时分发,
        // tiling侧DoBufferCalculate按同一阈值分流缓冲公式
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);
        const bool isBigKernel =
            tilingData.hKernel * tilingData.wKernel >= MaxPoolV3GradNCHWBigKernelNameSpace::V3_GRAD_KSIZE_THRESHOLD;

        if constexpr (IS_CHECK_RANGE == TPL_CHECK_RANGE) {
            if (isBigKernel) {
                PoolGradNCHWBigKernelV3<DTYPE_ORIG_INPUT, true> op(pipe, tilingData);
                op.Init(orig_input, orig_output, grad, out_grad);
                op.Process();
            } else {
                PoolGradNCHWSmallKernelV3<DTYPE_ORIG_INPUT, true> op(pipe, tilingData);
                op.Init(orig_input, orig_output, grad, out_grad);
                op.Process();
            }
        } else if constexpr (IS_CHECK_RANGE == TPL_NO_CHECK_RANGE) {
            if (isBigKernel) {
                PoolGradNCHWBigKernelV3<DTYPE_ORIG_INPUT, false> op(pipe, tilingData);
                op.Init(orig_input, orig_output, grad, out_grad);
                op.Process();
            } else {
                PoolGradNCHWSmallKernelV3<DTYPE_ORIG_INPUT, false> op(pipe, tilingData);
                op.Init(orig_input, orig_output, grad, out_grad);
                op.Process();
            }
        }
    }
    // TPL_NCHW_BIG_KERNEL 模式保留编译但tiling不再下发: 统一tiling模板走SMALL key,
    // 大核实现由SMALL分支内按ksize运行时分发。
}
