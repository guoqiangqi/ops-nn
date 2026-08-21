/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_ftrl.cpp
 * \brief ApplyFtrl kernel entry (arch35 / Ascend950).
 *
 * Signature follows registry-invoke convention:
 *   all inputs -> output -> workspace -> tiling
 *
 * Template is driven by ASCENDC_TPL_SEL_PARAM on the host: D_T_VAR selects the
 * input/output dtype (C_DT_FLOAT / C_DT_FLOAT16 / C_DT_BF16). fp16 / bf16 are
 * cast to fp32 inside the kernel template and cast back on output.
 *
 * In-place semantics: var_out is the declared output; accum and linear are
 * written back in place via their input GM addresses (passed to Init as
 * accumOut / linearOut).
 */

#include "apply_ftrl_regbase.h"

#ifdef __CCE_KT_TEST__
// CPU UT entry: single non-template extern "C" symbol, dtype injected by the
// compile-time macro DTYPE_VAR (see tests/ut/op_kernel/CMakeLists.txt).
extern "C" __global__ __aicore__ void apply_ftrl(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr,
                                                 GM_ADDR l1, GM_ADDR l2, GM_ADDR lr_power, GM_ADDR var_out,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ApplyFtrlTilingData, tilingData, tiling);
    NsApplyFtrl::ApplyFtrl<DTYPE_VAR> op;
    // accum / linear are both inputs and in-place write-back ports.
    op.Init(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, accum, linear, &tilingData);
    op.Process();
}
#else
template <typename D_T_VAR>
__global__ __aicore__ void apply_ftrl(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr, GM_ADDR l1,
                                      GM_ADDR l2, GM_ADDR lr_power, GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyFtrlTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyFtrlTilingData, tilingData, tiling);
    NsApplyFtrl::ApplyFtrl<D_T_VAR> op;
    // accum / linear are both inputs and in-place write-back ports.
    op.Init(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, accum, linear, &tilingData);
    op.Process();
}
#endif
