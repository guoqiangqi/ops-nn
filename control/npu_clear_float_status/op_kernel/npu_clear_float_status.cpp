/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not, except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_clear_float_status.cpp
 * \brief Kernel entry for npu_clear_float_status
 *
 * 入口参数顺序 = INPUTs + OUTPUTs + workspace + tiling
 * 入口函数名 = opFile.value = npu_clear_float_status
 * dtype 由 DTYPE_ADDR 宏自动实例化（float32），无需 TilingKey 区分 dtype。
 */

#include "arch35/npu_clear_float_status_simt.h"

enum class NPUClearFloatStatusTilingKey : uint32_t {
    TILING_KEY_DEFAULT = 0,
};

template <uint32_t schMode>
__global__ __aicore__ void npu_clear_float_status(
    GM_ADDR addr, GM_ADDR data, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NPUClearFloatStatusTilingData);
    GET_TILING_DATA_WITH_STRUCT(NPUClearFloatStatusTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(NPUClearFloatStatusTilingKey::TILING_KEY_DEFAULT)) {
        NsNpuClearFloatStatus::Process<DTYPE_ADDR>(addr, data, &tilingData);
    }
}
