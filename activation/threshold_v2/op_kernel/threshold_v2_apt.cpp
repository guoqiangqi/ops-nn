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
 * \file threshold_v2_apt.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/threshold_dag.h"
#include "arch35/threshold_cast_dag.h"
#include "arch35/threshold_tiling_struct.h"#include "kernel_operator.h"
#include "atvoss/util/dfx.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;

template <uint64_t schMode, uint64_t dType>
__global__ __aicore__ void threshold(GM_ADDR x, GM_ADDR threshold, GM_ADDR value, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EleBaseTilingDataV2);
    GET_TILING_DATA_PTR_WITH_STRUCT(EleBaseTilingDataV2, tilingData, tiling);          
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    TPipe pipe;
    if constexpr (dType == TPL_BF16) {
        ElementwiseSch<schMode, ThresholdCastDag<bfloat16_t, float>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    } else if constexpr (dType == TPL_FP16) {
        ElementwiseSch<schMode, ThresholdDag<half>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    } else if constexpr (dType == TPL_FP32) {
        ElementwiseSch<schMode, ThresholdDag<float>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    } else if constexpr (dType == TPL_UINT8) {
        ElementwiseSch<schMode, ThresholdDag<uint8_t>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    } else if constexpr (dType == TPL_INT8) {
        ElementwiseSch<schMode, ThresholdDag<int8_t>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    } else if constexpr (dType == TPL_INT32) {
        ElementwiseSch<schMode, ThresholdDag<int32_t>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    } else if constexpr (dType == TPL_INT64) {
        ElementwiseSch<schMode, ThresholdDag<int64_t>::OpDag> sch(&tilingData, &pipe);
        sch.Init(x, threshold, value, y);
        sch.Process();
    }
}