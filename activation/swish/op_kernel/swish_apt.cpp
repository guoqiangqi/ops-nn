/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file swish_apt.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "atvoss/elewise/elewise_sch_with_scalar.h"
#include "arch35/swish_dag.h"
#include "arch35/swish_struct.h"

using namespace AscendC;
using namespace SwishOp;

template <uint64_t schMode, uint64_t attrWork, typename DtypeX>
__global__ __aicore__ void SwishKernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(EleBaseTilingData32B);
    GET_TILING_DATA_PTR_WITH_STRUCT(EleBaseTilingData32B, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (attrWork == static_cast<uint64_t>(TPL_SCALE_NEG_ONE)) {
        ElementwiseSchWithScalar<EleBaseTilingData32B,schMode, typename SwishDag::SwishNegOne<DtypeX>::OpDag> sch(tilingData);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (attrWork == static_cast<uint64_t>(TPL_SCALE_ZERO)) {
        ElementwiseSchWithScalar<EleBaseTilingData32B,schMode, typename SwishDag::SwishZero<DtypeX>::OpDag> sch(tilingData);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (attrWork == static_cast<uint64_t>(TPL_SCALE_OTHER)) {
        ElementwiseSchWithScalar<EleBaseTilingData32B,schMode, typename SwishDag::SwishOther<DtypeX>::OpDag> sch(tilingData);
        sch.Init(x, y);
        sch.Process();
    }
    return;
}

template <uint64_t schMode, uint64_t attrWork>
__global__ __aicore__ void swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    return SwishKernel<schMode, attrWork, DTYPE_X>(x, y, workspace, tiling);
}
