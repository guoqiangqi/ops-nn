/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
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
 * \file scatter_nd_update.cpp
 * \brief scatter_nd_update
 */
#include "./arch35/scatter_nd_update_simt.h"
#include "./arch35/scatter_nd_update_simd.h"
#include "./arch35/scatter_nd_update_simd_mask.h"
#include "./arch35/scatter_nd_update_simt_sort.h"
#include "./arch35/scatter_nd_update_deterministic_simd.h"
#include "./arch35/scatter_nd_update_deterministic_simt.h"
#define TILING_KEY_NOT_EXCEED_UINT32    100
#define TILING_KEY_EXCEED_UINT32        200

static constexpr uint64_t B8 = 1;

template <typename T>
struct GetComputeType {
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
};

using namespace ScatterNdUpdate;

extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                      GM_ADDR varRef, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterNdUpdateRegBaseTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using updateType = typename GetComputeType<DTYPE_UPDATES>::type;
    if (TILING_KEY_IS(TILING_KEY_NOT_EXCEED_UINT32)) {
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if(tilingData.isSimtWithSort == 1){
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint32_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        }
    } else if (TILING_KEY_IS(TILING_KEY_EXCEED_UINT32)) {
        if (tilingData.isMask == 1) {
            ScatterNdUpdateSimdMask<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isSimdNonDeterminstic == 1) {
            ScatterNdUpdateSimd<updateType, DTYPE_INDICES> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt == 1) {
            ScatterNdUpdateDeterministicSimt<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if (tilingData.isDeterminstic == 1 && tilingData.isDeterminSimt != 1) {
            ScatterNdUpdateDeterministicSimd<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else if(tilingData.isSimtWithSort == 1){
            ScatterNdUpdateSimtSort<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        } else {
            ScatterNdUpdateSimt<updateType, DTYPE_INDICES, uint64_t> op(tilingData, pipe);
            op.Init(var, indices, updates, varRef, workspace);
            op.Process();
        }
    }
}