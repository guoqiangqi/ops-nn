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
#if __CCE_AICORE__ == 310 && !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3113)
#include "./arch35/scatter_nd_update_simt.h"
#include "./arch35/scatter_nd_update_simd.h"
#include "./arch35/scatter_nd_update_simd_mask.h"
#include "./arch35/scatter_nd_update_simt_sort.h"
#include "./arch35/scatter_nd_update_deterministic_simd.h"
#include "./arch35/scatter_nd_update_deterministic_simt.h"
#define TILING_KEY_NOT_EXCEED_UINT32    100
#define TILING_KEY_EXCEED_UINT32        200
#else
#include "scatter_nd_update.h"
#include "scatter_nd_update_linear_index.h"
#include "scatter_nd_update_no_sort.h"
#include "scatter_nd_update_large_index.h"
#endif

static constexpr uint64_t B8 = 1;

template <typename T>
struct GetComputeType {
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
};

using namespace ScatterNdUpdate;

extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                      GM_ADDR varRef, GM_ADDR workspace, GM_ADDR tiling)
{
#if __CCE_AICORE__ == 310 && !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3113)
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
#else
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    if (user == nullptr) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe tpipe;
#if (defined(DTYPE_VAR))
    // tilingKey: indexType * 10 + sortFlag
    // indexType: 1=int32, 2=int64(cast), 3=int64(large); sortFlag: 0=非排序, 1=排序
    if (TILING_KEY_IS(11)) {
        ScatterNdUpdate::LinearIndexKernel<true, int> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        ScatterNdUpdate::ScatterNdUpdateKernel<DTYPE_VAR> op2(updates, varRef, workspace, tilingData, pipe);
        op2.Process();
    } else if (TILING_KEY_IS(10)) {
        ScatterNdUpdate::LinearIndexKernel<false, int> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        ScatterNdUpdate::ScatterNdUpdateKernelNoSort<DTYPE_VAR> op2(updates, varRef, workspace, tilingData, pipe);
        op2.Process();
    } else if (TILING_KEY_IS(21)) {
        ScatterNdUpdate::LinearIndexKernel<true, int64_t> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        ScatterNdUpdate::ScatterNdUpdateKernel<DTYPE_VAR> op2(updates, varRef, workspace, tilingData, pipe);
        op2.Process();
    } else if (TILING_KEY_IS(20)) {
        ScatterNdUpdate::LinearIndexKernel<false, int64_t> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        ScatterNdUpdate::ScatterNdUpdateKernelNoSort<DTYPE_VAR> op2(updates, varRef, workspace, tilingData, pipe);
        op2.Process();
    } else if (TILING_KEY_IS(30)) {
        ScatterNdUpdate::LargeIndexKernel<DTYPE_VAR> op(indices, updates, varRef, tilingData, tpipe);
        op.Process();
    }
#endif
#endif
}