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
 * \file scatter_update.cpp
 * \brief
 */

 #include "kernel_operator.h"
 #include "../inc/platform.h"
 #include "../scatter_common/v35/indices_sort_utils.h"
 #include "v35/scatter_update_simt.h"
 #include "v35/scatter_update_simt_sort.h"
 #include "v35/scatter_update_simd_sort.h"
 #include "v35/scatter_update_simd.h"
 #include "v35/scatter_update_mask_simd.h"
 #include "v35/scatter_update_deterministic_simd.h"
 #include "v35/scatter_update_deterministic_simt.h"
 
 #define TILING_KEY_0                             0
 #define TILING_KEY_SIMT_ADDR32_SCALAR            10000000000333331000UL
 #define TILING_KEY_SIMT_ADDR32_TENSOR            10000000000333330000UL
 #define TILING_KEY_SIMT_ADDR64_SCALAR            10000000000333331100UL
 #define TILING_KEY_SIMT_ADDR64_TENSOR            10000000000333330100UL
 #define TILING_KEY_SIMT_ADDR32_SCALAR_SORT       10000000000333331001UL
 #define TILING_KEY_SIMT_ADDR32_TENSOR_SORT       10000000000333330001UL
 #define TILING_KEY_SIMT_ADDR64_SCALAR_SORT       10000000000333331101UL
 #define TILING_KEY_SIMT_ADDR64_TENSOR_SORT       10000000000333330101UL
 #define TILING_KEY_SIMD_ADDR32_SCALAR            10000000000333331010UL
 #define TILING_KEY_SIMD_ADDR32_TENSOR            10000000000333330010UL
 #define TILING_KEY_SIMD_ADDR32_SCALAR_SORT       10000000000333331011UL
 #define TILING_KEY_SIMD_ADDR32_TENSOR_SORT       10000000000333330011UL
 #define TILING_KEY_SIMD_ADDR32_TENSOR_MASK       10000000001333330010UL
 #define TILING_KEY_DETERMINISTIC_SIMD_SPLITCOL   10000000010333330010UL
 #define TILING_KEY_DETERMINISTIC_SIMD_SPLITROW   10000000020333330010UL
 #define TILING_KEY_DETERMINISTIC_SIMT            10000000020333330000UL

 using namespace ScatterUpdate;

template <typename VAR_T>
__aicore__ inline void SortSimtAddr32Scalar(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, DTYPE_INDICES, uint32_t, true, CAST_0> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint32_t, true, CAST_1> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int32_t, uint32_t, true, CAST_2> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint32_t, true, CAST_3> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint32_t, true, CAST_4> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint32_t, true, CAST_5> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename VAR_T>
__aicore__ inline void SortSimtAddr32Tensor(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData)
{   
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, DTYPE_INDICES, uint32_t, false, CAST_0> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint32_t, false, CAST_1> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int32_t, uint32_t, false, CAST_2> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint32_t, false, CAST_3> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint32_t, false, CAST_4> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint32_t, false, CAST_5> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename VAR_T>
__aicore__ inline void SortSimtAddr64Scalar(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, DTYPE_INDICES, uint64_t, true, CAST_0> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint64_t, true, CAST_1> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int32_t, uint64_t, true, CAST_2> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint64_t, true, CAST_3> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint64_t, true, CAST_4> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint64_t, true, CAST_5> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename VAR_T>
__aicore__ inline void SortSimtAddr64Tensor(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, DTYPE_INDICES, uint64_t, false, CAST_0> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint64_t, false, CAST_1> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int32_t, uint64_t, false, CAST_2> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, int16_t, uint64_t, false, CAST_3> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint64_t, false, CAST_4> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateSimtSort<DTYPE_INDICES, VAR_T, uint8_t, uint64_t, false, CAST_5> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename VAR_T>
__aicore__ inline void SortSimdScalar(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData, TPipe &pipe)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, DTYPE_INDICES, true, CAST_0> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, int16_t, true, CAST_1> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, int32_t, true, CAST_2> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, int16_t, true, CAST_3> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, uint8_t, true, CAST_4> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, uint8_t, true, CAST_5> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename VAR_T>
__aicore__ inline void SortSimdTensor(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData, TPipe &pipe)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, DTYPE_INDICES, false, CAST_0> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, int16_t, false, CAST_1> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, int32_t, false, CAST_2> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, int16_t, false, CAST_3> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, uint8_t, false, CAST_4> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateSimdSort<VAR_T, DTYPE_INDICES, uint8_t, false, CAST_5> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename IDX_SIZE_T>
__aicore__ inline void DeterministicSimdSort(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData, TPipe &pipe)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, int16_t, CAST_1> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, int32_t, CAST_2> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, int16_t, CAST_3> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, uint8_t, CAST_4> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, uint8_t, CAST_5> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

template <typename IDX_SIZE_T>
__aicore__ inline void DeterministicSimtSort(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWs, const ScatterUpdateTilingData& tilingData, TPipe &pipe)
{
    if (tilingData.indicesCastMode == CAST_0) {
        ScatterUpdateDeterministicSimt<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_1) {
        ScatterUpdateDeterministicSimt<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, int16_t, CAST_1> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_2) {
        ScatterUpdateDeterministicSimt<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, int32_t, CAST_2> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_3) {
        ScatterUpdateDeterministicSimt<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, int16_t, CAST_3> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_4) {
        ScatterUpdateDeterministicSimt<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, uint8_t, CAST_4> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (tilingData.indicesCastMode == CAST_5) {
        ScatterUpdateDeterministicSimt<DTYPE_VAR, DTYPE_INDICES, IDX_SIZE_T, false, uint8_t, CAST_5> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void scatter_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef, 
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(ScatterUpdateTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    using VAR_T = typename std::conditional<sizeof(DTYPE_VAR) == sizeof(int8_t), int8_t, DTYPE_VAR>::type;

    ///////////////////// SIMT //////////////////////////
    if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR32_SCALAR)) {
        ScatterUpdateSimt<DTYPE_INDICES, DTYPE_VAR, uint32_t, true> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR32_TENSOR)) {
        ScatterUpdateSimt<DTYPE_INDICES, DTYPE_VAR, uint32_t, false> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR64_SCALAR)) {
        ScatterUpdateSimt<DTYPE_INDICES, DTYPE_VAR, uint64_t, true> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR64_TENSOR)) {
        ScatterUpdateSimt<DTYPE_INDICES, DTYPE_VAR, uint64_t, false> op(tilingData);
        op.Init(var, indices, updates, userWs);
        op.Process();

    ///////////////////// SIMT排序 //////////////////////////
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR32_SCALAR_SORT)) {
        SortSimtAddr32Scalar<VAR_T>(var, indices, updates, userWs, tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR32_TENSOR_SORT)) {
        SortSimtAddr32Tensor<VAR_T>(var, indices, updates, userWs, tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR64_SCALAR_SORT)) {
        SortSimtAddr64Scalar<VAR_T>(var, indices, updates, userWs, tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_ADDR64_TENSOR_SORT)) {
        SortSimtAddr64Tensor<VAR_T>(var, indices, updates, userWs, tilingData);

    ///////////////////// SIMD //////////////////////////
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_ADDR32_SCALAR)) {
        ScatterUpdateSIMDImpl<VAR_T, DTYPE_INDICES, true> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_ADDR32_TENSOR)) {
        ScatterUpdateSIMDImpl<VAR_T, DTYPE_INDICES, false> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_ADDR32_SCALAR_SORT)) {
        SortSimdScalar<VAR_T>(var, indices, updates, userWs, tilingData, pipe);
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_ADDR32_TENSOR_SORT)) {
        SortSimdTensor<VAR_T>(var, indices, updates, userWs, tilingData, pipe);

    ///////////////////// maskSIMD //////////////////////////
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_ADDR32_TENSOR_MASK)) {
        ScatterUpdateMaskSIMDImpl<VAR_T, DTYPE_INDICES> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();

    ///////////////////// Deterministic //////////////////////////
    } else if (TILING_KEY_IS(TILING_KEY_DETERMINISTIC_SIMD_SPLITCOL)) {
        ScatterUpdateDeterministicSimd<DTYPE_VAR, DTYPE_INDICES, int64_t, true, DTYPE_INDICES, CAST_0> op(tilingData, pipe);
        op.Init(var, indices, updates, userWs);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_DETERMINISTIC_SIMD_SPLITROW)) {
        if (tilingData.isIndicesSizeInt64) {
            DeterministicSimdSort<int64_t>(var, indices, updates, userWs, tilingData, pipe);
        } else {
            DeterministicSimdSort<int32_t>(var, indices, updates, userWs, tilingData, pipe);
        }
    } else if (TILING_KEY_IS(TILING_KEY_DETERMINISTIC_SIMT)) {
        if (tilingData.isIndicesSizeInt64) {
            DeterministicSimtSort<int64_t>(var, indices, updates, userWs, tilingData, pipe);
        } else {
            DeterministicSimtSort<int32_t>(var, indices, updates, userWs, tilingData, pipe);
        }
    } else if (TILING_KEY_IS(TILING_KEY_0)) {
        return;
    }
}