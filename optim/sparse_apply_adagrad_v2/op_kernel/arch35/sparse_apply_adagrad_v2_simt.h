#ifndef __SPARSE_APPLY_ADAGRAD_V2_SIMT_H__
#define __SPARSE_APPLY_ADAGRAD_V2_SIMT_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "sparse_apply_adagrad_v2_tiling_data.h"
#include "sparse_apply_adagrad_v2_tiling_key.h"

namespace NsSparseApplyAdagradV2 {

using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;

template <typename T>
__simt_callee__ inline float CastToFloat32(T val)
{
    if constexpr (std::is_same_v<T, float>) {
        return val;
    } else if constexpr (std::is_same_v<T, half>) {
        return __half2float(val);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return __bfloat162float(val);
    } else {
        return static_cast<float>(val);
    }
}

template <typename T>
__simt_callee__ inline T CastFromFloat32(float val)
{
    if constexpr (std::is_same_v<T, float>) {
        return val;
    } else if constexpr (std::is_same_v<T, half>) {
        return __float2half_rn(val);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        return __float2bfloat16_rn(val);
    } else {
        return static_cast<T>(val);
    }
}

template <typename T, typename Tindex>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void OpSparseApplyAdagradV2Kernel(
    int64_t N, int64_t innerDim,
    T lr_val, T epsilon_val, int32_t updateSlots,
    __gm__ T* var, __gm__ T* accum, __gm__ T* grad, __gm__ Tindex* indices)
{
    float lr_f32 = CastToFloat32<T>(lr_val);
    float epsilon_f32 = CastToFloat32<T>(epsilon_val);

    for (int64_t i = 0; i < N; i++) {
        Tindex index = indices[i];
        int64_t rowOffset = static_cast<int64_t>(index) * innerDim;
        int64_t gradOffset = i * innerDim;

        for (int64_t j = static_cast<int64_t>(threadIdx.x);
             j < innerDim;
             j += static_cast<int64_t>(blockDim.x))
        {
            float gradF32 = CastToFloat32<T>(grad[gradOffset + j]);

            float accumNew;
            if (updateSlots != 0) {
                float accumF32 = CastToFloat32<T>(accum[rowOffset + j]);
                accumNew = accumF32 + gradF32 * gradF32;
                accum[rowOffset + j] = CastFromFloat32<T>(accumNew);
            } else {
                accumNew = CastToFloat32<T>(accum[rowOffset + j]);
            }

            float sqrtVal = sqrtf(accumNew);
            float denom = sqrtVal + epsilon_f32;
            float delta = lr_f32 * (gradF32 / denom);

            float varF32 = CastToFloat32<T>(var[rowOffset + j]);
            var[rowOffset + j] = CastFromFloat32<T>(varF32 - delta);
        }
        __syncthreads();
    }
}

template <typename T, typename Tindex>
__aicore__ inline void Process(
    GM_ADDR var, GM_ADDR accum, GM_ADDR lr, GM_ADDR epsilon,
    GM_ADDR grad, GM_ADDR indices,
    const SparseApplyAdagradV2TilingData* tilingData)
{
    if (tilingData->N == 0) {
        return;
    }

    __gm__ T* lr_gm = (__gm__ T*) lr;
    __gm__ T* epsilon_gm = (__gm__ T*) epsilon;
    T lr_val = lr_gm[0];
    T epsilon_val = epsilon_gm[0];

    __gm__ T* var_gm = (__gm__ T*) var;
    __gm__ T* accum_gm = (__gm__ T*) accum;
    __gm__ T* grad_gm = (__gm__ T*) grad;
    __gm__ Tindex* indices_gm = (__gm__ Tindex*) indices;

    asc_vf_call<OpSparseApplyAdagradV2Kernel<T, Tindex>>(
        dim3(THREAD_NUM),
        tilingData->N,
        tilingData->innerDim,
        lr_val, epsilon_val,
        tilingData->updateSlots,
        var_gm, accum_gm, grad_gm, indices_gm
    );
}

} // namespace NsSparseApplyAdagradV2

#endif
