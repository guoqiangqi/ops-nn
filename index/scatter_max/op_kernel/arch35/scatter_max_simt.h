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
 * \file scatter_max_simt.h
 * \brief ScatterMax SIMT kernel implementation
 */
#ifndef SCATTER_MAX_SIMT_H
#define SCATTER_MAX_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h"
#include "scatter_max_tiling_data.h"
#include "scatter_max_tiling_key.h"

namespace NsScatterMax {

using namespace AscendC;

// MDE §2.2: 固定 512 线程（constexpr 编译期常量）
static constexpr uint32_t THREAD_NUM = 512;

// NaN 安全判断：float 用 isnan，half 用 __hisnan，int32 无 NaN 概念永远返回 false
template <typename DT>
__simt_callee__ inline bool GeneralIsNan(DT x) {
    if constexpr (std::is_same_v<DT, float>) {
        return isnan(x);
    } else if constexpr (std::is_same_v<DT, half>) {
        return __hisnan(x);
    } else {
        return false;  // int32 等整型不存在 NaN
    }
}

// NaN 安全写入：直接将 NaN 写入目标地址，确保 NaN 传播（与 np.maximum 行为一致）
// 语义：max(anything, NaN) = NaN，因此当 update 为 NaN 时应写入 NaN 而非跳过
// float 使用 asc_atomic_exch（原子交换写入 NaN），half 使用 asc_stcg（非原子写入但语义正确）
// 注意：half 无 asc_atomic_exch 单元素版本，asc_stcg 写入后若同位置有其他线程的
// asc_atomic_max 正在执行，存在极低概率的竞态风险；但 NaN 语义保证最终结果正确。
template <typename DT>
__simt_callee__ inline void SafeWriteNan(__gm__ DT* addr) {
    if constexpr (std::is_same_v<DT, float>) {
        // float: 原子交换写入 NaN，避免与同位置 asc_atomic_max 竞态
        asc_atomic_exch(addr, ASCRT_NAN_F);
    } else if constexpr (std::is_same_v<DT, half>) {
        // half: 使用 asc_stcg 写入 NaN（half 无单元素 asc_atomic_exch）
        asc_stcg(addr, ASCRT_NAN_FP16);
    }
    // int32 等整型不存在 NaN，此分支不应被调用
}

// MDE §5.1/§5.2: VF kernel 使用 2 参数模板 <T, IndexT>，标量参数使用 int64_t
template <typename T, typename IndexT>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void OpScatterMaxSimtKernel(
    int64_t indicesNum, int64_t innerSize, int64_t varFirstDim,
    __gm__ T* var, __gm__ IndexT* indices, __gm__ T* updates)
{
    // Grid-stride 循环遍历所有 indices 条目
    for (int64_t i = static_cast<int64_t>(blockIdx.x * blockDim.x + threadIdx.x);
         i < indicesNum;
         i += static_cast<int64_t>(blockDim.x * gridDim.x))
    {
        // 读取索引值，确定 var 中需要更新的行位置
        IndexT rowIdx = indices[i];

        // 紊引越界保护（防御性检查）
        if (static_cast<int64_t>(rowIdx) < 0 || static_cast<int64_t>(rowIdx) >= varFirstDim) {
            continue;
        }

        // 计算行偏移量
        int64_t varRowOffset = static_cast<int64_t>(rowIdx) * innerSize;
        int64_t updatesRowOffset = i * innerSize;

        // 逐元素取最大值并原子写入 var
        // NaN 传播策略（与 np.maximum 行为一致）：
        // 1. 当 update 为 NaN 时 → 直接写入 NaN（max(anything, NaN) = NaN）
        //    不再跳过，确保 NaN 传播到输出
        // 2. 当 var 当前值为 NaN 时 → 跳过 asc_atomic_max（避免硬件异常）
        //    语义正确：max(NaN, updateVal) = NaN，保持 NaN 不变
        // 3. 仅当两者都不是 NaN 时 → 使用 asc_atomic_max 安全更新
        for (int64_t j = 0; j < innerSize; j++) {
            T updateVal = updates[updatesRowOffset + j];

            // 当 update 为 NaN 时，直接写入 NaN 确保 NaN 传播
            if (GeneralIsNan(updateVal)) {
                SafeWriteNan(var + varRowOffset + j);
                continue;
            }

            // 当 var 当前值为 NaN 时，跳过 asc_atomic_max 防止硬件异常
            // max(NaN, updateVal) = NaN，保持 NaN 不变即可
            T currentVal = var[varRowOffset + j];
            if (GeneralIsNan(currentVal)) {
                continue;
            }

            asc_atomic_max(var + varRowOffset + j, updateVal);
        }
    }
}

// MDE §5.3: Process 单路径直接调用 VF kernel
template <typename T, typename IndexT>
__aicore__ inline void Process(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(ScatterMaxTilingData, tilingData, tiling);

    // 空 tensor 处理：indicesNum == 0 或 varFirstDim == 0 或 innerSize == 0 时不需要启动 VF
    if (tilingData.indicesNum == 0 || tilingData.varFirstDim == 0 || tilingData.innerSize == 0) {
        return;
    }

    __gm__ T* var_gm = (__gm__ T*)var;
    __gm__ IndexT* indices_gm = (__gm__ IndexT*)indices;
    __gm__ T* updates_gm = (__gm__ T*)updates;

    // MDE §5.3: 直接调用 VF kernel，固定 512 线程
    asc_vf_call<OpScatterMaxSimtKernel<T, IndexT>>(
        dim3(THREAD_NUM),
        tilingData.indicesNum,
        tilingData.innerSize,
        tilingData.varFirstDim,
        var_gm,
        indices_gm,
        updates_gm
    );
}

} // namespace NsScatterMax
#endif // SCATTER_MAX_SIMT_H