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
 * \file npu_clear_float_status_simt.h
 * \brief SIMT kernel implementation for npu_clear_float_status
 *
 * ascend950 不支持 set_overflow_status 接口，做空实现即可。
 * 保留 6 次 Duplicate 与 V1 TIK 实现一致。
 */

#ifndef NPU_CLEAR_FLOAT_STATUS_SIMT_H_
#define NPU_CLEAR_FLOAT_STATUS_SIMT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "npu_clear_float_status_tiling_data.h"
#include "npu_clear_float_status_tiling_key.h"

namespace NsNpuClearFloatStatus {

using namespace AscendC;

// MDE §2.2: 线程数设置 — constexpr 编译期常量
constexpr uint32_t THREAD_NUM = 128;
// MDE §5.1: 输出元素数（固定 8 个 float32）
constexpr int32_t OUTPUT_SIZE = 8;
// MDE §5.1: vector_dup Tensor 元素数（float16[38400]）
constexpr int32_t VEC_DUP_SIZE = 38400;

// ============================================================================
// SIMT VF: 写 totalElements 个零值到输出 GM (Grid-Stride 循环)
// MDE §5.2 Step 3: 全核启动 Grid-Stride 循环写 totalElements 个零值
// L1: 由于 totalElements=8 远小于 blockDim*gridDim，实际仅 core 0 前 8 线程
//     执行写入，其余线程在循环条件判断后立即退出（非刻意限制，是 Grid-Stride 自然结果）
// ============================================================================
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void OpNPUClearFloatStatusSimt(int32_t totalElements, __gm__ T* output)
{
    // H2: 防御性检查，避免负数经 static_cast<uint32_t> 转为巨大无符号数导致循环越界
    if (totalElements <= 0) {
        return;
    }
    // Grid-Stride 循环：写 totalElements 个零值到输出 GM
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < static_cast<uint32_t>(totalElements);
         idx += blockDim.x * gridDim.x) {
        output[idx] = static_cast<T>(0);
    }
}

// ============================================================================
// Process: 标量作用域执行 vector_dup + 启动 SIMT VF
// MDE §5.2: Process 函数
// ============================================================================
template <typename T>
__aicore__ inline void Process(GM_ADDR addr, GM_ADDR data,
                                const NPUClearFloatStatusTilingData* tilingData)
{
    (void)addr;  // 输入 addr 仅占位符，不读取数据 (SE 文档"完整输入规格")
    (void)tilingData;  // TilingData 仅 needCoreNum，Process 不直接使用

    // ============ 辅助 vector_dup 操作（SIMD 向量触发） ============
    // MDE §5.2: 触发向量计算单元 6 次，依次填充值 3~8，每次覆盖整个 Tensor
    // L2: V1 TIK vector_dup 参数签名与当前 AscendC Duplicate API 不同，
    //     无法精确对应参数含义，仅保留当前实现说明
    TPipe pipe;
    TBuf<QuePosition::VECCALC> dataUbInputBuf;
    if (!pipe.InitBuffer(dataUbInputBuf, VEC_DUP_SIZE * sizeof(half))) {
        PRINTF("OpNPUClearFloatStatus: InitBuffer failed, required %u bytes",
               VEC_DUP_SIZE * sizeof(half));
        return;
    }
    LocalTensor<half> dataUbInput = dataUbInputBuf.Get<half>();

    constexpr int32_t DUP_START_VAL = 3;
    constexpr int32_t DUP_COUNT = 6;
    for (int32_t i = 0; i < DUP_COUNT; ++i) {
        Duplicate(dataUbInput, static_cast<half>(DUP_START_VAL + i), VEC_DUP_SIZE);
    }

    // ============ SIMT VF 写 8 个 float32 零值到输出 GM ============
    // MDE §5.2: Grid-Stride 循环写 OUTPUT_SIZE(8) 个零值到输出 GM
    // L2: V1 TIK vector_dup 参数对应关系已删除（签名不兼容）
    // M12+M15: reinterpret_cast 替代 C 风格强转；命名统一为 camelCase
    // H7: R6 调研确认 SIMT VF 写 GM 后框架自动保证 cache 一致性，无需显式
    //     DataCacheCleanAndInvalid。参考 threshold/scatter_nd_sub/sparse_segment_sum_grad
    //     等 SIMT 算子在 asc_vf_call 后均未调用 cache flush。
    //     对比 alloc 用 GlobalTensor.SetValue（标量写 GM）需要显式 flush，二者 cache 行为不同。
    __gm__ T* outputGm = reinterpret_cast<__gm__ T*>(data);
    asc_vf_call<OpNPUClearFloatStatusSimt<T>>(
        dim3(THREAD_NUM), OUTPUT_SIZE, outputGm);
}

}  // namespace NsNpuClearFloatStatus
#endif  // NPU_CLEAR_FLOAT_STATUS_SIMT_H_
