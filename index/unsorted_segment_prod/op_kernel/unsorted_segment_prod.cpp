/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 (the "License"). You may not use this file except in compliance
 * with the License. Please refer to the License for details. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
 * WITHOUT WARRANTIES OR ANY KIND, either EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/* !
 * \file unsorted_segment_prod.cpp
 * \brief unsorted_segment_prod kernel
 */

#include "../unsorted_segment_common/arch35/unsorted_segment_struct.h"
#include "../unsorted_segment_common/arch35/unsorted_segment_simd_split_col.h"
#include "../unsorted_segment_common/arch35/unsorted_segment_sort_simt.h"
#include "./unsorted_segment_prod.h"
#include "./unsorted_segment_prod_input_partition.h"

using namespace AscendC;

#define TEMPLATE_SIMT_TILING_KEY 1000
#define TEMPLATE_OUT_FULL_LOAD 4000
#define TEMPLATE_SIMD_SPLIT_COL 5000
#define TEMPLATE_SORT_SIMT 4100
#define TEMPLATE_INPUT_PARTITION 5100

// v10/v11: input 行分核。v10 仅整数(bit-exact); v11 放开 fp32/fp16/bf16 —— 分核改变
// 连乘顺序, 结果非 bit-exact, 但差异【仅来自乘法顺序】: 本 kernel 为 dtype 模板, 浮点与
// 整数走完全相同的代码路径(唯一区别是 X_T), 整数路径已实测 bit-exact -> 实现无 bug。
// int64/uint64 仍排除(tiling IsCapable 已挡, 此处二次保险)。
template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelInputPartitionDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR workspace,
                                                    GM_ADDR tiling, TPipe& pipe)
{
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 5100",
                                  UnsortedSegment::UnsortedSegmentProdInputPartTilingData);
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentProdInputPartTilingData, tilingData, tiling);
    if constexpr (!std::is_same<int64_t, X_T>::value && !std::is_same<uint64_t, X_T>::value) {
        // workspace 前段是系统预留区(SyncAll 等同步原语使用), 必须用 GetUserWorkspace
        // 跳过后才是可用数据区; 直接用裸指针会覆写同步变量 -> aivec error 95 (DDR out of range)。
        GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
        UnsortedSegmentProd::KernelProdInputPartition<X_T, SEGMENT_IDS_T, UnsortedSegmentProd::GetInitOneValue<X_T>,
                                                      UnsortedSegmentProd::ComputeProd<X_T, uint64_t>>
            op(&tilingData, &pipe);
        op.Init(x, segment_ids, output, userWs);
        op.Process();
    }
}

template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelSplitColDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR tiling,
                                              TPipe& pipe)
{
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 5000", UnsortedSegment::UnsortedSegmentSimdSplitColTilingData);
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentSimdSplitColTilingData, tilingData, tiling);
    // prod: vector Mul 归约（零原子，按列独占 output）
    UnsortedSegment::KernelSimdSplitCol<X_T, SEGMENT_IDS_T, UnsortedSegmentProd::GetInitOneValue<X_T>,
                                        UnsortedSegmentProd::ComputeProd<X_T, uint64_t>>
        op(&tilingData, &pipe);
    op.Init(x, segment_ids, output);
    op.Process();
}

template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelSortSimtDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR tiling,
                                              TPipe& pipe)
{
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 4100", UnsortedSegment::UnsortedSegmentSortSimtTilingData);
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentSortSimtTilingData, tilingData, tiling);
    // prod: SIMT gather 乘 + 单元素 CAS 乘合并（复用 prod 现有 CAS 思路）
    UnsortedSegment::KernelUnsortedSegmentSortSimt<X_T, SEGMENT_IDS_T, UnsortedSegmentProd::SimtGatherProdValue<X_T>,
                                                   UnsortedSegmentProd::SimtAtomicProd<X_T>,
                                                   UnsortedSegmentProd::GetInitOneValue<X_T>,
                                                   UnsortedSegmentProd::InitGmOneValue<X_T>>
        op(&tilingData, &pipe);
    op.Init(x, segment_ids, output);
    op.Process();
}

template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelOutFlDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR tiling, TPipe& pipe)
{
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 4000", UnsortedSegment::UnsortedSegmentOutFlTilingData);
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentOutFlTilingData, tilingData, tiling);
    // prod: OutFl(output 全 load + SIMT gather 累乘 + 树归约), 末尾用 SimtOutFlMergeProd(CAS 乘)
    // 替代 sum 的 SetAtomicAdd+DataCopyPad. OutFl IsCapable 已排除 int64/uint64/uint32, 此处保险.
    if constexpr (std::is_same<uint32_t, X_T>::value || std::is_same<uint64_t, X_T>::value ||
                  std::is_same<int64_t, X_T>::value) {
        return;
    } else {
        UnsortedSegmentProd::KernelUnsortedSegmentProdOutFl<X_T, SEGMENT_IDS_T,
                                                            UnsortedSegmentProd::SimtGatherProdValue<X_T>,
                                                            UnsortedSegmentProd::GetInitOneValue<X_T>,
                                                            UnsortedSegmentProd::ComputeProd<X_T, uint64_t>>
            op(&pipe);
        op.Init(x, segment_ids, output, &tilingData);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void unsorted_segment_prod(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR num_segments,
                                                            GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    REGISTER_TILING_DEFAULT(UnsortedSegment::UnsortedSegmentSimtTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    if (TILING_KEY_IS(TEMPLATE_OUT_FULL_LOAD)) {
        KernelOutFlDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, tiling, pipe);
    } else if (TILING_KEY_IS(TEMPLATE_INPUT_PARTITION)) {
        KernelInputPartitionDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, workspace, tiling, pipe);
    } else if (TILING_KEY_IS(TEMPLATE_SIMD_SPLIT_COL)) {
        KernelSplitColDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, tiling, pipe);
    } else if (TILING_KEY_IS(TEMPLATE_SORT_SIMT)) {
        KernelSortSimtDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, tiling, pipe);
    } else if (TILING_KEY_IS(TEMPLATE_SIMT_TILING_KEY)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 1000", UnsortedSegment::UnsortedSegmentSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentSimtTilingData, tilingData, tiling);
        UnsortedSegmentProd::KernelUnsortedSegmentProd<DTYPE_X, DTYPE_SEGMENT_IDS> op(&tilingData, &pipe);
        op.Init(x, segment_ids, output);
        op.Process();
    }
}
