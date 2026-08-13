/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance
 * with the License. Please refer to the License for the full text of the License.
 */

/* !
 * \file unsorted_segment_prod.cpp
 * \brief unsorted_segment_prod kernel
 */

#include "../unsorted_segment_common/arch35/unsorted_segment_struct.h"
#include "../unsorted_segment_common/arch35/unsorted_segment_prod_tiling_key.h"
#include "../unsorted_segment_common/arch35/unsorted_segment_simd_split_col.h"
#include "../unsorted_segment_common/arch35/unsorted_segment_sort_simt.h"
#include "./unsorted_segment_prod.h"
#include "./unsorted_segment_prod_input_partition.h"
#include "./unsorted_segment_prod_segment_sort.h"

using namespace AscendC;

// v13-B: segment 排序归约(prod 自包含实现, 见 unsorted_segment_prod_segment_sort.h)。
// 「全局排序 segment_ids -> 每核 count-balanced 拥有连续 segment(只走 O(M/核数), 无 ids 读放大)
//  -> 段内按原始行序连乘 -> 独占写 output(零 CAS)」, 正是 B 类(inner 中大、SplitCol baseA 碎片化)所需。
//
// prod 的 identity = 1: 先 InitGmProd 全量置 1, 再累乘。InitGmProd 内含 SyncAll,
// 保证所有核看到初始化后的 output 才进入排序归约。
template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelSegmentSortDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR workspace,
                                                 GM_ADDR tiling, TPipe& pipe)
{
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData, tilingData, tiling);
    // 仅为 4 字节原生类型(fp32/int32/uint32)实例化: 2 字节类型需 Cast 到更宽累加类型,
    // 而 Cast<int32,bfloat16> 编译器不支持("not support bf16 type cast")。tiling IsCapable 已限定
    // dataTypeBytes_==4, 此处是编译期二次保险(避免为 bf16/fp16/int64 实例化模板)。
    if constexpr (sizeof(X_T) == 4) {
        UnsortedSegmentProd::InitGmProd<X_T, UnsortedSegmentProd::InitGmOneValue<X_T>>(
            output, tilingData.outputOuterDim * tilingData.innerDim);
        UnsortedSegmentProd::KernelProdSegmentSort<X_T, SEGMENT_IDS_T, int64_t> op(tilingData, pipe);
        op.Init(x, segment_ids, output, workspace);
        op.Process();
    }
}

// v10/v11: input 行分核。v10 仅整数(bit-exact); v11 放开 fp32/fp16/bf16 —— 分核改变
// 连乘顺序, 结果非 bit-exact, 但差异【仅来自乘法顺序】: 本 kernel 为 dtype 模板, 浮点与
// 整数走完全相同的代码路径(唯一区别是 X_T), 整数路径已实测 bit-exact -> 实现无 bug。
// int64/uint64 仍排除(tiling IsCapable 已挡, 此处二次保险)。
template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelInputPartitionDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR workspace,
                                                    GM_ADDR tiling, TPipe& pipe)
{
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
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentSortSimtTilingData, tilingData, tiling);
    // prod: SIMT gather 乘 + 单元素 CAS 乘合并（复用 prod 现有 CAS 思路）
    UnsortedSegment::KernelUnsortedSegmentSortSimt<
        X_T, SEGMENT_IDS_T, UnsortedSegmentProd::SimtGatherProdValue<X_T>, UnsortedSegmentProd::SimtAtomicProd<X_T>,
        UnsortedSegmentProd::GetInitOneValue<X_T>, UnsortedSegmentProd::InitGmOneValue<X_T>>
        op(&tilingData, &pipe);
    op.Init(x, segment_ids, output);
    op.Process();
}

template <typename X_T, typename SEGMENT_IDS_T>
__aicore__ inline void KernelOutFlDispatch(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR output, GM_ADDR tiling, TPipe& pipe)
{
    GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentOutFlTilingData, tilingData, tiling);
    // prod: OutFl(output 全 load + SIMT gather 累乘 + 树归约), 末尾用 SimtOutFlMergeProd(CAS 乘)
    // 替代 sum 的 SetAtomicAdd+DataCopyPad. OutFl IsCapable 已排除 int64/uint64/uint32, 此处保险.
    if constexpr (std::is_same<uint32_t, X_T>::value || std::is_same<uint64_t, X_T>::value ||
                  std::is_same<int64_t, X_T>::value) {
        return;
    } else {
        UnsortedSegmentProd::KernelUnsortedSegmentProdOutFl<
            X_T, SEGMENT_IDS_T, UnsortedSegmentProd::SimtGatherProdValue<X_T>,
            UnsortedSegmentProd::GetInitOneValue<X_T>, UnsortedSegmentProd::ComputeProd<X_T, uint64_t>>
            op(&pipe);
        op.Init(x, segment_ids, output, &tilingData);
        op.Process();
    }
}

template <uint32_t TEMPLATE_MODE, uint32_t CAST_MODE>
__global__ __aicore__ void unsorted_segment_prod(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR num_segments, GM_ADDR output,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    REGISTER_TILING_DEFAULT(UnsortedSegment::UnsortedSegmentSimtTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    if constexpr (TEMPLATE_MODE == USS_TEMPLATE_OUT_FL) {
        KernelOutFlDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, tiling, pipe);
    } else if constexpr (TEMPLATE_MODE == USS_TEMPLATE_INPUT_PART) {
        KernelInputPartitionDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, workspace, tiling, pipe);
    } else if constexpr (TEMPLATE_MODE == USS_TEMPLATE_SEGMENT_SORT) {
        KernelSegmentSortDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, workspace, tiling, pipe);
    } else if constexpr (TEMPLATE_MODE == USS_TEMPLATE_SIMD_SPLIT_COL) {
        KernelSplitColDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, tiling, pipe);
    } else if constexpr (TEMPLATE_MODE == USS_TEMPLATE_SORT_SIMT) {
        KernelSortSimtDispatch<DTYPE_X, DTYPE_SEGMENT_IDS>(x, segment_ids, output, tiling, pipe);
    } else if constexpr (TEMPLATE_MODE == USS_TEMPLATE_SIMT) {
        GET_TILING_DATA_WITH_STRUCT(UnsortedSegment::UnsortedSegmentSimtTilingData, tilingData, tiling);
        UnsortedSegmentProd::KernelUnsortedSegmentProd<DTYPE_X, DTYPE_SEGMENT_IDS> op(&tilingData, &pipe);
        op.Init(x, segment_ids, output);
        op.Process();
    }
}
