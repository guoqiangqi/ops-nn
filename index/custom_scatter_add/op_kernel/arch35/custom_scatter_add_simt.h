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
 * \file custom_scatter_add_simt.h
 * \brief SIMT kernel implementation for custom_scatter_add
 *
 * 三段式确定性算法（单维索引 + dim + 前段子集语义，MDE §5，inplace：var 原地累加）：
 *   Phase 1: 计算 linear_index（dim 维替换为 index 值）
 *   Phase 2: SortLib radix sort（SIMD，升序排序 int64 linear_idx）
 *   Phase 3: 分段归约累加（段首线程单写者，无原子操作）
 */

#ifndef CUSTOM_SCATTER_ADD_SIMT_H
#define CUSTOM_SCATTER_ADD_SIMT_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "custom_scatter_add_tiling_data.h"
#include "custom_scatter_add_tiling_key.h"
#include "../sort_lib/arch35/sort_lib.h"

namespace NsScatterAdd {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 1024;

// UB 32 字节对齐分配 helper（LocalMemAllocator<Hardware::UB>::Alloc<T>(N)
// 要求 N * sizeof(T) 为 32 字节整数倍，此处向上取整元素数）
constexpr int64_t UB_ALIGN_BYTES = 32;
constexpr int64_t UB_ALIGN_MASK = UB_ALIGN_BYTES - 1;

__aicore__ inline int64_t AlignAllocN(int64_t n, int64_t elemSize) {
    int64_t totalBytes = n * elemSize;
    return ((totalBytes + UB_ALIGN_MASK) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES / elemSize;
}

// ============================================================
// 精度类型提升（half / bfloat16_t -> float 累加，单次舍入写回）
// ============================================================
template <typename T>
struct AccType {
    using type = T;
};
template <>
struct AccType<half> {
    using type = float;
};
template <>
struct AccType<bfloat16_t> {
    using type = float;
};

template <typename T>
__simt_callee__ inline typename AccType<T>::type ToAcc(T x)
{
    if constexpr (std::is_same<T, half>::value) {
        return __half2float(x);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        return __bfloat162float(x);
    } else {
        return static_cast<typename AccType<T>::type>(x);
    }
}

template <typename T>
__simt_callee__ inline T FromAcc(typename AccType<T>::type x)
{
    if constexpr (std::is_same<T, half>::value) {
        return __float2half(x);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        return __float2bfloat16(x);
    } else {
        return static_cast<T>(x);
    }
}

// ============================================================
// Phase 1: 计算 linear_index（单维索引 + dim）
//   index 行主序坐标反解（indexStrides 快除），dim 维替换为 index[pos]
//   IsSubset（前段子集）场景额外输出 srcPos（src 展平位置，坐标式对应）
//   KeyT 为 linear_index/srcPos 的 key 类型（int16/int32/int64）
// ============================================================
template <typename IdxT, bool IsSubset, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void Phase1LinearIdxKernel(
    int64_t totalIndexNum, int32_t dimNormalized, int32_t rank,
    __gm__ const IdxT* index, __gm__ KeyT* linearIdxOut, __gm__ volatile KeyT* srcPosOut,
    __ubuf__ const int64_t* varStrides, __ubuf__ const int64_t* varDims,
    __ubuf__ const int64_t* indexStrides, __ubuf__ const uint64_t* indexDivMagic,
    __ubuf__ const uint64_t* indexDivShift, __ubuf__ const int64_t* srcStrides)
{
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * THREAD_NUM +
                       static_cast<int64_t>(threadIdx.x);
         pos < totalIndexNum;
         pos += static_cast<int64_t>(gridDim.x) * THREAD_NUM) {
        // 1. 坐标反解：pos -> index 行主序坐标 coord[0..rank-1]
        uint64_t rem = static_cast<uint64_t>(pos);
        int64_t lin = 0;
        int64_t srcPos = 0;
        for (int32_t d = 0; d < rank; d++) {
            uint64_t coord = Simt::UintDiv<uint64_t>(rem, indexDivMagic[d], indexDivShift[d]);
            rem = rem - coord * static_cast<uint64_t>(indexStrides[d]);
            if (d != dimNormalized) {
                lin += static_cast<int64_t>(coord) * varStrides[d];
            }
            if constexpr (IsSubset) {
                srcPos += static_cast<int64_t>(coord) * srcStrides[d];
            }
        }
        // 2. 读取索引并负值归一化
        int64_t j = static_cast<int64_t>(index[pos]);
        if (j < 0) {
            j += varDims[dimNormalized];
        }
        // 3. 防御性越界 clamp（MDE §5.5 要求上报错误；SIMT 内以 clamp 防越界访存）
        if (j < 0) {
            j = 0;
        } else if (j >= varDims[dimNormalized]) {
            j = varDims[dimNormalized] - 1;
        }
        // 4. 拼合线性索引：dim 维替换为 j
        lin += j * varStrides[dimNormalized];
        linearIdxOut[pos] = static_cast<KeyT>(lin);
        if constexpr (IsSubset) {
            srcPosOut[pos] = static_cast<KeyT>(srcPos);
        }
    }
}

// ============================================================
// Phase 3: 分段归约累加（段首线程单写者，无原子操作）
//   排序后同 target 元素连续，段首线程负责整段累加并写回
//   IsSubset（前段子集）场景读 src 走 srcPos 坐标式对应
// ============================================================
template <typename T, bool IsSubset, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM)
inline void Phase3ScatterAddKernel(
    int64_t totalIndexNum,
    __gm__ const T* src, __gm__ T* output,
    __gm__ const KeyT* sortedLinearIdx, __gm__ const int32_t* perm,
    __gm__ const KeyT* srcPos)
{
    using AccT = typename AccType<T>::type;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * THREAD_NUM +
                       static_cast<int64_t>(threadIdx.x);
         pos < totalIndexNum;
         pos += static_cast<int64_t>(gridDim.x) * THREAD_NUM) {
        int64_t target = static_cast<int64_t>(sortedLinearIdx[pos]);
        // 段首判据：pos 是该 target 段的第一个元素（全局判据，与核边界无关）
        if (pos > 0 && static_cast<int64_t>(sortedLinearIdx[pos - 1]) == target) {
            continue;
        }
        // 本线程拥有该段，串行累加至段尾
        AccT acc = static_cast<AccT>(0);
        int64_t k = pos;
        while (k < totalIndexNum && sortedLinearIdx[k] == target) {
            if constexpr (IsSubset) {
                acc += ToAcc<T>(src[srcPos[perm[k]]]);
            } else {
                acc += ToAcc<T>(src[perm[k]]);
            }
            k++;
        }
        // 读 var 拷贝值作为累加基数，单写者写回
        AccT base = ToAcc<T>(output[target]);
        output[target] = FromAcc<T>(base + acc);
    }
}

// ============================================================
// Process 入口：三阶段编排
// ============================================================
template <typename T, typename IdxT, typename CountT, bool IsSubset, typename KeyT>
__aicore__ inline void Process(GM_ADDR var, GM_ADDR index, GM_ADDR src,
                               GM_ADDR var_out, GM_ADDR workspace,
                               const CustomScatterAddTilingData* td)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    TPipe pipe;

    __gm__ T* varGm = reinterpret_cast<__gm__ T*>(var);
    __gm__ IdxT* idxGm = reinterpret_cast<__gm__ IdxT*>(index);
    __gm__ T* srcGm = reinterpret_cast<__gm__ T*>(src);
    __gm__ char* usrWs = reinterpret_cast<__gm__ char*>(
        AscendC::GetUserWorkspace(workspace));

    // inplace：var_out 与 var 为同一 GM_ADDR（框架 Output("var") 与 Input("var") 同名），
    // 无 Stage A 抄写，Phase3 直接读 var 原地累加写回。

    if (td->totalIndexNum == 0 || td->totalVarElems == 0) {
        return;
    }

    // 准备 UB 参数（strides/dims + magic/shift），scalar 写后 DataSyncBarrier
    LocalMemAllocator<Hardware::UB> ubAlloc;
    LocalTensor<int64_t> varStridesTensor = ubAlloc.Alloc<int64_t>(AlignAllocN(8, sizeof(int64_t)));
    LocalTensor<int64_t> varDimsTensor = ubAlloc.Alloc<int64_t>(AlignAllocN(8, sizeof(int64_t)));
    LocalTensor<int64_t> indexStridesTensor = ubAlloc.Alloc<int64_t>(AlignAllocN(8, sizeof(int64_t)));
    LocalTensor<uint64_t> indexMagicTensor = ubAlloc.Alloc<uint64_t>(AlignAllocN(8, sizeof(uint64_t)));
    LocalTensor<uint64_t> indexShiftTensor = ubAlloc.Alloc<uint64_t>(AlignAllocN(8, sizeof(uint64_t)));

    __ubuf__ int64_t* ubVarStrides = reinterpret_cast<__ubuf__ int64_t*>(varStridesTensor.GetPhyAddr());
    __ubuf__ int64_t* ubVarDims = reinterpret_cast<__ubuf__ int64_t*>(varDimsTensor.GetPhyAddr());
    __ubuf__ int64_t* ubIndexStrides = reinterpret_cast<__ubuf__ int64_t*>(indexStridesTensor.GetPhyAddr());
    __ubuf__ uint64_t* ubIndexMagic = reinterpret_cast<__ubuf__ uint64_t*>(indexMagicTensor.GetPhyAddr());
    __ubuf__ uint64_t* ubIndexShift = reinterpret_cast<__ubuf__ uint64_t*>(indexShiftTensor.GetPhyAddr());

    // srcStrides UB（仅 SUBSET 场景使用；SAME 场景也分配但不用，占用 64B 可忽略）
    LocalTensor<int64_t> srcStridesTensor = ubAlloc.Alloc<int64_t>(AlignAllocN(8, sizeof(int64_t)));
    __ubuf__ int64_t* ubSrcStrides = reinterpret_cast<__ubuf__ int64_t*>(srcStridesTensor.GetPhyAddr());

    int32_t rank = td->varRank;
    for (int32_t d = 0; d < rank; d++) {
        ubVarStrides[d] = td->varStrides[d];
        ubVarDims[d] = td->varDims[d];
        ubIndexStrides[d] = td->indexStrides[d];
        uint64_t magic = 0;
        uint64_t shift = 0;
        GetUintDivMagicAndShift<uint64_t>(magic, shift,
            static_cast<uint64_t>(td->indexStrides[d]));
        ubIndexMagic[d] = magic;
        ubIndexShift[d] = shift;
        if constexpr (IsSubset) {
            ubSrcStrides[d] = td->srcStrides[d];
        }
    }
    DataSyncBarrier<MemDsbT::UB>();

    __gm__ KeyT* linearIdxGm =
        reinterpret_cast<__gm__ KeyT*>(usrWs + td->wsLinearIdxOff);
    __gm__ KeyT* srcPosGm = linearIdxGm;  // SAME 场景 dummy；SUBSET 场景指向 srcPos 段
    if constexpr (IsSubset) {
        srcPosGm = reinterpret_cast<__gm__ KeyT*>(usrWs + td->wsSrcPosOff);
    }

    // === Phase 1: 计算 linear_idx（workspace 段2；SUBSET 额外写 srcPos 段5） ===
    asc_vf_call<Phase1LinearIdxKernel<IdxT, IsSubset, KeyT>>(
        dim3(THREAD_NUM), td->totalIndexNum, td->dimNormalized, rank,
        idxGm, linearIdxGm, srcPosGm,
        ubVarStrides, ubVarDims, ubIndexStrides, ubIndexMagic, ubIndexShift,
        ubSrcStrides);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    SyncAll();

    // === Phase 2: SortLib radix sort（升序排序 linear_idx） ===
    SortLib::SortParams p;
    p.numTileData = td->numTileData;
    p.tileCount = td->tileCount;
    p.activeCores = td->activeCores;
    p.tmpUbSize = td->tmpUbSize;
    p.totalElements = td->totalIndexNum;
    p.isSingleCore = td->isSingleCore;

    __gm__ KeyT* sortedGm =
        reinterpret_cast<__gm__ KeyT*>(usrWs + td->wsSortedOff);
    __gm__ int32_t* permGm =
        reinterpret_cast<__gm__ int32_t*>(usrWs + td->wsPermOff);

    SortLib::SortInvoke<KeyT, int32_t, CountT, false>(
        &pipe, linearIdxGm, sortedGm, permGm, usrWs, p);
    SyncAll();

    // === Phase 3: 分段归约累加（inplace：读 var 原地累加写回） ===
    asc_vf_call<Phase3ScatterAddKernel<T, IsSubset, KeyT>>(
        dim3(THREAD_NUM), td->totalIndexNum, srcGm, varGm, sortedGm, permGm, srcPosGm);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
}

}  // namespace NsScatterAdd

#endif
