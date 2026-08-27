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
 * \file scatter_elements_with_sorted.h
 * \brief 确定性（WithSorted）三段式 SIMT/SIMD 内核：LinearIndex(SIMT) → Sort(radix) → 顺序分组累加(SIMT)。
 *
 * 本路径仅在 tilingKey 前缀提升为 2xxxxxx（isDeterministic && reduction=add && 方案A启用 &&
 * dtype ∈ {FP16,FP32,BF16}）时被调度，与 scatter_add_with_sorted / PR custom_scatter_add 的
 * 全局分段单写者算法一致（MDE §5），但适配 scatter_elements_v2 的**非 inplace** 语义：
 *   Stage-0: data(var) -> y(output) 全量拷贝（使 y[target] 含正确的累加基数）
 *   Phase 1: 计算 linear_index（dim 维替换为 index 值），SUBSET 时补 srcPos
 *   Phase 2: SortLib radix sort（升序排序 linear_idx，单/多核自动切换）
 *   Phase 3: 分段归约累加（段首线程单写者，无原子操作），写回 y[target] = y[target] + sum(updates)
 */

#ifndef SORT_LIB_SCATTER_ELEMENTS_V2_WITH_SORTED_H_
#define SORT_LIB_SCATTER_ELEMENTS_V2_WITH_SORTED_H_

#include <type_traits>

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
// 公共 SortLib 库（index/sort_lib）：kernel 编译在 staging 目录 build/tbe/ascendc/ 下进行，
// 各算子 op_kernel/ 被平铺为 <staging>/<op_name>/，故从 scatter_elements_v2/arch35/ 上溯
// 两级至 staging 根，再进入 sort_lib/arch35/（依赖由 CMake DEPENDENCIES=sort_lib 保证落地）
#include "../../sort_lib/arch35/sort_lib.h"

namespace ScatterElements {

// REDU_NONE/REDU_ADD/REDU_MUL 已在 scatter_elements.h 定义（apt.cpp 总是先包含它）
// WithSorted 专用：最后写者赢归约（reduction=none 实验用，非 scatter_elements.h 的枚举值）
constexpr uint32_t REDU_LAST = 3;

constexpr uint32_t WITH_SORTED_THREAD_NUM = 1024;
constexpr int64_t WITH_SORTED_UB_ALIGN = 32;
constexpr int64_t WITH_SORTED_UB_ALIGN_MASK = WITH_SORTED_UB_ALIGN - 1;

__aicore__ inline int64_t WithSortedAlignAllocN(int64_t n, int64_t elemSize)
{
    int64_t totalBytes = n * elemSize;
    return ((totalBytes + WITH_SORTED_UB_ALIGN_MASK) / WITH_SORTED_UB_ALIGN) * WITH_SORTED_UB_ALIGN / elemSize;
}

// ============================================================
// 精度类型提升（half / bfloat16_t -> float 累加，单次舍入写回）
// int8_t -> int32_t 累加（8 位逐元素累加会溢出，与普通路径 CAST_T 语义一致）
// ============================================================
template <typename T>
struct WithSortedAccType {
    using type = T;
};
template <>
struct WithSortedAccType<half> {
    using type = float;
};
template <>
struct WithSortedAccType<bfloat16_t> {
    using type = float;
};
template <>
struct WithSortedAccType<int8_t> {
    using type = int32_t;
};
template <>
struct WithSortedAccType<uint8_t> {
    using type = int32_t;
};
template <>
struct WithSortedAccType<int16_t> {
    using type = int32_t;
};

template <typename T>
__simt_callee__ inline typename WithSortedAccType<T>::type WithSortedToAcc(T x)
{
    if constexpr (std::is_same<T, half>::value) {
        return __half2float(x);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        return __bfloat162float(x);
    } else {
        return static_cast<typename WithSortedAccType<T>::type>(x);
    }
}

template <typename T>
__simt_callee__ inline T WithSortedFromAcc(typename WithSortedAccType<T>::type x)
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
// Stage-0: data(var) -> y(output) 全量拷贝（非 inplace 适配）
// ============================================================
// 硬件无 GM->GM 直连通路，必须经 UB 中转：DataCopyPad 仅提供
// GM->UB(MTE2, 4 参数带 padParams) 与 UB->GM(MTE3, 3 参数) 两种形态。
// 单块缓冲 + MTE3/MTE2 事件对保证读写不相互覆盖，与确定性路径 CopyToY 一致。
template <typename DATA_T>
__aicore__ inline void WithSortedCopyDataToY(GM_ADDR data, GM_ADDR y, int64_t dataAxis, int64_t loopLength)
{
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockNum = GetBlockNum();

    GlobalTensor<DATA_T> dataGm;
    GlobalTensor<DATA_T> yGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ DATA_T*>(data));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DATA_T*>(y));

    int64_t normBlockData = (dataAxis + blockNum - 1) / blockNum;
    if (normBlockData < 1) {
        normBlockData = 1;
    }
    int64_t usedCoreNum = (dataAxis + normBlockData - 1) / normBlockData;
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    int64_t tailBlockData = dataAxis - (usedCoreNum - 1) * normBlockData;
    if (blockIdx >= usedCoreNum) {
        return;
    }
    int64_t curCoreData = (blockIdx != (usedCoreNum - 1)) ? normBlockData : tailBlockData;
    int64_t offset = static_cast<int64_t>(blockIdx) * normBlockData;

    if (loopLength < 1) {
        loopLength = 1;
    }

    // UB 中转缓冲：与本文件其余 UB 分配保持同一套 LocalMemAllocator 语义
    // （Stage-0 结束即 SyncAll，后续 phase 的 ubAlloc 可安全复用同一段地址）
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    LocalTensor<DATA_T> copyLocal = ubAlloc.Alloc<DATA_T>(
        static_cast<uint32_t>(WithSortedAlignAllocN(loopLength, sizeof(DATA_T))));

    event_t eventMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    event_t eventMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

    // GM->UB->GM 逐段搬运，一次最多 loopLength 个元素（tiling 已按 UB 容量对齐）
    while (curCoreData > 0) {
        int64_t copyLen = (curCoreData > loopLength) ? loopLength : curCoreData;
        DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(copyLen * sizeof(DATA_T)),
                                        static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPadExtParams<DATA_T> padParams = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                  static_cast<DATA_T>(0)};
        DataCopyPad(copyLocal, dataGm[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_MTE3>(eventMte2ToMte3);
        WaitFlag<HardEvent::MTE2_MTE3>(eventMte2ToMte3);
        DataCopyPad(yGm[offset], copyLocal, copyParams);
        offset += copyLen;
        curCoreData -= copyLen;
        if (curCoreData > 0) {
            // 下一轮复用同一块 UB，需等本轮 MTE3 读完再被 MTE2 覆写
            SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
        }
    }
}

// ============================================================
// Phase 1: 计算 linear_index（单维索引 + dim + 前段子集）
// ============================================================
template <typename IdxT, bool IsSubset, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(WITH_SORTED_THREAD_NUM) inline void WithSortedPhase1LinearIdxKernel(
    int64_t totalIndexNum, int32_t dimNormalized, int32_t rank, int64_t varAxisDim, __gm__ const IdxT* index,
    __gm__ KeyT* linearIdxOut, __gm__ volatile KeyT* srcPosOut, __ubuf__ const int64_t* varStrides,
    __ubuf__ const int64_t* indexStrides, __ubuf__ const uint64_t* indexDivMagic,
    __ubuf__ const uint64_t* indexDivShift, __ubuf__ const int64_t* srcStrides)
{
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * WITH_SORTED_THREAD_NUM + static_cast<int64_t>(threadIdx.x);
         pos < totalIndexNum; pos += static_cast<int64_t>(gridDim.x) * WITH_SORTED_THREAD_NUM) {
        // 1. 坐标反解：pos -> index 行主序坐标 coord[0..rank-1]（indexStrides 快除）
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
        // 2. 读取索引并负值归一化（补 varAxisDim=scatter 轴 data 尺寸），越界 clamp 防越界访存
        int64_t j = static_cast<int64_t>(index[pos]);
        if (j < 0) {
            j += varAxisDim;
        }
        if (j < 0) {
            j = 0;
        } else if (j >= varAxisDim) {
            j = varAxisDim - 1;
        }
        // 3. dim 维替换为 j，拼合线性索引
        lin += j * varStrides[dimNormalized];
        linearIdxOut[pos] = static_cast<KeyT>(lin);
        if constexpr (IsSubset) {
            srcPosOut[pos] = static_cast<KeyT>(srcPos);
        }
    }
}

// ============================================================
// Phase 3: 分段归约（段首线程单写者，无原子操作）
// ReduMode: REDU_ADD=求和累加（add 确定性核心）；REDU_LAST=最后写者赢（none）
// ============================================================
template <typename T, bool IsSubset, typename KeyT, int ReduMode>
__simt_vf__ __aicore__ __launch_bounds__(WITH_SORTED_THREAD_NUM) inline void WithSortedPhase3ScatterAddKernel(
    int64_t totalIndexNum, __gm__ const T* src, __gm__ T* output, __gm__ const KeyT* sortedLinearIdx,
    __gm__ const int32_t* perm, __gm__ const KeyT* srcPos)
{
    using AccT = typename WithSortedAccType<T>::type;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * WITH_SORTED_THREAD_NUM + static_cast<int64_t>(threadIdx.x);
         pos < totalIndexNum; pos += static_cast<int64_t>(gridDim.x) * WITH_SORTED_THREAD_NUM) {
        int64_t target = static_cast<int64_t>(sortedLinearIdx[pos]);
        // 段首判据：pos 是该 target 段的第一个元素（全局判据，与核边界无关）
        if (pos > 0 && static_cast<int64_t>(sortedLinearIdx[pos - 1]) == target) {
            continue;
        }
        if constexpr (ReduMode == REDU_ADD) {
            // 本线程拥有该段，串行累加至段尾
            AccT acc = static_cast<AccT>(0);
            int64_t k = pos;
            while (k < totalIndexNum && sortedLinearIdx[k] == target) {
                if constexpr (IsSubset) {
                    acc += WithSortedToAcc<T>(src[srcPos[perm[k]]]);
                } else {
                    acc += WithSortedToAcc<T>(src[perm[k]]);
                }
                k++;
            }
            // 读 y 拷贝值作为累加基数（非 inplace：y 已由 Stage-0 复制 data），单写者写回
            AccT base = WithSortedToAcc<T>(output[target]);
            output[target] = WithSortedFromAcc<T>(base + acc);
        } else {
            // REDU_LAST：取本段 pos 最大（= perm 序最后）的更新，与旧确定性路径逐元素
            // 顺序覆盖语义一致（pos 序 = 原 updates 行主序）；多位置更新不再被求和
            int64_t k = pos;
            int64_t last = pos;
            while (k < totalIndexNum && sortedLinearIdx[k] == target) {
                last = k;
                k++;
            }
            if constexpr (IsSubset) {
                output[target] = src[srcPos[perm[last]]];
            } else {
                output[target] = src[perm[last]];
            }
        }
    }
}

// ============================================================
// 三段式 Process<CountT, IsSubset, KeyT>
// ============================================================
template <typename T, typename IdxT, typename CountT, bool IsSubset, typename KeyT, int ReduMode = REDU_ADD>
__aicore__ inline void WithSortedProcess(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR output,
                                         GM_ADDR workspace, const ScatterElementsV2AscTilingData* td)
{
    TPipe pipe;

    __gm__ T* varGm = reinterpret_cast<__gm__ T*>(var);
    __gm__ IdxT* idxGm = reinterpret_cast<__gm__ IdxT*>(indices);
    __gm__ T* srcGm = reinterpret_cast<__gm__ T*>(updates);
    __gm__ T* yGm = reinterpret_cast<__gm__ T*>(output);
    __gm__ char* usrWs = reinterpret_cast<__gm__ char*>(AscendC::GetUserWorkspace(workspace));

    if (td->indicesTotalNum == 0 || td->dataAxis == 0) {
        return;
    }

    // === Stage-0: data(var) -> y(output) 全量拷贝（非 inplace 基数） ===
    WithSortedCopyDataToY<T>(var, output, td->dataAxis, td->loopLength);
    // 拷贝末尾由 MTE3 写 y，需等 MTE3 落盘后再放行核内后续访问；
    // SyncAll 保证跨核可见（各核拷贝块可能被别核 Phase3 读）
    event_t eventMte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventMte3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventMte3ToS);
    SyncAll();

    int32_t rank = td->rank;
    // 局部 stride 缓冲按 8 维宣告（UB 缓冲已按 WithSortedAlignAllocN(8,...) 预留 8 个，见下方分配）：
    // rank==8 时 for(d < rank) 会触达 d==7（末列）。宿主 ComputeStride 仅填 rank_-1 个 stride
    // （indicesStride_/dataStride_/updatesStride_ 属 TILING_ARRAY_LEN=7，rank=8 时填 [0..6]），
    // 末列 stride 隐含为 1，与确定性模板 CalcOffset / 普通模板 SimtComputeDim8 的「末列 stride=1」
    // 约定一致（dim7Idx/.. 直接作余数、不乘 stride）。
    int64_t indexStridesBuf[8];
    int64_t dataStridesBuf[8];
    int64_t updatesStridesBuf[8];
    for (int32_t d = 0; d < 7; ++d) {
        indexStridesBuf[d] = static_cast<int64_t>(td->indicesStride[d]);
        dataStridesBuf[d] = static_cast<int64_t>(td->dataStride[d]);
        updatesStridesBuf[d] = static_cast<int64_t>(td->updatesStride[d]);
    }
    indexStridesBuf[7] = 1;
    dataStridesBuf[7] = 1;
    updatesStridesBuf[7] = 1;

    // 准备 UB 参数（strides + magic/shift），scalar 写后 DataSyncBarrier
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    LocalTensor<int64_t> varStridesTensor = ubAlloc.Alloc<int64_t>(WithSortedAlignAllocN(8, sizeof(int64_t)));
    LocalTensor<int64_t> indexStridesTensor = ubAlloc.Alloc<int64_t>(WithSortedAlignAllocN(8, sizeof(int64_t)));
    LocalTensor<uint64_t> indexMagicTensor = ubAlloc.Alloc<uint64_t>(WithSortedAlignAllocN(8, sizeof(uint64_t)));
    LocalTensor<uint64_t> indexShiftTensor = ubAlloc.Alloc<uint64_t>(WithSortedAlignAllocN(8, sizeof(uint64_t)));
    LocalTensor<int64_t> srcStridesTensor = ubAlloc.Alloc<int64_t>(WithSortedAlignAllocN(8, sizeof(int64_t)));

    __ubuf__ int64_t* ubVarStrides = reinterpret_cast<__ubuf__ int64_t*>(varStridesTensor.GetPhyAddr());
    __ubuf__ int64_t* ubIndexStrides = reinterpret_cast<__ubuf__ int64_t*>(indexStridesTensor.GetPhyAddr());
    __ubuf__ uint64_t* ubIndexMagic = reinterpret_cast<__ubuf__ uint64_t*>(indexMagicTensor.GetPhyAddr());
    __ubuf__ uint64_t* ubIndexShift = reinterpret_cast<__ubuf__ uint64_t*>(indexShiftTensor.GetPhyAddr());
    __ubuf__ int64_t* ubSrcStrides = reinterpret_cast<__ubuf__ int64_t*>(srcStridesTensor.GetPhyAddr());

    for (int32_t d = 0; d < rank; d++) {
        ubVarStrides[d] = dataStridesBuf[d];
        ubIndexStrides[d] = indexStridesBuf[d];
        uint64_t magic = 0;
        uint64_t shift = 0;
        if (d < 7) {
            GetUintDivMagicAndShift<uint64_t>(magic, shift, static_cast<uint64_t>(indexStridesBuf[d]));
        } else {
            // d==7（末列，仅 rank==8 触达）：stride 隐含为 1，快除参数为 magic=1/shift=0
            // （UintDiv(x,1,0) == x）。不做 GetUintDivMagicAndShift——该函数在本路径/旧模板
            // 仅对真实 stride(>=2) 调用，避免依赖其对 divisor=1 的行为。
            magic = 1;
            shift = 0;
        }
        ubIndexMagic[d] = magic;
        ubIndexShift[d] = shift;
        if constexpr (IsSubset) {
            ubSrcStrides[d] = updatesStridesBuf[d];
        }
    }
    DataSyncBarrier<MemDsbT::UB>();

    __gm__ KeyT* linearIdxGm = reinterpret_cast<__gm__ KeyT*>(usrWs + td->wsLinearIdxOff);
    __gm__ KeyT* srcPosGm = linearIdxGm; // SAME 场景 dummy；SUBSET 场景指向 srcPos 段
    if constexpr (IsSubset) {
        srcPosGm = reinterpret_cast<__gm__ KeyT*>(usrWs + td->wsSrcPosOff);
    }

    // === Phase 1: 计算 linear_idx（workspace 段2；SUBSET 额外写 srcPos） ===
    asc_vf_call<WithSortedPhase1LinearIdxKernel<IdxT, IsSubset, KeyT>>(
        dim3(WITH_SORTED_THREAD_NUM), td->indicesTotalNum, td->dimNormalized, rank, td->varAxisDim, idxGm,
        (__gm__ KeyT*)linearIdxGm, (__gm__ volatile KeyT*)srcPosGm, ubVarStrides, ubIndexStrides, ubIndexMagic,
        ubIndexShift, ubSrcStrides);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    SyncAll();

    // === Phase 2: SortLib radix sort（升序排序 linear_idx） ===
    SortLib::SortParams p;
    p.numTileData = td->numTileData;
    p.tileCount = td->tileCount;
    p.activeCores = td->activeCores;
    p.tmpUbSize = td->tmpUbSize;
    p.totalElements = td->indicesTotalNum;
    p.isSingleCore = td->isSingleCore;

    __gm__ KeyT* sortedGm = reinterpret_cast<__gm__ KeyT*>(usrWs + td->wsSortedOff);
    __gm__ int32_t* permGm = reinterpret_cast<__gm__ int32_t*>(usrWs + td->wsPermOff);

    // SortLib 的 workspace 基 = usrWs + 0（host wsLinearIdxOff 已跳过 multiSortWsBytes）
    SortLib::SortInvoke<KeyT, int32_t, CountT, false>(&pipe, (__gm__ KeyT*)linearIdxGm, (__gm__ KeyT*)sortedGm,
                                                      (__gm__ int32_t*)permGm, (__gm__ char*)(usrWs + 0), p);
    SyncAll();

    // === Phase 3: 分段归约（REDU_ADD 累加 / REDU_LAST 最后写者赢，读 y 基数写回 y） ===
    asc_vf_call<WithSortedPhase3ScatterAddKernel<T, IsSubset, KeyT, ReduMode>>(
        dim3(WITH_SORTED_THREAD_NUM), td->indicesTotalNum, (__gm__ const T*)srcGm, (__gm__ T*)yGm,
        (__gm__ const KeyT*)sortedGm, (__gm__ const int32_t*)permGm, (__gm__ const KeyT*)srcPosGm);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
}

// ============================================================
// 宿主类：按 tilingData 的 dtype/indices/countMode/shapeMode/keySize 运行时 dispatch
// ReduMode：REDU_ADD=求和累加（add），REDU_LAST=最后写者赢（none 实验）
// ============================================================
template <typename T, typename IDX_T, int ReduMode = REDU_ADD>
class KernelScatterElementsWithSorted {
public:
    __aicore__ inline KernelScatterElementsWithSorted(const ScatterElementsV2AscTilingData* tilingData,
                                                      AscendC::TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace)
    {
        var_ = var;
        indices_ = indices;
        updates_ = updates;
        y_ = y;
        workspace_ = workspace;
    }

    __aicore__ inline void Process()
    {
        const int32_t countMode = tilingData_->countMode;                   // 0=uint32, 1=int64 计数
        const int32_t shapeMode = tilingData_->shapeMode;                   // 0=SAME, 1=SUBSET
        const int32_t keySize = static_cast<int32_t>(tilingData_->keySize); // 2/4/8

        // 按 countMode × shapeMode × keySize 组合 dispatch（编译期实例化，避免运行时 SIMT 分支开销）
        if (countMode == 0) { // uint32_t 计数
            if (shapeMode == 0) {
                DispatchKey<false, uint32_t>(keySize);
            } else {
                DispatchKey<true, uint32_t>(keySize);
            }
        } else { // int64_t 计数
            if (shapeMode == 0) {
                DispatchKey<false, int64_t>(keySize);
            } else {
                DispatchKey<true, int64_t>(keySize);
            }
        }
    }

private:
    template <bool IsSubset, typename CountT>
    __aicore__ inline void DispatchKey(int32_t keySize)
    {
        // keySize = td->keySize（2=int16, 4=int32, 8=int64）
        if (keySize == 2) {
            WithSortedProcess<T, IDX_T, CountT, IsSubset, int16_t, ReduMode>(var_, indices_, updates_, y_, workspace_,
                                                                             tilingData_);
        } else if (keySize == 4) {
            WithSortedProcess<T, IDX_T, CountT, IsSubset, int32_t, ReduMode>(var_, indices_, updates_, y_, workspace_,
                                                                             tilingData_);
        } else {
            WithSortedProcess<T, IDX_T, CountT, IsSubset, int64_t, ReduMode>(var_, indices_, updates_, y_, workspace_,
                                                                             tilingData_);
        }
    }

    const ScatterElementsV2AscTilingData* tilingData_;
    AscendC::TPipe* pipe_;
    GM_ADDR var_ = nullptr;
    GM_ADDR indices_ = nullptr;
    GM_ADDR updates_ = nullptr;
    GM_ADDR y_ = nullptr;
    GM_ADDR workspace_ = nullptr;
};

} // namespace ScatterElements

#endif // SORT_LIB_SCATTER_ELEMENTS_V2_WITH_SORTED_H_
