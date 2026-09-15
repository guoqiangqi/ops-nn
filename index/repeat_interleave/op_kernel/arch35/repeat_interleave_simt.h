/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_simt.h
 * \brief RepeatInterleave SIMT kernel: 支持任意 rank/任意 axis/任意非零 strides 的非连续视图输入
 *        方案: 无状态逐元素映射(输出全局下标 -> 输出坐标 -> rowMap查源行 -> stride点积);
 *        rowMap 两步构建: 阶段1-3 算 repeats 前缀和 prefix[M+1], 阶段4 按行粒度核间交错认领,
 *        把每源行区间 [prefix[i], prefix[i+1]) 展开填入 rowMap, 阶段5 主拷贝逐元素查表拷贝,
 *        详见 docs/repeat_interleave_simt_无状态逐元素映射方案.md
 */

#ifndef REPEAT_INTERLEAVE_SIMT_H
#define REPEAT_INTERLEAVE_SIMT_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "simt_api/asc_simt.h"

namespace RepeatInterleave {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t SIMT_THREAD_NUM_MAX = 512;
#else
constexpr uint32_t SIMT_THREAD_NUM_MAX = 2048;
#endif

constexpr uint32_t SIMT_MAX_DIM_NUM = 8;
// UB 参数区布局(uint64): [0,8)=outStrides [8,16)=xStrides
constexpr uint32_t SIMT_PARAM_OUT_STRIDE_BASE = 0;
constexpr uint32_t SIMT_PARAM_X_STRIDE_BASE = 8;
constexpr uint32_t SIMT_PARAM_BUF_SIZE = SIMT_MAX_DIM_NUM * 2 * sizeof(uint64_t);

/*!
 * \brief 阶段1: repeats 分块求和, 每线程按全局线程号轮转认领块, 段和写入 partials[g]
 */
template <typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveScanSum(
    __gm__ U* repeatsGm, __gm__ int64_t* partials, uint64_t coreIdx, uint64_t coreNum, uint64_t threadNum,
    uint64_t chunkTotal, uint64_t chunkRows, uint64_t repeatAxisSize, uint64_t isRepeatScalar)
{
    // 块在核间交错认领(核号优先于线程号): G < 总线程数时, 块均匀散到所有核,
    // 避免负载集中在低编号核; gid 与 [0, coreNum*threadNum) 仍为双射, 块覆盖不变
    uint64_t gid = static_cast<uint64_t>(threadIdx.x) * coreNum + coreIdx;
    uint64_t stride = coreNum * threadNum;
    for (uint64_t g = gid; g < chunkTotal; g += stride) {
        uint64_t lo = g * chunkRows;
        uint64_t hi = lo + chunkRows;
        if (hi > repeatAxisSize) {
            hi = repeatAxisSize;
        }
        uint64_t sum = 0;
        for (uint64_t i = lo; i < hi; i++) {
            // 单元素 repeats(标量语义)时统一读 repeats[0], 避免越界
            int64_t rep = isRepeatScalar != 0 ? static_cast<int64_t>(repeatsGm[0]) : static_cast<int64_t>(repeatsGm[i]);
            if (rep > 0) {
                sum += static_cast<uint64_t>(rep);
            }
        }
        partials[g] = static_cast<int64_t>(sum);
    }
}
/*!
 * \brief 阶段2: 仅核0单线程, 对 partials[0..chunkTotal) 做不含自身扫描(原位)
 */
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveScanPartials(
    __gm__ int64_t* partials, uint64_t chunkTotal)
{
    if (threadIdx.x == 0) {
        int64_t running = 0;
        for (uint64_t g = 0; g < chunkTotal; g++) {
            int64_t value = partials[g];
            partials[g] = running;
            running += value;
        }
    }
}

/*!
 * \brief 阶段3: 以 partials[g](已变为基础偏移)为起点回填 prefix: prefix[i] = 行i在输出轴上的起点;
 *        最后一块顺手补 prefix[M] = R, rep=0 空行 prefix 前后相等, 二分查找天然跳过
 */
template <typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveScanFillPrefix(
    __gm__ U* repeatsGm, __gm__ int64_t* partials, __gm__ int64_t* prefix, uint64_t coreIdx, uint64_t coreNum,
    uint64_t threadNum, uint64_t chunkTotal, uint64_t chunkRows, uint64_t repeatAxisSize, uint64_t isRepeatScalar)
{
    // 与阶段1保持一致的核间交错认领(块映射必须逐块相同, 偏移才能对上)
    uint64_t gid = static_cast<uint64_t>(threadIdx.x) * coreNum + coreIdx;
    uint64_t stride = coreNum * threadNum;
    for (uint64_t g = gid; g < chunkTotal; g += stride) {
        uint64_t running = static_cast<uint64_t>(partials[g]);
        uint64_t lo = g * chunkRows;
        uint64_t hi = lo + chunkRows;
        if (hi > repeatAxisSize) {
            hi = repeatAxisSize;
        }
        for (uint64_t i = lo; i < hi; i++) {
            prefix[i] = static_cast<int64_t>(running);
            int64_t rep = isRepeatScalar != 0 ? static_cast<int64_t>(repeatsGm[0]) : static_cast<int64_t>(repeatsGm[i]);
            if (rep > 0) {
                running += static_cast<uint64_t>(rep);
            }
        }
        if (hi == repeatAxisSize) {
            prefix[repeatAxisSize] = static_cast<int64_t>(running); // prefix[M] = R
        }
    }
}

/*!
 * \brief 阶段4: rowMap 展开。按行粒度核间交错认领, 每源行 i 把区间 [prefix[i], prefix[i+1])
 *        内全部填 i; rep=0 空行区间为空自然跳过, 无需读 repeats
 */
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandRowMap(
    __gm__ int64_t* prefix, __gm__ int32_t* rowMap, uint64_t coreIdx, uint64_t coreNum, uint64_t threadNum,
    uint64_t repeatAxisSize, uint64_t totalRepeatSum)
{
    // 行粒度交错认领: M 行摊给全部核×线程(发牌式), 相比块粒度认领, 展开负载不再集中于持块线程
    uint64_t gid = static_cast<uint64_t>(threadIdx.x) * coreNum + coreIdx;
    uint64_t stride = coreNum * threadNum;
    for (uint64_t i = gid; i < repeatAxisSize; i += stride) {
        uint64_t base = static_cast<uint64_t>(prefix[i]);
        uint64_t end = static_cast<uint64_t>(prefix[i + 1]);
        for (uint64_t r = base; r < end; r++) {
            if (r < totalRepeatSum) { // 越界保护: 前提 outputSize == sum(repeats) 由调用方保证
                rowMap[r] = static_cast<int32_t>(i);
            }
        }
    }
}

/*!
 * \brief 阶段5: 主拷贝。yGm 已在 Init 时烘焙本核偏移, 线程组按局部下标轮转写出;
 *        全局编号 out = outBase + local 用于坐标分解(除以 outStrides[k]), repeat 轴查 rowMap 得源行,
 *        输入地址 = Σ_{k≠axis} coord[k]*xStrides[k] + i*xStrides[axis]
 */
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSimtCopyMain(
    __gm__ T* xGm, __gm__ int32_t* rowMap, __gm__ T* yGm, __ubuf__ uint64_t* params, uint64_t outBase,
    uint64_t coreOutNum, uint64_t rank, uint64_t axis)
{
    for (uint64_t local = static_cast<uint64_t>(threadIdx.x); local < coreOutNum;
         local += static_cast<uint64_t>(blockDim.x)) {
        uint64_t out = outBase + local;
        uint64_t rem = out;
        uint64_t addr = 0;
        for (uint64_t k = 0; k + 1 < rank; k++) {
            uint64_t stride = params[SIMT_PARAM_OUT_STRIDE_BASE + k];
            uint64_t coord = rem / stride;
            rem -= coord * stride;
            uint64_t srcIdx = (k == axis) ? static_cast<uint64_t>(rowMap[coord]) : coord;
            addr += srcIdx * params[SIMT_PARAM_X_STRIDE_BASE + k];
        }
        uint64_t srcIdx = (rank - 1 == axis) ? static_cast<uint64_t>(rowMap[rem]) : rem;
        addr += srcIdx * params[SIMT_PARAM_X_STRIDE_BASE + rank - 1];
        yGm[local] = xGm[addr];
    }
}

template <typename T, typename U>
class RepeatInterleaveSimtImpl {
public:
    __aicore__ inline RepeatInterleaveSimtImpl(TPipe& pipe, const RepeatInterleaveTilingKernelDataSimt& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> paramBuf_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_; // 已烘焙本核输出偏移
    const RepeatInterleaveTilingKernelDataSimt& tilingData_;
    __gm__ int64_t* partialsAddr_ = nullptr;
    __gm__ int64_t* prefixAddr_ = nullptr;
    __gm__ int32_t* rowMapAddr_ = nullptr;
    __ubuf__ uint64_t* paramAddr_ = nullptr;
    uint64_t outBase_ = 0;
    uint64_t rank_ = 0;
    uint64_t axis_ = 0;
};

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    // 分核在 tiling 中完成(former/tail), 核间偏移直接烘焙进 y 的 GM 地址
    uint64_t coreIdx = static_cast<uint64_t>(GetBlockIdx());
    outBase_ = coreIdx * static_cast<uint64_t>(tilingData_.formerCoreOutNum);
    yGm_.SetGlobalBuffer((__gm__ T*)y + outBase_);

    __gm__ uint8_t* userWs = (__gm__ uint8_t*)workspace;
    partialsAddr_ = reinterpret_cast<__gm__ int64_t*>(userWs + tilingData_.partialsOffset);
    prefixAddr_ = reinterpret_cast<__gm__ int64_t*>(userWs + tilingData_.prefixOffset);
    rowMapAddr_ = reinterpret_cast<__gm__ int32_t*>(userWs + tilingData_.rowMapOffset);

    rank_ = static_cast<uint64_t>(tilingData_.rank);
    axis_ = static_cast<uint64_t>(tilingData_.axis);

    // tiling 预计算参数装入 UB, VF 内经 __ubuf__ 访问
    pipe_.InitBuffer(paramBuf_, SIMT_PARAM_BUF_SIZE);
    LocalTensor<uint64_t> paramLocal = paramBuf_.Get<uint64_t>();
    for (uint32_t k = 0; k < SIMT_MAX_DIM_NUM; k++) {
        paramLocal(SIMT_PARAM_OUT_STRIDE_BASE + k) = static_cast<uint64_t>(tilingData_.outStrides[k]);
        paramLocal(SIMT_PARAM_X_STRIDE_BASE + k) = static_cast<uint64_t>(tilingData_.xStrides[k]);
    }
    DataSyncBarrier<MemDsbT::UB>();
    paramAddr_ = (__ubuf__ uint64_t*)(paramLocal.GetPhyAddr());
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    uint64_t coreIdx = static_cast<uint64_t>(GetBlockIdx());
    uint64_t coreNum = static_cast<uint64_t>(tilingData_.usedCoreNum);
    uint64_t threadNum = static_cast<uint64_t>(tilingData_.threadNum);
    uint64_t chunkTotal = static_cast<uint64_t>(tilingData_.scanChunkTotal);
    uint64_t chunkRows = static_cast<uint64_t>(tilingData_.scanChunkRows);
    uint64_t repeatAxisSize = static_cast<uint64_t>(tilingData_.repeatAxisSize);
    uint64_t totalRepeatSum = static_cast<uint64_t>(tilingData_.totalRepeatSum);
    uint64_t isRepeatScalar = static_cast<uint64_t>(tilingData_.isRepeatScalar);
    __gm__ U* repeatsAddr = (__gm__ U*)(repeatsGm_.GetPhyAddr());
    bool active = coreIdx < coreNum;

    // 阶段1: repeats 分块求和
    if (active) {
        asc_vf_call<RepeatInterleaveScanSum<U>>(dim3(static_cast<uint32_t>(threadNum)), repeatsAddr, partialsAddr_,
                                                coreIdx, coreNum, threadNum, chunkTotal, chunkRows, repeatAxisSize,
                                                isRepeatScalar);
    }
    SyncAll();
    // 阶段2: 单线程扫描段偏移(仅核0)
    if (coreIdx == 0) {
        asc_vf_call<RepeatInterleaveScanPartials>(dim3(static_cast<uint32_t>(threadNum)), partialsAddr_, chunkTotal);
    }
    SyncAll();
    // 阶段3: 回填 prefix[M+1]
    if (active) {
        asc_vf_call<RepeatInterleaveScanFillPrefix<U>>(dim3(static_cast<uint32_t>(threadNum)), repeatsAddr,
                                                       partialsAddr_, prefixAddr_, coreIdx, coreNum, threadNum,
                                                       chunkTotal, chunkRows, repeatAxisSize, isRepeatScalar);
    }
    SyncAll();
    // 阶段4: 按行粒度展开 rowMap (区间 [prefix[i], prefix[i+1]) 填 i)
    if (active) {
        asc_vf_call<RepeatInterleaveExpandRowMap>(dim3(static_cast<uint32_t>(threadNum)), prefixAddr_, rowMapAddr_,
                                                  coreIdx, coreNum, threadNum, repeatAxisSize, totalRepeatSum);
    }
    SyncAll();
    // 阶段5: 主拷贝
    if (active) {
        uint64_t coreOutNum = (coreIdx == coreNum - 1) ? static_cast<uint64_t>(tilingData_.tailCoreOutNum) :
                                                         static_cast<uint64_t>(tilingData_.formerCoreOutNum);
        __gm__ T* xAddr = (__gm__ T*)(xGm_.GetPhyAddr());
        __gm__ T* yAddr = (__gm__ T*)(yGm_.GetPhyAddr());
        asc_vf_call<RepeatInterleaveSimtCopyMain<T>>(dim3(static_cast<uint32_t>(threadNum)), xAddr, rowMapAddr_, yAddr,
                                                     paramAddr_, outBase_, coreOutNum, rank_, axis_);
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
