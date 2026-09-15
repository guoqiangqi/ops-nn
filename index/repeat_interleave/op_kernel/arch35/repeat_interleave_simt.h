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
 *        方案: 里程计(增量进位)主拷贝(线程认领连续输出区间, 坐标/地址/源行全寄存器增量维护,
 *        div/mod 与 prefix 二分仅线程初始化做一次), 分阶段 VF_CALL 构建 prefix[M+1],
 *        详见 docs/repeat_interleave_simt_里程计方案.md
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
// UB 参数区布局(uint64): [0,8)=outStrides [8,16)=xStrides [16,24)=outDims
constexpr uint32_t SIMT_PARAM_OUT_STRIDE_BASE = 0;
constexpr uint32_t SIMT_PARAM_X_STRIDE_BASE = 8;
constexpr uint32_t SIMT_PARAM_OUT_DIM_BASE = 16;
constexpr uint32_t SIMT_PARAM_BUF_SIZE = SIMT_MAX_DIM_NUM * 3 * sizeof(uint64_t);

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
 * \brief 阶段4: 里程计主拷贝。yGm 已在 Init 时烘焙本核偏移; 线程认领本核输出 slab 的连续子区间,
 *        坐标/输入地址/repeat 轴源行全寄存器增量维护(最快轮标量热路径, 外层进位走冷路径);
 *        div/mod 拆坐标与 prefix 二分定位源行仅在初始化做一次, 稳态每元素 1 读 1 写 + 加法/比较
 */
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSimtOdometerMain(
    __gm__ T* xGm, __gm__ int64_t* prefix, __gm__ T* yGm, __ubuf__ uint64_t* params, uint64_t outBase,
    uint64_t coreOutNum, uint64_t rank, uint64_t axis, uint64_t repeatAxisSize, uint64_t threadChunk,
    uint64_t threadChunkRem)
{
    // 连续区间划分: 线程 t 认领 [t*chunk + min(t,rem), +chunk+(t<rem))
    uint64_t t = static_cast<uint64_t>(threadIdx.x);
    uint64_t start = t * threadChunk + (t < threadChunkRem ? t : threadChunkRem);
    uint64_t len = threadChunk + (t < threadChunkRem ? 1 : 0);
    if (len == 0 || start >= coreOutNum) {
        return;
    }
    uint64_t end = start + len;
    uint64_t M = repeatAxisSize;

    // ---- 初始化(一次性, 允许除法): div/mod 拆坐标 + 二分 prefix 定位源行 ----
    uint64_t rem = outBase + start;
    uint64_t coord[SIMT_MAX_DIM_NUM] = {0};
    for (uint64_t k = 0; k + 1 < rank; k++) {
        uint64_t s = params[SIMT_PARAM_OUT_STRIDE_BASE + k];
        coord[k] = rem / s;
        rem -= coord[k] * s;
    }
    uint64_t rAxis = (axis == rank - 1) ? rem : coord[axis];
    // 二分: 最后满足 prefix[i] <= rAxis 的 i
    uint64_t lo = 0;
    uint64_t hi = M;
    while (lo + 1 < hi) {
        uint64_t mid = (lo + hi) / 2;
        if (static_cast<uint64_t>(prefix[mid]) <= rAxis) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint64_t i = lo;
    uint64_t nextBnd = static_cast<uint64_t>(prefix[i + 1]);
    // 首个非空行(axis 轮 wrap 复位用): prefix[firstRow] == 0, prefix[firstRow+1] > 0
    uint64_t firstRow = 0;
    while (firstRow + 1 < M && static_cast<uint64_t>(prefix[firstRow + 1]) == 0) {
        firstRow++;
    }
    uint64_t inAddr = 0;
    for (uint64_t k = 0; k + 1 < rank; k++) {
        uint64_t src = (k == axis) ? i : coord[k];
        inAddr += src * params[SIMT_PARAM_X_STRIDE_BASE + k];
    }
    uint64_t srcF = (axis == rank - 1) ? i : rem;
    inAddr += srcF * params[SIMT_PARAM_X_STRIDE_BASE + rank - 1];

    // 寄存器缓存(热路径全标量)
    uint64_t sAxis = params[SIMT_PARAM_X_STRIDE_BASE + axis];
    uint64_t outR = params[SIMT_PARAM_OUT_DIM_BASE + axis]; // R = yShape[axis]
    bool fastIsAxis = (axis == rank - 1);
    uint64_t coordF = fastIsAxis ? 0 : rem;
    uint64_t sF = params[SIMT_PARAM_X_STRIDE_BASE + rank - 1];
    uint64_t DF = params[SIMT_PARAM_OUT_DIM_BASE + rank - 1];

    // ---- 主循环: 每元素 1 写 1 读 + 增量进位 ----
    for (uint64_t local = start; local < end; local++) {
        yGm[local] = xGm[inAddr];
        bool carry = false;
        if (fastIsAxis) {
            // axis 即最快轮: 全标量
            rAxis++;
            if (rAxis == outR) {
                // 整轮满: 行状态复位到 firstRow, 继续向外进位
                inAddr -= (i - firstRow) * sAxis;
                i = firstRow;
                rAxis = 0;
                nextBnd = static_cast<uint64_t>(prefix[i + 1]);
                carry = true;
            } else if (rAxis == nextBnd) {
                // 换行(连跳零行)
                do {
                    i++;
                    inAddr += sAxis;
                    nextBnd = static_cast<uint64_t>(prefix[i + 1]);
                } while (rAxis == nextBnd && i + 1 < M); // i+1<M: 前提(R==sum)被破坏时防 OOB
            }
            // else: 同行继续, 地址冻结
        } else {
            // 普通最快轮
            coordF++;
            inAddr += sF;
            if (coordF < DF) {
                continue; // 热路径: 绝大多数元素到此为止
            }
            coordF = 0;
            inAddr -= DF * sF;
            carry = true;
        }
        if (carry) {
            // 外层进位(冷路径, 数组轮)
            uint64_t k = rank - 1;
            while (k > 0) {
                k--;
                if (k == axis) {
                    rAxis++;
                    if (rAxis == outR) {
                        inAddr -= (i - firstRow) * sAxis;
                        i = firstRow;
                        rAxis = 0;
                        nextBnd = static_cast<uint64_t>(prefix[i + 1]);
                        // 继续向外进位
                    } else if (rAxis == nextBnd) {
                        do {
                            i++;
                            inAddr += sAxis;
                            nextBnd = static_cast<uint64_t>(prefix[i + 1]);
                        } while (rAxis == nextBnd && i + 1 < M);
                        break; // 换行吸收进位
                    } else {
                        break; // 行内吸收进位
                    }
                } else {
                    coord[k]++;
                    inAddr += params[SIMT_PARAM_X_STRIDE_BASE + k];
                    if (coord[k] < params[SIMT_PARAM_OUT_DIM_BASE + k]) {
                        break;
                    }
                    coord[k] = 0;
                    inAddr -= params[SIMT_PARAM_OUT_DIM_BASE + k] * params[SIMT_PARAM_X_STRIDE_BASE + k];
                }
            }
        }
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

    rank_ = static_cast<uint64_t>(tilingData_.rank);
    axis_ = static_cast<uint64_t>(tilingData_.axis);

    // tiling 预计算参数装入 UB, VF 内经 __ubuf__ 访问
    pipe_.InitBuffer(paramBuf_, SIMT_PARAM_BUF_SIZE);
    LocalTensor<uint64_t> paramLocal = paramBuf_.Get<uint64_t>();
    for (uint32_t k = 0; k < SIMT_MAX_DIM_NUM; k++) {
        paramLocal(SIMT_PARAM_OUT_STRIDE_BASE + k) = static_cast<uint64_t>(tilingData_.outStrides[k]);
        paramLocal(SIMT_PARAM_X_STRIDE_BASE + k) = static_cast<uint64_t>(tilingData_.xStrides[k]);
        paramLocal(SIMT_PARAM_OUT_DIM_BASE + k) = static_cast<uint64_t>(tilingData_.outDims[k]);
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
    // 阶段4: 里程计主拷贝(线程连续区间划分参数由 tiling/Process 预计算下发)
    if (active) {
        uint64_t coreOutNum = (coreIdx == coreNum - 1) ? static_cast<uint64_t>(tilingData_.tailCoreOutNum) :
                                                         static_cast<uint64_t>(tilingData_.formerCoreOutNum);
        uint64_t threadChunk = coreOutNum / threadNum;
        uint64_t threadChunkRem = coreOutNum % threadNum;
        __gm__ T* xAddr = (__gm__ T*)(xGm_.GetPhyAddr());
        __gm__ T* yAddr = (__gm__ T*)(yGm_.GetPhyAddr());
        asc_vf_call<RepeatInterleaveSimtOdometerMain<T>>(dim3(static_cast<uint32_t>(threadNum)), xAddr, prefixAddr_,
                                                         yAddr, paramAddr_, outBase_, coreOutNum, rank_, axis_,
                                                         repeatAxisSize, threadChunk, threadChunkRem);
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
