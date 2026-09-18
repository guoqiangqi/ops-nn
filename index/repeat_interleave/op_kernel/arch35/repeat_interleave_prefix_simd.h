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
 * \file repeat_interleave_prefix_simd.h
 * \brief 大M路径前缀和 SIMD 实现(移植自 cann/ops-nn PR #10057 cum_sum_exclusive.h 的矩阵双扫描核心,
 *        寄存器指令序列逐字保留), 按本仓约定适配:
 *        - V=int32 钉死(R ≤ INT32_MAX 由 aclnn+tiling 双重门控; aclnn 层已把 int64 repeats 统一 cast int32);
 *        - 全员核参与(扫描核数 = usedCoreNum = blockDim), 无早退核, 所有核都到达 SyncAll;
 *        - 产出本仓 M+1 布局: prefix[i] = excl(i) (哨兵移位技巧), 尾核补写 prefix[M] = R;
 *        - 单次 InitBuffer(repeats 双缓冲 + VECOUT tile + coreSum 暂存), 无 pipe Reset;
 *        - isRepeatScalar(标量 repeats)走仿射填充免扫描。
 *        tiling 字段消费: repeatAxisSize/totalRepeatSum/usedCoreNum/prefixTileNum/coreSumOffset/isRepeatScalar。
 *        语义模型仿真见 /tmp/opencode/rowmap_sim(SimdPrefixModel)。
 */

#ifndef REPEAT_INTERLEAVE_PREFIX_SIMD_H
#define REPEAT_INTERLEAVE_PREFIX_SIMD_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr uint32_t CUMSUM_BUFFER = 2;

/*!
 * \brief 列向扫描: 把 scanAddr 的 [rows×cols] 行主序矩阵逐列做前缀和, 转置暂存到 transposeAddr。
 *        transposeAddr[c*rows + r] = Σ_{c'≤c} data[r][c']。寄存器序列移植自 PR #10057。
 */
__simd_callee__ inline void ComputeColPrefixSumVf(__ubuf__ int32_t* scanAddr, __ubuf__ int32_t* transposeAddr,
                                                  uint32_t rows, uint32_t cols, uint16_t size0)
{
    uint32_t stride = rows;
    Reg::RegTensor<int32_t> tmp;
    Reg::RegTensor<uint32_t> sequence;
    Reg::RegTensor<uint32_t> index;
    Reg::Arange(tmp, 0);
    sequence = (Reg::RegTensor<uint32_t>&)tmp;
    Reg::RegTensor<int32_t> v0;
    Reg::RegTensor<int32_t> v1;
    Reg::RegTensor<int32_t> v2;
    uint32_t main = rows;
    Reg::MaskReg p0 = Reg::UpdateMask<int32_t>(main);
    Reg::Duplicate(v1, 0, p0);
    Reg::Muls(sequence, sequence, cols, p0);
    auto scanBaseAddr = scanAddr;
    auto transposeBaseAddr = transposeAddr;
    for (uint16_t i = 0; i < size0; ++i) {
        Reg::Adds(index, sequence, static_cast<uint32_t>(i), p0);
        Reg::Gather(v0, scanBaseAddr, index, p0);
        Reg::Add(v2, v0, v1, p0);
        Reg::Move(v1, v2, p0);
        Reg::StoreAlign(transposeBaseAddr + i * stride, v2, p0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

/*!
 * \brief 行携带: 读转置暂存, 写回 scanAddr = 全局包含式前缀(平铺 [dataLen])。
 *        out[i*cols+c] = Σ_{行<i} 行总和 + Σ_{c'≤c} data[i][c']。寄存器序列移植自 PR #10057。
 */
__simd_callee__ inline void ComputeRowPrefixSumVf(__ubuf__ int32_t* scanAddr, __ubuf__ int32_t* transposeAddr,
                                                  uint32_t rows, uint32_t cols, uint16_t size1, uint16_t tailSize1,
                                                  uint32_t vfLen)
{
    Reg::RegTensor<int32_t> tmp;
    Reg::RegTensor<uint32_t> sequence;
    Reg::RegTensor<uint32_t> index;
    Reg::Arange(tmp, 0);
    sequence = (Reg::RegTensor<uint32_t>&)tmp;
    Reg::MaskReg pregFull = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::Muls(sequence, sequence, rows, pregFull);
    uint32_t spReg1 = tailSize1 - 1;
    Reg::MaskReg sp1 = Reg::UpdateMask<int32_t>(spReg1);
    Reg::RegTensor<int32_t> v0;
    Reg::RegTensor<int32_t> v1;
    Reg::RegTensor<int32_t> v2;
    Reg::RegTensor<int32_t> v3;
    Reg::RegTensor<int32_t> v4;
    Reg::RegTensor<uint32_t> vdSque;
    Reg::UnalignRegForStore u1;
    Reg::Duplicate(v1, 0, pregFull);
    for (uint16_t i = 0; i < static_cast<uint16_t>(rows); i++) {
        uint32_t mainCols = cols;
        Reg::Adds(vdSque, sequence, static_cast<uint32_t>(i), pregFull);
        for (uint16_t j = 0; j < size1; j++) {
            Reg::MaskReg p1 = Reg::UpdateMask<int32_t>(mainCols);
            Reg::Adds(index, vdSque, static_cast<uint32_t>(j * vfLen * vfLen), p1);
            Reg::Gather(v0, transposeAddr, index, p1);
            Reg::Add(v2, v0, v1, p1);
            Reg::StoreUnAlign(scanAddr, v2, u1, rows);
        }
        Reg::StoreUnAlignPost(scanAddr, u1, 0);
        Reg::MaskReg p1 = Reg::UpdateMask<int32_t>(mainCols);
        Reg::Adds(index, vdSque, static_cast<uint32_t>(size1 * vfLen * vfLen), p1);
        Reg::Gather(v0, transposeAddr, index, p1);
        Reg::Add(v2, v0, v1, p1);
        Reg::StoreUnAlign(scanAddr, v2, u1, tailSize1);
        Reg::Duplicate(v4, 0, sp1);
        Reg::Move<int32_t, Reg::MaskMergeMode::MERGING>(v2, v4, sp1);
        Reg::Reduce<Reg::ReduceType::SUM>(v3, v2, p1);
        Reg::Duplicate(v1, v3, pregFull);
        Reg::StoreUnAlignPost(scanAddr, u1, 0);
    }
}

/*!
 * \brief 矩阵双扫描(含接口对齐): 原位扫描 scanAddr, transposeAddr 作转置暂存(即 VECOUT tile)。
 *        dataLen 之外的尾块垃圾只落在输出 dataLen 之外, 拷出时被截断, 语义不受影响。
 */
__simd_vf__ inline void MatrixScanVf(__ubuf__ int32_t* scanAddr, __ubuf__ int32_t* transposeAddr, uint32_t dataLen)
{
    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint32_t rows = vfLen;
    uint32_t cols = (dataLen + vfLen - 1) / vfLen;
    uint16_t size0 = static_cast<uint16_t>(cols);
    uint16_t size1 = static_cast<uint16_t>(cols / vfLen);
    uint16_t tailSize1 = static_cast<uint16_t>(cols - size1 * vfLen);
    if (tailSize1 == 0) {
        size1--;
        tailSize1 = static_cast<uint16_t>(vfLen);
    }
    ComputeColPrefixSumVf(scanAddr, transposeAddr, rows, cols, size0);
    ComputeRowPrefixSumVf(scanAddr, transposeAddr, rows, cols, size1, tailSize1, vfLen);
}

/*!
 * \brief 仿射填充(isRepeatScalar 专用): dst[k] = baseValue + k × r0, baseValue = (切片起点)×r0 已预乘。
 */
__simd_vf__ inline void FillAffinePrefixVf(__ubuf__ int32_t* dstAddr, int32_t baseValue, int32_t r0, uint32_t count)
{
    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    Reg::RegTensor<int32_t> seq;
    Reg::RegTensor<int32_t> val;
    Reg::Arange(seq, 0);
    for (uint32_t off = 0; off < count; off += vfLen) {
        uint32_t n = count - off;
        if (n > vfLen) {
            n = vfLen;
        }
        Reg::MaskReg p = Reg::UpdateMask<int32_t>(n);
        Reg::Muls(val, seq, r0, p);
        Reg::Adds(val, val, baseValue, p);
        Reg::StoreAlign(dstAddr + off, val, p);
    }
}

/*!
 * \brief 冗余归约: dst[0] = Σ_{i<dataLen} src[i](每核冗余计算前序核和用)。移植自 PR #10057。
 */
__simd_vf__ inline void CustomReduceSumVf(__ubuf__ int32_t* srcAddr, __ubuf__ int32_t* dstAddr, uint16_t dataLen,
                                          uint16_t vfLen, uint16_t loopSize)
{
    Reg::RegTensor<int32_t> src;
    Reg::RegTensor<int32_t> dst;
    Reg::RegTensor<int32_t> tmpSum;
    uint32_t pnum = static_cast<uint32_t>(dataLen);
    uint32_t sumMask = 1;
    Reg::MaskReg oneMask = Reg::UpdateMask<int32_t>(sumMask);
    Reg::Duplicate(dst, 0, oneMask);
    for (uint16_t i = 0; i < loopSize; i++) {
        Reg::MaskReg pMask = Reg::UpdateMask<int32_t>(pnum);
        Reg::LoadAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(src, srcAddr, vfLen);
        Reg::Reduce<Reg::ReduceType::SUM>(tmpSum, src, pMask);
        Reg::Add(dst, dst, tmpSum, oneMask);
    }
    Reg::StoreAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstAddr, dst, 0, oneMask);
}

/*!
 * \brief 大M路径前缀和 SIMD 相位: 产出 prefix[0..M] (int32) 到 GM workspace。
 *        Phase A: 各核对自身 repeats 切片做局部包含式前缀(矩阵双扫描), 哨兵移位存成局部排他布局,
 *                 核总和写 coreSumGm;
 *        SyncAll(扫描核数>1);
 *        Phase B: 各核冗余归约前序核和, 读回自身切片加偏移后原位写回 = 全局排他前缀;
 *        尾核补写 prefix[M] = R。
 */
template <typename U>
class CumSumSimd {
public:
    __aicore__ inline CumSumSimd(TPipe& pipe, const RepeatInterleaveTilingKernelDataSimt& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};

    __aicore__ inline void Init(__gm__ U* repeatsGm, __gm__ int32_t* prefixGm, __gm__ int32_t* coreSumGm);
    __aicore__ inline void Compute();

private:
    __aicore__ inline void CopyInRepeat(int64_t offset, int64_t dataLen);
    __aicore__ inline void ComputePrefixSum(int64_t dataLen);
    template <bool isLastTile>
    __aicore__ inline void CopyOutExclusive(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyInFix(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyOutFix(int64_t offset, int64_t dataLen);
    __aicore__ inline void ComputePreCoreSum();
    __aicore__ inline void ComputeScan();
    __aicore__ inline void ComputeAffine();
    __aicore__ inline void WritePrefixTail();

    TQue<QuePosition::VECIN, CUMSUM_BUFFER> repeatsQueue_;
    TQue<QuePosition::VECOUT, 1> prefixSumQueue_;
    TBuf<QuePosition::VECCALC> coreSumBuf_;
    TPipe& pipe_;
    const RepeatInterleaveTilingKernelDataSimt& tilingData_;
    GlobalTensor<U> repeatsGm_; // 全局 repeats 基址(调用点显式加 coreBase_; 标量路径直读 [0])
    GlobalTensor<int32_t> prefixGm_;
    GlobalTensor<int32_t> coreSumGm_;
    int64_t coreIdx_ = 0;      // 本核号
    int64_t scanCoreNum_ = 1;  // 参与扫描的核数(= min(usedCoreNum, M), 大M 恒 = usedCoreNum)
    int64_t coreBase_ = 0;     // 本核起始行(全局)
    int64_t coreCount_ = 0;    // 本核行数
    int32_t curRepeatSum_ = 0; // tile 间携带(本核内包含式前缀的运行值)
    int32_t preCoreSum_ = 0;   // 前序核总和(Phase B 偏移)
};

template <typename U>
__aicore__ inline void CumSumSimd<U>::Init(__gm__ U* repeatsGm, __gm__ int32_t* prefixGm, __gm__ int32_t* coreSumGm)
{
    int64_t m = tilingData_.repeatAxisSize;
    int64_t coreNum = tilingData_.usedCoreNum;
    scanCoreNum_ = (coreNum < m) ? coreNum : m;
    coreIdx_ = static_cast<int64_t>(GetBlockIdx());
    if (coreIdx_ >= scanCoreNum_) {
        coreBase_ = 0;
        coreCount_ = 0;
    } else {
        // floor 划分: 前 scanCoreNum-1 核各 normalCount 行, 尾核 = normalCount + 余数, 恒 ≥ 1
        int64_t normalCount = m / scanCoreNum_;
        coreBase_ = coreIdx_ * normalCount;
        coreCount_ = (coreIdx_ == scanCoreNum_ - 1) ? (m - normalCount * (scanCoreNum_ - 1)) : normalCount;
    }

    int64_t tile = tilingData_.prefixTileNum;
    pipe_.InitBuffer(repeatsQueue_, CUMSUM_BUFFER, static_cast<uint32_t>(tile * sizeof(U)));
    pipe_.InitBuffer(prefixSumQueue_, 1, static_cast<uint32_t>(tile * sizeof(int32_t)));
    // coreSum 暂存: Phase B 读回全部核和 + 哨兵/尾写暂存(元素 8 偏移), 32B 对齐
    int64_t coreSumStage = (coreNum * static_cast<int64_t>(sizeof(int32_t)) + 31) / 32 * 32 + 64;
    pipe_.InitBuffer(coreSumBuf_, static_cast<uint32_t>(coreSumStage));

    repeatsGm_.SetGlobalBuffer(repeatsGm);
    prefixGm_.SetGlobalBuffer(prefixGm);
    coreSumGm_.SetGlobalBuffer(coreSumGm);
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::CopyInRepeat(int64_t offset, int64_t dataLen)
{
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = static_cast<uint32_t>(dataLen * sizeof(U));
    inParams.srcStride = 0;
    inParams.dstStride = 0;

    LocalTensor<U> repeatsLocal = repeatsQueue_.AllocTensor<U>();
    DataCopyPad(repeatsLocal, repeatsGm_[offset], inParams, padParams);
    repeatsQueue_.EnQue(repeatsLocal);
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::ComputePrefixSum(int64_t dataLen)
{
    LocalTensor<int32_t> prefixSumLocal = prefixSumQueue_.AllocTensor<int32_t>();
    auto prefixSumAddr = (__ubuf__ int32_t*)prefixSumLocal.GetPhyAddr();
    LocalTensor<U> repeatsLocal = repeatsQueue_.DeQue<U>();

    if constexpr (std::is_same_v<U, int32_t>) {
        // 原位矩阵双扫描: 输入 tile 即扫描缓冲, VECOUT tile 作转置暂存
        auto repeatsAddr = (__ubuf__ int32_t*)repeatsLocal.GetPhyAddr();
        MatrixScanVf(repeatsAddr, prefixSumAddr, static_cast<uint32_t>(dataLen));
        Adds(prefixSumLocal, repeatsLocal, curRepeatSum_, static_cast<int32_t>(dataLen));
    } else {
        // int64 防御路径(aclnn SIMT 分支已统一 cast int32, 仅直调 op 绕过 aclnn 时到达):
        // 标量扫描窄化直写 VECOUT tile, 值域 ≤ R ≤ INT32_MAX 安全
        int64_t run = curRepeatSum_;
        auto srcAddr = (__ubuf__ int64_t*)repeatsLocal.GetPhyAddr();
        for (int64_t i = 0; i < dataLen; i++) {
            run += srcAddr[i];
            prefixSumAddr[i] = static_cast<int32_t>(run);
        }
    }
    repeatsQueue_.FreeTensor(repeatsLocal);

    auto sWaitVEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(sWaitVEventID);
    WaitFlag<HardEvent::V_S>(sWaitVEventID);
    curRepeatSum_ = prefixSumLocal.GetValue(static_cast<int32_t>(dataLen) - 1);
    prefixSumQueue_.EnQue(prefixSumLocal);
}

template <typename U>
template <bool isLastTile>
__aicore__ inline void CumSumSimd<U>::CopyOutExclusive(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(dataLen * sizeof(int32_t));
    outParams.srcStride = 0;
    outParams.dstStride = 0;

    LocalTensor<int32_t> prefixSumLocal = prefixSumQueue_.DeQue<int32_t>();
    // 哨兵移位: 存包含式前缀但目的地址 +1, 使切片[p] = excl(coreBase+p)
    if (dataLen > 0) {
        DataCopyPad(prefixGm_[offset + 1], prefixSumLocal, outParams);
    }

    if constexpr (isLastTile) {
        DataCopyExtParams sumParams;
        sumParams.blockCount = 1;
        sumParams.blockLen = static_cast<uint32_t>(sizeof(int32_t));
        sumParams.srcStride = 0;
        sumParams.dstStride = 0;

        int64_t customOffset = Ops::Base::GetUbBlockSize() / sizeof(int32_t); // 元素 8 偏移, 保证 32B 对齐
        LocalTensor<int32_t> stageLocal = coreSumBuf_.Get<int32_t>();
        stageLocal.SetValue(0, curRepeatSum_);
        stageLocal.SetValue(customOffset, 0);
        auto mte3WaitSEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(mte3WaitSEventID);
        WaitFlag<HardEvent::S_MTE3>(mte3WaitSEventID);
        DataCopyPad(coreSumGm_[coreIdx_], stageLocal, sumParams);
        DataCopyPad(prefixGm_[coreBase_], stageLocal[customOffset], sumParams); // 0 哨兵 → 切片起点
    }
    prefixSumQueue_.FreeTensor(prefixSumLocal);
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::CopyInFix(int64_t offset, int64_t dataLen)
{
    DataCopyPadExtParams<int32_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = static_cast<uint32_t>(dataLen * sizeof(int32_t));
    inParams.srcStride = 0;
    inParams.dstStride = 0;

    LocalTensor<int32_t> fixLocal = prefixSumQueue_.AllocTensor<int32_t>();
    DataCopyPad(fixLocal, prefixGm_[offset], inParams, padParams);

    auto vWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vWaitMTEEventID);
    WaitFlag<HardEvent::MTE2_V>(vWaitMTEEventID);

    Adds(fixLocal, fixLocal, preCoreSum_, static_cast<int32_t>(dataLen));
    prefixSumQueue_.EnQue(fixLocal);
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::CopyOutFix(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(dataLen * sizeof(int32_t));
    outParams.srcStride = 0;
    outParams.dstStride = 0;

    LocalTensor<int32_t> fixLocal = prefixSumQueue_.DeQue<int32_t>();
    DataCopyPad(prefixGm_[offset], fixLocal, outParams);
    prefixSumQueue_.FreeTensor(fixLocal);
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::ComputePreCoreSum()
{
    LocalTensor<int32_t> tmpLocal = coreSumBuf_.Get<int32_t>();

    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = static_cast<uint32_t>(scanCoreNum_ * sizeof(int32_t));
    inParams.srcStride = 0;
    inParams.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyPad(tmpLocal, coreSumGm_, inParams, padParams);

    if (coreIdx_ == 1) {
        auto sWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(sWaitMTEEventID);
        WaitFlag<HardEvent::MTE2_S>(sWaitMTEEventID);
        preCoreSum_ = tmpLocal.GetValue(0);
    } else {
        auto vWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(vWaitMTEEventID);
        WaitFlag<HardEvent::MTE2_V>(vWaitMTEEventID);
        uint16_t vfLen = static_cast<uint16_t>(Ops::Base::GetVRegSize() / sizeof(int32_t));
        uint16_t loopSize = static_cast<uint16_t>((coreIdx_ + vfLen - 1) / vfLen);
        auto srcAddr = (__ubuf__ int32_t*)tmpLocal.GetPhyAddr();
        auto dstAddr = srcAddr;
        CustomReduceSumVf(srcAddr, dstAddr, static_cast<uint16_t>(coreIdx_), vfLen, loopSize);
        auto sWaitVEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(sWaitVEventID);
        WaitFlag<HardEvent::V_S>(sWaitVEventID);
        preCoreSum_ = tmpLocal.GetValue(0);
    }
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::ComputeScan()
{
    int64_t tile = tilingData_.prefixTileNum;
    if (coreCount_ > 0) {
        int64_t loops = (coreCount_ + tile - 1) / tile;
        int64_t tailLen = coreCount_ - (loops - 1) * tile;
        for (int64_t i = 0; i < loops - 1; ++i) {
            CopyInRepeat(coreBase_ + i * tile, tile);
            ComputePrefixSum(tile);
            CopyOutExclusive<false>(coreBase_ + i * tile, tile);
        }
        CopyInRepeat(coreBase_ + (loops - 1) * tile, tailLen);
        ComputePrefixSum(tailLen);
        if (tailLen == 1) {
            // 末元素=核总和, 由 coreSum 承载, 切片内不重复存(数据长度 0)
            CopyOutExclusive<true>(coreBase_ + (loops - 1) * tile, 0);
        } else {
            CopyOutExclusive<true>(coreBase_ + (loops - 1) * tile, tailLen - 1);
        }
    }

    if (scanCoreNum_ > 1) {
        SyncAll();
        if (coreIdx_ > 0 && coreIdx_ < scanCoreNum_) {
            ComputePreCoreSum();
            int64_t loops = (coreCount_ + tile - 1) / tile;
            int64_t tailLen = coreCount_ - (loops - 1) * tile;
            for (int64_t i = 0; i < loops - 1; ++i) {
                CopyInFix(coreBase_ + i * tile, tile);
                CopyOutFix(coreBase_ + i * tile, tile);
                auto mte3WaitMTE2EventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(mte3WaitMTE2EventID);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3WaitMTE2EventID);
            }
            CopyInFix(coreBase_ + (loops - 1) * tile, tailLen);
            CopyOutFix(coreBase_ + (loops - 1) * tile, tailLen);
        }
    }
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::ComputeAffine()
{
    // 标量 repeats: prefix[p] = p × r0 仿射, 免扫描免 Phase B(值已是全局量)
    if (coreCount_ <= 0) {
        return;
    }
    CopyInRepeat(0, 1);
    LocalTensor<U> repLocal = repeatsQueue_.DeQue<U>();
    auto sWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(sWaitMTEEventID);
    WaitFlag<HardEvent::MTE2_S>(sWaitMTEEventID);
    int64_t r0 = static_cast<int64_t>(repLocal.GetValue(0));
    repeatsQueue_.FreeTensor(repLocal);

    int64_t tile = tilingData_.prefixTileNum;
    int64_t loops = (coreCount_ + tile - 1) / tile;
    int64_t tailLen = coreCount_ - (loops - 1) * tile;
    for (int64_t i = 0; i < loops; ++i) {
        int64_t len = (i == loops - 1) ? tailLen : tile;
        int64_t base = coreBase_ + i * tile;
        LocalTensor<int32_t> tileLocal = prefixSumQueue_.AllocTensor<int32_t>();
        FillAffinePrefixVf((__ubuf__ int32_t*)tileLocal.GetPhyAddr(), static_cast<int32_t>(base * r0),
                           static_cast<int32_t>(r0), static_cast<uint32_t>(len));
        prefixSumQueue_.EnQue(tileLocal);
        CopyOutFix(base, len); // base = coreBase_ + i*tile, 全局位置
    }
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::WritePrefixTail()
{
    // 尾核补 prefix[M] = R(区间展开 [prefix[i], prefix[i+1]) 的最后一端)
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(sizeof(int32_t));
    outParams.srcStride = 0;
    outParams.dstStride = 0;

    LocalTensor<int32_t> stageLocal = coreSumBuf_.Get<int32_t>();
    stageLocal.SetValue(0, static_cast<int32_t>(tilingData_.totalRepeatSum));
    auto mte3WaitSEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(mte3WaitSEventID);
    WaitFlag<HardEvent::S_MTE3>(mte3WaitSEventID);
    DataCopyPad(prefixGm_[tilingData_.repeatAxisSize], stageLocal, outParams);
}

template <typename U>
__aicore__ inline void CumSumSimd<U>::Compute()
{
    if (tilingData_.isRepeatScalar != 0) {
        ComputeAffine();
    } else {
        ComputeScan();
    }
    if (coreIdx_ == scanCoreNum_ - 1) {
        WritePrefixTail();
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_PREFIX_SIMD_H
