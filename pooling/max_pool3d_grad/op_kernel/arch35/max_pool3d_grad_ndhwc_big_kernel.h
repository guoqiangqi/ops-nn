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
 * @file max_pool3d_grad_ndhwc_big_kernel.h
 * @brief NDHWC MaxPool3DGrad 大 kernel 模板（kv>=128）: 逐窗流式前向 + 阶段池 + drain 阵列
 *
 * 组合: MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase
 * （反向基类见 max_pool3d_grad_ndhwc_impl_scatter.h, 大小 kernel 共用）
 *
 * input 切分: 每核一个 input tile; 前向重算覆盖 tile 的全部 pooled 窗口并产出
 * dense argmax; 反向按 argmax 单点散射, tile 间零交互。
 * C 轴 tile（cX > vReg/dtypeSize）: cDim_ 为全量 C 仅用于 GM 寻址, UB 布局
 * 一律按 tile 本地 cOutputActual_/cAligned_。
 * Buffers: argmaxBuff_/helpBuf_ 池外持久; 阶段池 = max(前向 inputQue×2,
 * 反向 grad+output×1) 分时复用; tiling 预算 = 实绑。
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "max_pool3d_grad_ndhwc_impl_scatter.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPool3DGradNDHWCNameSpace {

// ==================== 大 kernel 模板类 ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
// 大 kernel 模板(kv>=128): 前向逐窗流式(自己的) + 反向(继承 Base)。
// 相对 Base 新增: 阶段池(前后向 UB 分时复用) + drain 阵列(AmDrain/
// Mte3Drain/VDrainToMte2, 阶段池别名区的三向保护)
class MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE> {
    using Base = MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>;

public:
    __aicore__ inline MaxPool3DGradNDHWCBigKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

    // 引入基类成员（dependent base 需显式引入）
    using Base::argmaxBuff_;
    using Base::argmaxBufferSize_;
    using Base::blockIdx_;
    using Base::cAligned_;
    using Base::cAxisGradOffset_;
    using Base::cDim_;
    using Base::cOutputActual_;
    using Base::curCoreProcessNum_;
    using Base::dArgmaxActual_;
    using Base::dArgmaxActualStart_;
    using Base::hArgmaxActual_;
    using Base::hArgmaxActualStart_;
    using Base::helpBuf_;
    using Base::nAxisIndex_;
    using Base::nOutputActual_;
    using Base::tilingData_;
    using Base::wArgmaxActual_;
    using Base::wArgmaxActualStart_;

private:
    // 正向阶段方法
    __aicore__ inline void ForwardBigKernel();
    // am store→gather 可见性排空
    __aicore__ inline void AmDrain();
    // y-tile MTE3 读排空（跨 tile 别名区保护）
    __aicore__ inline void Mte3Drain();
    // 前向 V loads → 反向 grad MTE2 写排空（阶段池别名区保护）
    __aicore__ inline void VDrainToMte2();
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD,
                                          int64_t& curKH, int64_t& curKW, int64_t& curInOffset,
                                          int64_t& curOriginIndex);
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                                int64_t curOriginIndex, int64_t argmaxOffset);
    __aicore__ inline void ComputeSingleArgmax(__local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride,
                                               int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    __aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopD);

    // 阶段池绑定（forward/backward 分时复用）
    __aicore__ inline void InitForwardStageBuffers();
    __aicore__ inline void InitBackwardStageBuffers();

    // Pipe / 前向专属
    TPipe pipe_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;

    // TBufPool alias: forward/backward 分时复用同一块 UB
    StageBufPool<TPosition::VECCALC> forwardBufPool_;
    StageBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;
};

// ==================== Init / Process ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, const Pool3DGradNDHWCTilingData& tilingData)
{
    // origY(前向输出)不用: argmax 由本 kernel 前向重算(max_pool3d_grad 语义)
    (void)origY; // argmax 由前向重算
    Base::ParseTilingData(tilingData);

    Base::blockIdx_ = GetBlockIdx();
    Base::curCoreProcessNum_ = (Base::blockIdx_ == tilingData_.base.usedCoreNum - 1) ?
                                   tilingData_.base.tailCoreProcessNum :
                                   tilingData_.base.normalCoreProcessNum;

    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    Base::gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    Base::yGm_.SetGlobalBuffer((__gm__ T*)y);

    // 池外持久(跨 tile 存活, 不进阶段池): argmax = 前向→反向唯一交接物;
    // helpBuf = AmDrain sink + GenPattern 模式槽(tiling 的 totalBufferSize
    // 已含 NDHWC_BIG_HELP_BUF_SIZE=5120, 记账=实绑)
    pipe_.InitBuffer(Base::argmaxBuff_, tilingData_.base.argmaxBufferSize);
    pipe_.InitBuffer(Base::helpBuf_, HELP_BUFFER);

    // 阶段池: forward/backward 分时复用同一块 UB, 容量与 tiling 预算一致
    // 前向 = inputQue 双缓冲（跨窗 MTE∥VEC）
    int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
    // 反向 = grad/output 单缓冲（串行循环, 深度 1 足够）
    int64_t backwardSize = tilingData_.base.gradBufferSize + tilingData_.base.outputBufferSize;
    totalStageBufferSize_ = (forwardSize > backwardSize) ? forwardSize : backwardSize;

    // 阶段池: 同一块 UB 两个池名分时复用(InitBufPool 第3参=alias 到前向池)。
    // 容量 = tiling sharedSize 同款公式(记账=实绑)——前向 inputQue×2 与反向
    // grad+out 谁大取谁, 两阶段永不同时活跃
    pipe_.InitBufPool(forwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_));
    pipe_.InitBufPool(backwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_), forwardBufPool_); // alias
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }

    // 多 tile 串行循环: 每核分到 normal/tailCoreProcessNum 个块, 一个 tile =
    // 一次完整前向+反向(tile 间零交互: input 切分不重叠 + argmax 散射回本 tile)
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        Base::ScalarCompute(loopNum);

        // 重算区间为空: y 清零直写
        if (dArgmaxActual_ == 0 || hArgmaxActual_ == 0 || wArgmaxActual_ == 0) {
            InitBackwardStageBuffers();
            Base::ProcessNoArgmaxBlock();
            Mte3Drain();
            backwardBufPool_.Reset();
            continue;
        }

        // === Forward: 逐窗扫描 → argmax ===
        InitForwardStageBuffers(); // 重绑 inputQue 到前向池(含 bufId 回收)
        ForwardBigKernel();        // 逐窗 DMA + 逐窗 argmax
        AmDrain();                 // StoreUnAlign→gather 可见性排空(标量读)
        forwardBufPool_.Reset();   // 归还池(跨 tile 复用同一块 UB)

        // 前向 V loads 未排空前禁止 grad DMA 写别名区 —— 详见 VDrainToMte2
        VDrainToMte2();

        // === Backward: 四级 Scatter → y tile 直写 ===
        InitBackwardStageBuffers(); // 重绑 grad/output 到反向池(别名同一 UB)
        Base::CopyInGrad();         // MTE2 装 grad tile(VDrainToMte2 已排空 loads)
        Base::Backward();           // y 清零→散射(读 argmaxBuff_)→Cast
        Base::CopyOut();            // MTE3 y-tile 写回 GM
        Mte3Drain();                // MTE3 读排空(防下 tile 的 MTE2/V 写复写)
        backwardBufPool_.Reset();
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitForwardStageBuffers()
{
    // 重绑前回收 bufId（见 StageBufPool 注释）
    forwardBufPool_.RestoreBufIds();
    forwardBufPool_.InitBuffer(inputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.inputBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitBackwardStageBuffers()
{
    // 反向串行循环, 队列深度 1; 重绑前回收 bufId（见 StageBufPool 注释）
    backwardBufPool_.RestoreBufIds();
    backwardBufPool_.InitBuffer(Base::outputQue_, 1, static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(Base::gradQue_, 1, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
}

// ==================== ForwardBigKernel ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    // 初始值 -1: 未写槽位解码为负坐标被掩蔽; 0 会解码为 (0,0,0) 在含原点 tile 内误累加
    Duplicate<INDEX_T>(argmaxLocal, static_cast<INDEX_T>(-1),
                       static_cast<uint32_t>(argmaxBufferSize_ / sizeof(INDEX_T)));
    // Duplicate(tensor API) 与 StoreUnAlign(裸指针) 无别名信息, V 管内定序
    PipeBarrier<PIPE_V>();

    // 逐窗流式: 每 pooled 位置一次窗口 DMA + 一次 argmax; tiling 保证单窗装得下
    for (int64_t nIdx = 0; nIdx < nOutputActual_; nIdx++) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; dIdx++) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; wIdx++) {
                    int64_t curKD = 0;
                    int64_t curKH = 0;
                    int64_t curKW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(nIdx, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                    if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                        continue;
                    }
                    // argmax 槽位 = 窗口在重算区间内的线性序 × C —— 与反向
                    // SingleLine/级联的 argmax 读取步进严格一致(前向写哪 反向读哪)
                    int64_t bufferOffset = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) * wArgmaxActual_ +
                                           wIdx;
                    bufferOffset = bufferOffset * cOutputActual_;
                    NoSplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, bufferOffset);
                }
            }
        }
    }
}

// ==================== CalcKernelSize ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    // 窗口的绝对输出坐标 = 重算区间起点 + 区间内偏移(前向循环变量是区间内序号)
    const int64_t dOut = dArgmaxActualStart_ + dIdx;
    const int64_t hOut = hArgmaxActualStart_ + hIdx;
    const int64_t wOut = wArgmaxActualStart_ + wIdx;

    // 窗口输入起点 = out*s - pad(可负=跨左 pad 边界)
    int64_t curOriginD = dOut * tilingData_.base.dStride - tilingData_.base.padD;
    int64_t curOriginH = hOut * tilingData_.base.hStride - tilingData_.base.padH;
    int64_t curOriginW = wOut * tilingData_.base.wStride - tilingData_.base.padW;
    curKD = tilingData_.base.dKernel;
    curKH = tilingData_.base.hKernel;
    curKW = tilingData_.base.wKernel;

    // 双侧钳制(库 CalcKernelSizeCore 同款): 左越界裁头(origin<0 → 砍掉
    // 左侧 pad 行, origin 归 0), 右越界裁尾(超输入末尾 → 截到 dOutput)。
    // 钳后窗口只会更小 → tiling 的单窗预算恒够
    if (curOriginD < 0) {
        curKD += curOriginD;
        curOriginD = 0;
    }
    if (curOriginD + curKD > tilingData_.base.dOutput) {
        curKD = tilingData_.base.dOutput - curOriginD;
    }
    if (curOriginH < 0) {
        curKH += curOriginH;
        curOriginH = 0;
    }
    if (curOriginH + curKH > tilingData_.base.hOutput) {
        curKH = tilingData_.base.hOutput - curOriginH;
    }
    if (curOriginW < 0) {
        curKW += curOriginW;
        curOriginW = 0;
    }
    if (curOriginW + curKW > tilingData_.base.wOutput) {
        curKW = tilingData_.base.wOutput - curOriginW;
    }

    // 钳后原点的全输入平面 flat 索引 = argmax 值的坐标系(前向 candIdx 与
    // 反向 fastdiv 解码共用此坐标系)
    curOriginIndex = curOriginD * tilingData_.base.hOutput * tilingData_.base.wOutput +
                     curOriginH * tilingData_.base.wOutput + curOriginW;
    // n 基址用每块标准大小 highAxisInner（nOutputActual_ 在 nInner>1 尾块时偏少）
    const int64_t nOffset = (nAxisIndex_ * tilingData_.base.highAxisInner + nIdx) * tilingData_.base.dOutput *
                            tilingData_.base.hOutput * tilingData_.base.wOutput;
    // GM 偏移 = n 平面基址 + 平面内偏移, 再 ×全量 C 跳到本 C-tile 的通道起点
    // (cDim_ 恒全量 C——C-tile 只切 UB, GM 寻址不切)
    curInOffset = nOffset + curOriginIndex;
    curInOffset = curInOffset * cDim_ + cAxisGradOffset_;
}

// ==================== CopyInMultiRows_3D ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInMultiRows_3D(int64_t offset,
                                                                                                   int64_t blockLen,
                                                                                                   int64_t blockCount,
                                                                                                   int64_t loopD)
{
    // 单窗 DMA: [curKD][curKH][curKW] 行 × C 通道 → UB [窗口][cAligned]
    // (三段嵌套 loop-mode: 最内 W 行 blockCount 份, H 层 loop1, D 层 loop2)
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0}; // 无 pad 模式(窗口已钳制在界内)
    DataCopyExtParams extParams;
    // blockCount=一份 W 行数(blockLen), blockLen=每行有效字节=C×dtype;
    // srcStride=GM 行间跳过其余通道字节; dstStride=UB 行间补齐到 cAligned
    // (单位 32B block, DataCopyPad 的 UB 侧粒度)
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cAligned_ - cOutputActual_) * sizeof(T)) / platform::GetUbBlockSize();
    extParams.rsv = 0;
    // loop-mode 参数(库 DataCopyPad 嵌套搬运形态): loop1=H 层(GM 跳整 W 行),
    // loop2=D 层(GM 跳整 H×W 平面); UB 侧按窗口行连续排 [cAligned] 行宽
    LoopModeParams loopParams;
    loopParams.loop2Size = static_cast<uint32_t>(loopD);
    loopParams.loop1Size = static_cast<uint32_t>(blockCount);
    loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wOutput * cDim_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(blockLen * cAligned_ * sizeof(T));
    loopParams.loop2SrcStride = static_cast<uint32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_ *
                                                      sizeof(T));
    loopParams.loop2DstStride = static_cast<uint32_t>(blockCount * blockLen * cAligned_ * sizeof(T));
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad<T>(xLocal, xGm_[offset], extParams, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.template EnQue<T>(xLocal);
}

// ==================== NoSplitKernelProcess ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::NoSplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t argmaxOffset)
{
    CopyInMultiRows_3D(curInOffset, curKW, curKH, curKD);
    LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    const int64_t rowStride = curKW * cAligned_;
    ComputeSingleArgmax(xLocalAddr, rowStride, curKH * rowStride, curKW, curKH, curKD, curOriginIndex, argmaxOffset);
    inputQue_.template FreeTensor<T>(xLocal);
}

// ==================== ComputeSingleArgmax ====================
// 单窗口 argmax: lane = 窗口元素的 C 通道, (d,h,w) 标量循环; b16 谓词半密度,
// 喂 b32 Select 前须 MaskUnPack 升密度

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    __local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride, int64_t curKW, int64_t curKH, int64_t curKD,
    int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    // cDim_ 仅用于 GM 跨距; UB 步进按 tile 本地 cAlignedC
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    // c0 分块步长 = min(vlT, vlIdx): int32 索引 lane 上限 64, b16 单轮 128 会丢高半通道
    constexpr int64_t vlT = platform::GetVRegSize() / sizeof(T);
    constexpr int64_t vlIdx = platform::GetVRegSize() / sizeof(int32_t);
    constexpr int64_t vlStep = vlT < vlIdx ? vlT : vlIdx;
    // C 分块循环: 每轮处理 vlStep 个通道(fp32=64, b16=64——b16 一个寄存器能装
    // 128 元素但 int32 索引只有 64 lane, 超 64 会丢高半通道, 故取 min)
    for (int64_t c0 = 0; c0 < cOutputActual_; c0 += vlStep) {
        int64_t vc = cOutputActual_ - c0 < vlStep ? cOutputActual_ - c0 : vlStep;
        __VEC_SCOPE__ // 显式开 VEC 域(库大 kernel 模板风格, 见文件头说明)
        {
            Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
            Reg::RegTensor<T> xReg, maxReg;
            Reg::RegTensor<int32_t> idxReg, candIdx;
            Reg::MaskReg gtMask, nanMask, updMask;
            // max 初值 -inf(任何有限值都能胜出); idx 初值 = 窗口原点(首候选):
            // 全 -inf 窗口(纯 pad)也能给出界内索引而非垃圾
            PoolUtils::Compute::DuplicateNegInfReg<T>(maxReg);
            Reg::Duplicate(idxReg, static_cast<int32_t>(curOriginIndex), maskAll);
            // (H,W) 分离: h 行基点 Duplicate 一次, 元素级仅 Adds(w) 标量
            const int32_t inW = static_cast<int32_t>(tilingData_.base.wOutput);
            const int32_t inHw = static_cast<int32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput);
            Reg::RegTensor<int32_t> hFlatReg;
            for (uint16_t d = 0; d < static_cast<uint16_t>(curKD); d++) {
                const int32_t dFlat = static_cast<int32_t>(curOriginIndex) + d * inHw;
                for (uint16_t h = 0; h < static_cast<uint16_t>(curKH); h++) {
                    const int32_t hFlat = dFlat + h * inW;
                    Reg::Duplicate(hFlatReg, hFlat, maskAll);
                    for (uint16_t w = 0; w < static_cast<uint16_t>(curKW); w++) {
                        // 逐候选加载: 256B 整寄存器读(尾部 c0 块越界部分被
                        // StoreUnAlign(vc) 丢弃, 只写有效通道)
                        auto srcAddr = xSrcBase + d * planeStride + h * rowStride + w * cAlignedC + c0;
                        Reg::DataCopy(xReg, srcAddr);
                        Reg::Compare<T, CMPMODE::NE>(nanMask, xReg, xReg, maskAll);
                        Reg::Compare<T, CMPMODE::GT>(gtMask, xReg, maxReg, maskAll);
                        // NaN: 保持最后 NaN 更新语义（b16 谓词组合密度行为未硅上验证, 首现语义待 computeType 域方案）
                        Reg::MaskXor(updMask, gtMask, nanMask, maskAll);
                        // NaN 语义: 值走 Max, 索引侧由 nanMask 单独保障
                        Reg::Max(maxReg, xReg, maxReg, maskAll);
                        Reg::Adds(candIdx, hFlatReg, static_cast<int32_t>(w), maskAll);
                        if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                            // b16: 谓词升密度后喂 int32 Select
                            Reg::MaskReg updMaskB32;
                            Reg::UnPack(updMaskB32, updMask);
                            Reg::Select(idxReg, candIdx, idxReg, updMaskB32);
                        } else {
                            Reg::Select(idxReg, candIdx, idxReg, updMask);
                        }
                    }
                }
            }
            Reg::UnalignRegForStore u0;
            Reg::RegTensor<uint32_t>& idxStoreU32 = (Reg::RegTensor<uint32_t>&)idxReg;
            __ubuf__ uint32_t* idxDst = (__ubuf__ uint32_t*)(argmaxAddr + argmaxOffset + c0);
            Reg::StoreUnAlign<uint32_t>(idxDst, idxStoreU32, u0, static_cast<uint32_t>(vc));
            Reg::StoreUnAlignPost<uint32_t>(idxDst, u0, 0);
        }
    }
    // 排空本窗 StoreUnAlign（对后续 AmDrain 标量读/V gather 可见）
    PipeBarrier<PIPE_V>();
}

// ==================== AmDrain: store→gather 可见性排空 ====================
// 标量读强制 StoreUnAlign 排空（VST→V-gather 无隐式可见性）; sink 写 helpBuf
// 防止 DCE, 不得写回 argmax 区（满预算 tile 无空闲槽）
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::AmDrain()
{
    LocalTensor<INDEX_T> amLocal = argmaxBuff_.template Get<INDEX_T>();
    const int64_t amCnt = dArgmaxActual_ * hArgmaxActual_ * wArgmaxActual_ * cOutputActual_;
    int64_t sink = 0;
    for (int64_t i = 0; i < amCnt; i++) {
        sink += static_cast<int64_t>(amLocal.GetValue(i));
    }
    LocalTensor<INDEX_T> helpLocal = helpBuf_.template Get<INDEX_T>();
    helpLocal.SetValue(0, static_cast<INDEX_T>(sink));
}

// ==================== Mte3Drain: y-tile MTE3 读排空（跨 tile 别名区） ====================
// 阶段池跨 tile 别名且两池 bufId 独立, 硬件 buff 协议无法跨池保护 MTE3 读完成
// → 后续 MTE2/V 写; 参照库内 pool_3d_big_kernel_ndhwc.h 的 MTE3_V 排空
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Mte3Drain()
{
    event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
}

// ==================== VDrainToMte2: 前向 V loads → 反向 grad MTE2 排空 ====================
// 标量流跑在 V 管前头, grad DMA 写别名区（自字节 outputBufferSize 起）可能赶在
// 末窗口输入 loads 之前 → V→MTE2 事件对强制排空（与 Mte3Drain 的 MTE3 方向互补）
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::VDrainToMte2()
{
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
