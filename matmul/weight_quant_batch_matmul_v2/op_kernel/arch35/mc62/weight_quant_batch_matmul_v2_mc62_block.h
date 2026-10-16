/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_mc62_block.h
 * \brief WeightQuantBatchMatmulV2 A16W4 pergroup NZ kernel, 面向 1952(编译单元 mc62cm12aa, 8AIC:8AIV=1:1)
 *
 * 数据流(每个 (batch, mBlock, nBlock) 任务):
 *  AIV: GM(W4 NZ 包 + pergroup scale(fp32)/offset(fp16)) --MTE2(DataCopyPad2D)--> UB
 *       --Cast(scale fp32 暂存 -> fp16 ring)--> UB
 *       --VF(Mc62AntiQuantInt4NzGroupVf, (w+offset)*scale, FP16)--> UB W16(4 buffer 交错)
 *       --MTE3(DataCopy, 标准 NZ 散射)--> L1 W16 双槽 --CrossCoreSetFlag(9, MTE3)--> 通知 AIC
 *  AIC: GM(x) --MTE2(Nd2Nz)--> L1 A 双槽; GM(bias) --> L1 bias 双槽(仅任务首 K 窗)
 *       --CrossCoreWaitFlag(9)--> 等 W16 就绪 --> MatmulImpl Iterate 逐 K 窗累加
 *       --CrossCoreSetFlag(8, MTE1)--> 释放 L1 W16 槽; 完整 K 后 GetTensorC Fixpipe 写 GM(FP16)
 *
 * 任务划分: 复用 ASW block（../weight_quant_batch_matmul_v2_asw_block.h）的块调度与 GM 偏移计算:
 *           batch 在核内最外层顺序遍历(不支持 batch 广播); 每 batch 内按 round 步进 usedCoreNum
 *           领取 (mIdx, nIdx) tile, m 方向 4 块滑窗分组、奇数行 n 蛇形反向, 同一核相邻任务共享
 *           N 块权重地址以利于 L2; 最后一轮按 mTailCnt*nTailCnt 做尾块重切分。
 *           block 输出的 offsetA/offsetC/offsetBias 直接使用; W4 NZ 包与 pergroup scale 的
 *           版式相关偏移在 block 的 n 偏移/batch 偏移基础上叠加。
 *
 * L1 W16 槽内为标准 NZ 排布: 元素 (n, k) 位于 n * kWinAlign + (k / 16) * 256 + (k % 16) * 16 区域,
 * 其中 kWinAlign = CeilAlign(本窗实际 kReal, 16)(与 n_first 现有行为一致, 尾窗按实际长度紧凑排布)。
 */
#pragma once

#include "../tool_arch35.h"
#include "../weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../weight_quant_batch_matmul_v2_asw_block.h"
#include "../n_first/basic_block_config.h"
#include "weight_quant_batch_matmul_v2_mc62_config.h"
#include "weight_quant_batch_matmul_v2_mc62_vf.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "lib/matmul_intf.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

using AscendC::DataCopyParams;
using AscendC::GetBlockIdx;
using AscendC::HardEvent;
using AscendC::Nd2NzParams;
using AscendC::SetFlag;
using AscendC::TEventID;
using AscendC::TPipe;
using AscendC::WaitFlag;
using matmul::MatmulImpl;

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
class WeightQuantBatchMatmulV2Mc62Kernel {
    static_assert(wqmmConfig.weightFormat == CubeFormat::NZ && !wqmmConfig.aTrans && !wqmmConfig.bTrans &&
                      wqmmConfig.antiQuantType == QuantType::PER_GROUP,
                  "mc62 kernel only supports A16W4 pergroup NZ, transA=false, transB=false");

public:
    __aicore__ inline WeightQuantBatchMatmulV2Mc62Kernel(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                GM_ADDR quantScale, GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                const wqbmmv2_tiling::WeightQuantBatchMatmulV2Mc62TilingDataParams* tilingData,
                                TPipe* tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitAiv(TPipe* tPipe);
    __aicore__ inline void InitAic(TPipe* tPipe);
    __aicore__ inline void ProcessTaskAiv();
    __aicore__ inline void ProcessTaskAic();
    __aicore__ inline void CopyWeightPacketGmToUb(uint64_t ringIdx, uint64_t wTileOffset, uint64_t nReal,
                                                  uint64_t kOffset, uint64_t kReal);
    __aicore__ inline void CopyAntiQuantParamsGmToUb(uint64_t ringIdx, uint64_t paramTileOffset, uint64_t nReal,
                                                     uint64_t kOffset, uint64_t kReal);
    __aicore__ inline void AntiQuantWindowToL1(uint64_t ringIdx, uint64_t nReal, uint64_t kReal, uint64_t kOffset);
    __aicore__ inline void AntiQuantUnit(uint64_t ringIdx, uint64_t nU, uint64_t nULen, uint64_t kU, uint64_t kULen,
                                         uint64_t kAbsOffset);
    __aicore__ inline void CopyUnitUbToL1(uint64_t nU, uint64_t nULen, uint64_t kU, uint64_t kULen,
                                          uint64_t kWinAlign, uint64_t l1SlotBase);
    __aicore__ inline void SetAivToAic();
    __aicore__ inline void WaitAivToAic();
    __aicore__ inline void SetAicToAiv();
    __aicore__ inline void WaitAicToAiv();
    __aicore__ inline void EndAiv();
    __aicore__ inline void EndAic();

    using MMImpl = MatmulImpl<MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, false>,
                              MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, false>,
                              MatmulType<TPosition::GM, CubeFormat::ND, yType>,
                              MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>, CFG_MDL>;
    MMImpl mmObj_;

    static constexpr uint64_t MTE2_BUF_NUM = vecConfig.ubMte2BufferNum; // W4/scale/offset UB ring 深度(4)
    static constexpr uint64_t W4_SINGLE_BUFFER_SIZE = MC62_UB_W4_TOTAL_SIZE / MTE2_BUF_NUM;       // 16KB
    static constexpr uint64_t SCALE_SINGLE_BUFFER_SIZE = MC62_UB_SCALE_TOTAL_SIZE / MTE2_BUF_NUM; // 1KB
    // fp32 scale 暂存单 buffer 2KB, 经 Cast 转 fp16 后供 VF 读取
    static constexpr uint64_t SCALE_F32_SINGLE_BUFFER_SIZE = MC62_UB_SCALE_F32_TOTAL_SIZE / MTE2_BUF_NUM;
    static constexpr uint64_t W4_PACKET_N1_STRIDE = vecConfig.ubMte2InnerSize * MC62_C0_SIZE;     // n1 行距(元素)

    const wqbmmv2_tiling::WeightQuantBatchMatmulV2Mc62TilingDataParams* tiling_;
    WeightQuantBmmAswBlock block_; // ASW 块调度与 GM 偏移计算

    GlobalTensor<xType> xGlobal_;
    GlobalTensor<wType> wGlobal_;
    GlobalTensor<antiQuantScaleType> scaleGlobal_;
    GlobalTensor<xType> offsetGlobal_;
    GlobalTensor<biasType> biasGlobal_;
    GlobalTensor<yType> yGlobal_;

    // AIV UB buffer
    LocalTensor<int8_t> ubW4Total_;
    LocalTensor<xType> ubW16Total_;
    LocalTensor<xType> ubScaleTotal_;
    LocalTensor<antiQuantScaleType> ubScaleF32Total_;
    LocalTensor<xType> ubOffsetTotal_;

    // L1 buffer (AIC/AIV 共享 TSCM 视图)
    LocalTensor<xType> weightF16L1_;
    LocalTensor<xType> aF16L1_;
    LocalTensor<biasType> biasL1_;

    TEventID vecEventIdVToMte2_[QUADRUPLE_BUFFER_NUM];
    TEventID vecEventIdMte3ToV_[QUADRUPLE_BUFFER_NUM];
    TEventID cubeEventIdsMte1ToMte2_[DOUBLE_BUFFER_NUM];
    TEventID cubeEventIdMte2ToMte1_;

    uint64_t blockIdx_ = 0;
    uint64_t mSize_ = 0;
    uint64_t kSize_ = 0;
    uint64_t nSize_ = 0;
    uint64_t kAlign_ = 0;
    uint64_t groupSize_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t wL1SlotSize_ = 0; // 元素数
    uint64_t aL1SlotSize_ = 0; // 元素数
    bool hasBias_ = false;

    uint64_t cvLoopIdx_ = 0;        // K 窗全局计数(跨任务连续), 决定 L1 双槽奇偶
    uint64_t ubComputeLoopIdx_ = 0; // VF 单元计数, 决定 UB W16 交错槽位
    uint64_t taskCnt_ = 0;          // 任务计数, 决定 bias 双槽奇偶
};

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                                          vecConfig>::
    Init(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale,
         GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
         const wqbmmv2_tiling::WeightQuantBatchMatmulV2Mc62TilingDataParams* tilingData, TPipe* tPipe)
{
    tiling_ = tilingData;
    const TCubeTiling& mmTiling = tilingData->matmulTiling;
    mSize_ = tilingData->aswBlockParams.m;
    kSize_ = tilingData->aswBlockParams.k;
    nSize_ = tilingData->aswBlockParams.n;
    groupSize_ = tilingData->groupSize;
    hasBias_ = tilingData->aswBlockParams.isBias != 0;
    baseM_ = static_cast<uint64_t>(mmTiling.baseM);
    baseN_ = static_cast<uint64_t>(mmTiling.baseN);
    baseK_ = static_cast<uint64_t>(mmTiling.baseK);
    kAlign_ = CeilAlign(kSize_, static_cast<uint64_t>(BLOCK_CUBE));

    ASCENDC_ASSERT(groupSize_ != 0 && groupSize_ % MC62_VF_N_LEN == 0,
                   { KERNEL_LOG(KERNEL_ERROR, "mc62 kernel requires groupSize %% 64 == 0"); });
    ASCENDC_ASSERT(baseK_ % MC62_VF_N_LEN == 0 && baseK_ <= vecConfig.ubMte2InnerSize,
                   { KERNEL_LOG(KERNEL_ERROR, "mc62 kernel requires baseK in {128, 256, 512}"); });
    ASCENDC_ASSERT(CeilDiv(baseN_, static_cast<uint64_t>(BLOCK_CUBE)) * W4_PACKET_N1_STRIDE / 2 <=
                       W4_SINGLE_BUFFER_SIZE,
                   { KERNEL_LOG(KERNEL_ERROR, "mc62 kernel requires baseN <= 64"); });

    Mc62L1Layout l1Layout = GetMc62L1Layout(baseM_, baseN_, baseK_);
    wL1SlotSize_ = l1Layout.wSlotSize;
    aL1SlotSize_ = l1Layout.aSlotSize;
    ASCENDC_ASSERT(l1Layout.totalBytes <= MC62_L1_SIZE * 1024,
                   { KERNEL_LOG(KERNEL_ERROR, "mc62 kernel L1 layout exceeds 1MB"); });

    blockIdx_ = GetBlockIdx();
    if ASCEND_IS_AIV {
        blockIdx_ = blockIdx_ / AscendC::GetTaskRation(); // 1:1 时 GetTaskRation()==1
    }
    block_.Init(&tilingData->aswBlockParams, static_cast<uint32_t>(blockIdx_));

    weightF16L1_ = LocalTensor<xType>(TPosition::TSCM, 0, DOUBLE_BUFFER_NUM * wL1SlotSize_);
    if ASCEND_IS_AIV {
        wGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ wType*>(weight));
        scaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ antiQuantScaleType*>(antiquantScale));
        if constexpr (wqmmConfig.hasAntiQuantOffset) {
            offsetGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ xType*>(antiquantOffset));
        }
        InitAiv(tPipe);
    } else {
        xGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ xType*>(x));
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(y));
        if (hasBias_) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ biasType*>(bias));
        }
        aF16L1_ = LocalTensor<xType>(TPosition::TSCM, l1Layout.aByteOffset, DOUBLE_BUFFER_NUM * aL1SlotSize_);
        if (hasBias_) {
            biasL1_ = LocalTensor<biasType>(TPosition::TSCM, l1Layout.biasByteOffset,
                                            DOUBLE_BUFFER_NUM * MC62_BIAS_L1_HALF_NUM);
        }
        InitAic(tPipe);
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig, vecConfig>::InitAiv(
    TPipe* tPipe)
{
    ubW4Total_ = LocalTensor<int8_t>(TPosition::LCM, MC62_UB_W4_OFFSET, MC62_UB_W4_TOTAL_SIZE);
    ubW16Total_ = LocalTensor<xType>(TPosition::LCM, MC62_UB_W16_OFFSET, MC62_UB_W16_TOTAL_SIZE / sizeof(xType));
    ubScaleTotal_ = LocalTensor<xType>(TPosition::LCM, MC62_UB_SCALE_OFFSET,
                                       MC62_UB_SCALE_TOTAL_SIZE / sizeof(xType));
    ubScaleF32Total_ = LocalTensor<antiQuantScaleType>(TPosition::LCM, MC62_UB_SCALE_F32_OFFSET,
                                                       MC62_UB_SCALE_F32_TOTAL_SIZE / sizeof(antiQuantScaleType));
    ubOffsetTotal_ =
        LocalTensor<xType>(TPosition::LCM, MC62_UB_OFFSET_OFFSET, MC62_UB_OFFSET_TOTAL_SIZE / sizeof(xType));

    for (uint16_t i = 0; i < MTE2_BUF_NUM; ++i) {
        vecEventIdVToMte2_[i] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
    }
    for (uint16_t i = 0; i < MC62_W16_UB_BUF_NUM; ++i) {
        vecEventIdMte3ToV_[i] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig, vecConfig>::InitAic(
    TPipe* tPipe)
{
    cubeEventIdsMte1ToMte2_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
    cubeEventIdsMte1ToMte2_[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
    cubeEventIdMte2ToMte1_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
    mmObj_.SetSubBlockIdx(0);
    mmObj_.Init(&(tiling_->matmulTiling), tPipe);
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig, vecConfig>::Process()
{
    // batch 在核内最外层顺序遍历（mc62 不支持 batch 广播，A/B/C 的 batch 偏移一致），
    // 每 batch 内由 ASW block 按 round 步进 usedCoreNum 领取 (mIdx, nIdx) tile
    for (uint64_t bIdx = 0; bIdx < tiling_->aswBlockParams.batchDimAll; ++bIdx) {
        block_.offset_.batchAOffset = bIdx;
        block_.offset_.batchBOffset = bIdx;
        block_.offset_.batchCOffset = bIdx;
        block_.ResetAddressOffsets();
        for (uint64_t roundIdx = 0; roundIdx < block_.params_.round; ++roundIdx) {
            block_.UpdateBasicIndex(roundIdx);
            block_.UpdateBlockParams(roundIdx);
            if (block_.params_.singleCoreM == 0 || block_.params_.singleCoreN == 0) {
                continue;
            }
            block_.CalcGMOffset<false, false, CubeFormat::NZ>();
            if ASCEND_IS_AIV {
                ProcessTaskAiv();
            } else {
                ProcessTaskAic();
            }
            taskCnt_++;
        }
    }
    if ASCEND_IS_AIV {
        EndAiv();
    } else {
        EndAic();
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::ProcessTaskAiv()
{
    uint64_t nOffset = block_.params_.nIndex * baseN_ + block_.params_.nSplitAddrOffset;
    uint64_t nReal = block_.params_.singleCoreN;
    // W4 NZ 包: 每 batch nSize_*kAlign_ 元素, 每 n 行 kAlign_ 元素
    uint64_t wTileOffset = (block_.offset_.batchBOffset * nSize_ + nOffset) * kAlign_;
    // pergroup scale/offset: GM 布局 (batch, K/groupSize, N); offsetScale 为 block 给出的 n 向偏移
    uint64_t paramTileOffset =
        block_.offset_.batchBOffset * (kSize_ / groupSize_) * nSize_ + block_.offset_.offsetScale;
    for (uint64_t kOffset = 0; kOffset < kSize_; kOffset += baseK_, cvLoopIdx_++) {
        uint64_t kReal = (kOffset + baseK_) > kSize_ ? kSize_ - kOffset : baseK_;
        uint64_t ringIdx = cvLoopIdx_ & (MTE2_BUF_NUM - 1);
        // W4/scale/offset 的 UB ring buffer 复用前, 等待对应 buffer 的 VF 消费完成
        if (cvLoopIdx_ >= MTE2_BUF_NUM) {
            WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2_[ringIdx]);
        }
        CopyWeightPacketGmToUb(ringIdx, wTileOffset, nReal, kOffset, kReal);
        CopyAntiQuantParamsGmToUb(ringIdx, paramTileOffset, nReal, kOffset, kReal);
        event_t eventIdMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
        // L1 W16 双槽复用前, 等待 AIC 释放(前两窗无需等待)
        if (cvLoopIdx_ >= DOUBLE_BUFFER_NUM) {
            WaitAicToAiv();
        }
        AntiQuantWindowToL1(ringIdx, nReal, kReal, kOffset);
        SetAivToAic();
        // 本窗 VF 已读完 W4/scale/offset, 释放对应 UB ring buffer
        SetFlag<HardEvent::V_MTE2>(vecEventIdVToMte2_[ringIdx]);
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::CopyWeightPacketGmToUb(uint64_t ringIdx, uint64_t wTileOffset,
                                                                      uint64_t nReal, uint64_t kOffset,
                                                                      uint64_t kReal)
{
    // W4 NZ 包: GM 布局 (n1, k1, k0=16, n0=16), UB 内 n1 行间按 ubMte2InnerSize(512) * C0 跳写
    DataCopyPad2D(ubW4Total_[ringIdx * W4_SINGLE_BUFFER_SIZE].template ReinterpretCast<wType>(),
                  wGlobal_[wTileOffset + kOffset * static_cast<uint64_t>(BLOCK_CUBE)],
                  CeilDiv(nReal, static_cast<uint64_t>(BLOCK_CUBE)),
                  CeilAlign(kReal, static_cast<uint64_t>(BLOCK_CUBE)) * BLOCK_CUBE, W4_PACKET_N1_STRIDE,
                  kAlign_ * BLOCK_CUBE);
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::CopyAntiQuantParamsGmToUb(uint64_t ringIdx, uint64_t paramTileOffset,
                                                                         uint64_t nReal, uint64_t kOffset,
                                                                         uint64_t kReal)
{
    // pergroup scale: GM 布局 (K/groupSize, N) 的 fp32 原值先载入 fp32 暂存区, UB 内每行 128 元素对齐,
    // 行数为窗口触组数; fp16 转换在 AntiQuantWindowToL1 中经 Cast 完成
    uint64_t rowNum = CeilDiv(kOffset % groupSize_ + kReal, groupSize_);
    uint64_t scaleF32SingleNum = SCALE_F32_SINGLE_BUFFER_SIZE / sizeof(antiQuantScaleType);
    ASCENDC_ASSERT(rowNum * MC62_ANTIQUANT_PARAM_ROW_LEN <= scaleF32SingleNum,
                   { KERNEL_LOG(KERNEL_ERROR, "mc62 kernel antiquant param rows exceed single buffer"); });
    DataCopyPad2D(ubScaleF32Total_[ringIdx * scaleF32SingleNum],
                  scaleGlobal_[paramTileOffset + kOffset / groupSize_ * nSize_], rowNum, nReal,
                  MC62_ANTIQUANT_PARAM_ROW_LEN, nSize_);
    if constexpr (wqmmConfig.hasAntiQuantOffset) {
        uint64_t offsetSingleHalfNum = SCALE_SINGLE_BUFFER_SIZE / sizeof(xType);
        DataCopyPad2D(ubOffsetTotal_[ringIdx * offsetSingleHalfNum],
                      offsetGlobal_[paramTileOffset + kOffset / groupSize_ * nSize_], rowNum, nReal,
                      MC62_ANTIQUANT_PARAM_ROW_LEN, nSize_);
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::AntiQuantWindowToL1(uint64_t ringIdx, uint64_t nReal, uint64_t kReal,
                                                                   uint64_t kOffset)
{
    // fp32 scale 暂存 -> fp16 ring, Cast 与后续 VF 同属 V 流水线按序执行(调用点已等待 MTE2_V)
    uint64_t rowNum = CeilDiv(kOffset % groupSize_ + kReal, groupSize_);
    AscendC::Cast<xType, antiQuantScaleType>(
        ubScaleTotal_[ringIdx * (SCALE_SINGLE_BUFFER_SIZE / sizeof(xType))],
        ubScaleF32Total_[ringIdx * (SCALE_F32_SINGLE_BUFFER_SIZE / sizeof(antiQuantScaleType))],
        RoundMode::CAST_NONE, static_cast<uint32_t>(rowNum * MC62_ANTIQUANT_PARAM_ROW_LEN));
    uint64_t kWinAlign = CeilAlign(kReal, static_cast<uint64_t>(BLOCK_CUBE));
    uint64_t l1SlotBase = (cvLoopIdx_ & 1) * wL1SlotSize_;
    for (uint64_t kU = 0; kU < kReal; kU += MC62_VF_K_LEN) {
        uint64_t kULen = (kU + MC62_VF_K_LEN) > kReal ? kReal - kU : MC62_VF_K_LEN;
        for (uint64_t nU = 0; nU < nReal; nU += MC62_VF_N_LEN) {
            uint64_t nULen = (nU + MC62_VF_N_LEN) > nReal ? nReal - nU : MC62_VF_N_LEN;
            uint64_t bufIdx = ubComputeLoopIdx_ & (MC62_W16_UB_BUF_NUM - 1);
            // UB W16 交错槽复用前, 等待对应 MTE3 搬出完成
            if (ubComputeLoopIdx_ >= MC62_W16_UB_BUF_NUM) {
                WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV_[bufIdx]);
            }
            AntiQuantUnit(ringIdx, nU, nULen, kU, kULen, kOffset + kU);
            event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
            SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
            CopyUnitUbToL1(nU, nULen, kU, kULen, kWinAlign, l1SlotBase);
            SetFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV_[bufIdx]);
            ubComputeLoopIdx_++;
        }
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::AntiQuantUnit(uint64_t ringIdx, uint64_t nU, uint64_t nULen,
                                                             uint64_t kU, uint64_t kULen, uint64_t kAbsOffset)
{
    // 单元 (64n, kULen) 内按 group 边界切段, 每段调用一次 VF, 段长为 64 的倍数
    uint64_t bufIdx = ubComputeLoopIdx_ & (MC62_W16_UB_BUF_NUM - 1);
    // scale 已在 AntiQuantWindowToL1 中 Cast 为 fp16, VF 仍按 fp16 scale 读取
    uint64_t scaleSingleHalfNum = SCALE_SINGLE_BUFFER_SIZE / sizeof(xType);
    uint64_t windowFirstGroup = kAbsOffset / groupSize_;
    uint64_t kSeg = 0;
    while (kSeg < kULen) {
        uint64_t gAbs = (kAbsOffset + kSeg) / groupSize_;
        uint64_t gRemain = (gAbs + 1) * groupSize_ - (kAbsOffset + kSeg);
        uint64_t segLen = gRemain < (kULen - kSeg) ? gRemain : kULen - kSeg;

        Mc62Int4NzGroupVfParams<xType, xType> vfParams;
        vfParams.loopN1 = CeilDiv(nULen, static_cast<uint64_t>(BLOCK_CUBE));
        vfParams.loopInner = segLen >> 3; // 每次迭代 8k x 16n = 128 元素
        vfParams.loopN1DstStride = (kULen >> 3) * VEC_MAX_ELEM_B16 * MC62_W16_UB_BUF_NUM;
        vfParams.innerDstStride = VEC_MAX_ELEM_B16 * MC62_W16_UB_BUF_NUM;
        vfParams.weightN1Stride = W4_PACKET_N1_STRIDE >> 1; // 元素数转 int4b_t 单位
        vfParams.antiQuantScalePhyAddr =
            (__local_mem__ xType*)
                ubScaleTotal_[ringIdx * scaleSingleHalfNum + (gAbs - windowFirstGroup) * MC62_ANTIQUANT_PARAM_ROW_LEN +
                              nU]
                    .GetPhyAddr();
        vfParams.antiQuantOffsetPhyAddr = nullptr;
        if constexpr (wqmmConfig.hasAntiQuantOffset) {
            vfParams.antiQuantOffsetPhyAddr =
                (__local_mem__ xType*)
                    ubOffsetTotal_[ringIdx * scaleSingleHalfNum +
                                   (gAbs - windowFirstGroup) * MC62_ANTIQUANT_PARAM_ROW_LEN + nU]
                        .GetPhyAddr();
        }
        // W4 地址: n1 行起点 (nU/16) * 4096B + k 起点 (kU + kSeg) * 16 元素 * 0.5B
        vfParams.weightLowBitPhyAddr =
            (__local_mem__ int4b_t*)ubW4Total_[ringIdx * W4_SINGLE_BUFFER_SIZE].GetPhyAddr() +
            (nU >> 4) * (W4_PACKET_N1_STRIDE >> 1) + (kU + kSeg) * (BLOCK_CUBE >> 1);
        // W16 输出: 交错槽基址 + 已消费 k 段对应的块偏移
        vfParams.weightHighBitPhyAddr = (__local_mem__ xType*)ubW16Total_[bufIdx * VEC_MAX_ELEM_B16].GetPhyAddr() +
                                        (kSeg >> 3) * VEC_MAX_ELEM_B16 * MC62_W16_UB_BUF_NUM;
        AscendC::VF_CALL<Mc62AntiQuantInt4NzGroupVf<xType, xType, wqmmConfig.hasAntiQuantOffset>>(
            vfParams);
        kSeg += segLen;
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::CopyUnitUbToL1(uint64_t nU, uint64_t nULen, uint64_t kU, uint64_t kULen,
                                                              uint64_t kWinAlign, uint64_t l1SlotBase)
{
    // UB 内单元数据以 128 元素块按 512 元素交错存放, MTE3 逐 n1 行读回并散射为标准 NZ:
    // 元素 (n, k) -> l1SlotBase + n * kWinAlign + (k / 16) * 256 + (k % 16) * 16
    uint64_t bufIdx = ubComputeLoopIdx_ & (MC62_W16_UB_BUF_NUM - 1);
    DataCopyParams params;
    params.blockCount = kULen >> 3;                                // 每 n1 行的 128 元素块数
    params.blockLen = VEC_MAX_ELEM_B16 / BLOCK_CUBE;               // 8 个 32B 块 = 128 half
    params.srcStride = (VEC_MAX_ELEM_B16 * MC62_W16_UB_BUF_NUM - VEC_MAX_ELEM_B16) / BLOCK_CUBE; // 24 个 32B 块
    params.dstStride = 0;
    uint64_t n1Num = CeilDiv(nULen, static_cast<uint64_t>(BLOCK_CUBE));
    for (uint64_t n1i = 0; n1i < n1Num; n1i++) {
        DataCopy(weightF16L1_[l1SlotBase + (nU + n1i * BLOCK_CUBE) * kWinAlign + kU * BLOCK_CUBE],
                 ubW16Total_[bufIdx * VEC_MAX_ELEM_B16 + n1i * (kULen >> 3) * VEC_MAX_ELEM_B16 * MC62_W16_UB_BUF_NUM],
                 params);
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::ProcessTaskAic()
{
    // offsetA/offsetC/offsetBias 由 ASW block 计算, 已含 batch 与 tile 的 m/n 向偏移
    uint64_t mReal = block_.params_.singleCoreM;
    uint64_t nReal = block_.params_.singleCoreN;
    for (uint64_t kOffset = 0; kOffset < kSize_; kOffset += baseK_, cvLoopIdx_++) {
        uint64_t kReal = (kOffset + baseK_) > kSize_ ? kSize_ - kOffset : baseK_;
        // A 双槽复用前, 等待 2 窗之前的 L1->L0 读取完成
        if (cvLoopIdx_ >= DOUBLE_BUFFER_NUM) {
            WaitFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[cvLoopIdx_ & 1]);
        }
        // A: Nd2Nz 搬 (mReal, kReal) 到 L1 A 槽
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = mReal;
        nd2nzParams.dValue = kReal;
        nd2nzParams.srcDValue = kSize_;
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.dstNzC0Stride = CeilAlign(mReal, static_cast<uint64_t>(BLOCK_CUBE));
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 0;
        DataCopy(aF16L1_[(cvLoopIdx_ & 1) * aL1SlotSize_], xGlobal_[block_.offset_.offsetA + kOffset], nd2nzParams);
        // bias 与 k 无关, 仅任务首窗搬运
        if (hasBias_ && kOffset == 0) {
            DataCopy(biasL1_[(taskCnt_ & 1) * MC62_BIAS_L1_HALF_NUM], biasGlobal_[block_.offset_.offsetBias],
                     CeilAlign(nReal, static_cast<uint64_t>(BLOCK_CUBE)));
        }
        SetFlag<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
        WaitFlag<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
        // 等 AIV 本窗 W16 就绪
        WaitAivToAic();

        mmObj_.SetOrgShape(CeilAlign(mReal, static_cast<uint64_t>(BLOCK_CUBE)),
                           CeilAlign(nReal, static_cast<uint64_t>(BLOCK_CUBE)),
                           CeilAlign(kReal, static_cast<uint64_t>(BLOCK_CUBE)),
                           CeilAlign(kReal, static_cast<uint64_t>(BLOCK_CUBE)), nSize_);
        mmObj_.SetTensorA(aF16L1_[(cvLoopIdx_ & 1) * aL1SlotSize_], false);
        mmObj_.SetTensorB(weightF16L1_[(cvLoopIdx_ & 1) * wL1SlotSize_], false);
        if (hasBias_) {
            mmObj_.SetBias(biasL1_[(taskCnt_ & 1) * MC62_BIAS_L1_HALF_NUM]);
        }
        mmObj_.SetTail(mReal, nReal, kReal);
        mmObj_.Iterate(kOffset != 0);

        SetFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[cvLoopIdx_ & 1]);
        // 本窗 W16 已被 L1->L0 消费, 释放 L1 槽给 AIV
        SetAicToAiv();
    }
#ifndef __CCE_KT_TEST__
    mmObj_.GetTensorC(yGlobal_[block_.offset_.offsetC]);
#endif
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::SetAivToAic()
{
#ifndef __CCE_KT_TEST__
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG);
#endif
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::WaitAivToAic()
{
#ifndef __CCE_KT_TEST__
    // 1:1 配比, 仅基础 flag, 无第二 AIV 的 FLAG_ID_MAX 偏移
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);
#endif
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::SetAicToAiv()
{
#ifndef __CCE_KT_TEST__
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
#endif
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig,
                                   vecConfig>::WaitAicToAiv()
{
#ifndef __CCE_KT_TEST__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);
#endif
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig, vecConfig>::EndAiv()
{
    // 排干最后两窗 AIC 释放信号, 保持跨核 flag 收发配对
    if (cvLoopIdx_ > 0) {
        WaitAicToAiv();
    }
    if (cvLoopIdx_ > 1) {
        WaitAicToAiv();
    }
    for (uint16_t idx = 0; idx < ubComputeLoopIdx_ && idx < MC62_W16_UB_BUF_NUM; idx++) {
        WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV_[idx]);
    }
    for (uint16_t idx = 0; idx < cvLoopIdx_ && idx < MTE2_BUF_NUM; idx++) {
        WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2_[idx]);
    }
    for (uint16_t idx = 0; idx < MTE2_BUF_NUM; idx++) {
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(vecEventIdVToMte2_[idx]);
    }
    for (uint16_t idx = 0; idx < MC62_W16_UB_BUF_NUM; idx++) {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(vecEventIdMte3ToV_[idx]);
    }
}

template <typename xType, typename wType, typename antiQuantScaleType, typename biasType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ inline void
WeightQuantBatchMatmulV2Mc62Kernel<xType, wType, antiQuantScaleType, biasType, yType, wqmmConfig, vecConfig>::EndAic()
{
    // 排干最后两窗的 MTE1->MTE2 事件
    if (cvLoopIdx_ > 1) {
        WaitFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[cvLoopIdx_ & 1]);
    }
    if (cvLoopIdx_ > 0) {
        WaitFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[(cvLoopIdx_ + 1) & 1]);
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
}
} // namespace WeightQuantBatchMatmulV2::Arch35
