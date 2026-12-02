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
 * \file tiling_cost_evaluator.cpp
 * \brief
 */
#include "tiling_cost_evaluator.h"
#include "common/inc/op_host/op_const_def_nn.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include <algorithm>
#include <numeric>

namespace optiling {

using Ops::NN::MathUtil;

static constexpr uint64_t DATA_SIZE_FP32 = 4UL;
static constexpr double SECONDS_TO_US = 1e6;

// Tiling cost evaluation constants
static constexpr uint64_t FIXP_ALIGN_SIZE = 128UL;
static constexpr double FIXP_ALIGN_PENALTY_FACTOR = 0.6;      // baseN/N非128B对齐，强惩罚
static constexpr double FIXP_TAIL_ALIGN_PENALTY_FACTOR = 0.8; // 仅尾块n非128B对齐，弱惩罚
static constexpr double VECTOR_HEAD_COST_US = 0.6;
static constexpr int64_t VEC_CAL_BYTES_PER_CYCLE = 256;
static constexpr double MXFP4_PER_GROUP_SCALE_RATIO = 1.0 / 16;
static constexpr double MXFP8_PER_GROUP_SCALE_RATIO = 1.0 / 32;
static constexpr double HIF4_PER_GROUP_SCALE_RATIO = 1.0 / 8;
static constexpr uint64_t SCALE_GROUP_BYTES_RATIO_MX = 32UL;
static constexpr uint64_t SCALE_GROUP_BYTES_RATIO_HIF4 = 16UL;

// MTE2 burst 对齐粒度：burst_len / src_stride 未对齐时按该粒度补齐或跨行整行搬运，
// 实际搬运量大于名义数据量，由 CalcMte2TileMisalignRatio 按笔数闭式累计
static constexpr uint64_t MTE2_BURST_ALIGN_SIZE = 128UL;
static constexpr double MTE2_UNALIGNED_PENALTY = 0.85; // AIV 侧 workspace/输出搬运（EstimateStreamkAivTime）的拆包惩罚因子

// dn2nz/nd2nz 连续整块拆分的行距(src_stride)上限：读取数据连续（burst 内轴覆盖整行，
// 即 baseM>=M / baseN>=N）且行距不超过指令上限时，整个矩阵当成一个连续数据块拆分，
// 实际搬运量仅尾部一次补齐，替代逐笔补齐/跨行模型。
// 指令映射：A/B 数据始终走 nd2nz(B8)；per-group scale 走 B16（两个 e8m0 打包为一个 half），
// 转置侧（transA 的 scaleA / 非 transB 的 scaleB）镜像布局走 nd2nz，
// 非转置侧（非 transA 的 scaleA / transB 的 scaleB）走 dn2nz
static constexpr uint64_t DN2NZ_CONTIGUOUS_STRIDE_BYTES = 128UL;  // dn2nz：K 内轴 scale 搬运
static constexpr uint64_t ND2NZ_CONTIGUOUS_STRIDE_BYTES = 256UL;   // nd2nz：A/B 数据与 K 外轴 scale 搬运

// MTE1 LoadData 拆分相关常量（参考 block_mmad_mx.h）
static constexpr uint64_t BLOCK_CUBE = 16UL;
static constexpr uint64_t B4_MIN_STEP = 4UL;    // FP4类型最小搬运步长，单位为BLOCK_CUBE
static constexpr uint64_t B4_SPLIT_BASE = 64UL; // B4_MIN_STEP * BLOCK_CUBE，baseM/baseN为64倍数时不拆

// 字节数按 MTE2 burst 对齐粒度向上取整
static uint64_t Mte2CeilToBurstAlign(uint64_t bytes)
{
    return ((bytes + MTE2_BURST_ALIGN_SIZE - 1UL) / MTE2_BURST_ALIGN_SIZE) * MTE2_BURST_ALIGN_SIZE;
}

// per-group scale 流量随对应操作数数据量按分组比例叠加
static double GetPerGroupScaleVolumeRatio(const QuantBatchMatmulInfo& inputInfo, ge::DataType dtype)
{
    if (inputInfo.isMxPerGroup) {
        return (dtype == ge::DT_FLOAT4_E2M1) ? (1.0 + MXFP4_PER_GROUP_SCALE_RATIO) :
                                               (1.0 + MXFP8_PER_GROUP_SCALE_RATIO);
    }
    if (inputInfo.isHif4PerGroup) {
        return 1.0 + HIF4_PER_GROUP_SCALE_RATIO;
    }
    return 1.0;
}

TilingCostEvaluator::TilingCostEvaluator(const SocSpecifyParams& socParmas) : socParams_(socParmas) {}

// CaseInfo 关键除数非零校验，避免评估时除零。
bool TilingCostEvaluator::IsValidCaseInfo(const CaseInfo& caseInfo) const
{
    return caseInfo.baseM != 0UL && caseInfo.baseN != 0UL && caseInfo.baseK != 0UL && caseInfo.usedCoreNum != 0UL &&
           caseInfo.mSize != 0UL && caseInfo.nSize != 0UL && caseInfo.kSize != 0UL;
}

// SocSpecifyParams 关键除数非零校验，避免评估时除零。
bool TilingCostEvaluator::IsValidSocParams() const
{
    return socParams_.freq != 0.0 && socParams_.l2Bw != 0.0 && socParams_.hbmBw != 0.0 && socParams_.l0Bw != 0.0 &&
           socParams_.l0mxBw != 0.0 && socParams_.l0BwB4KoutterAxis != 0.0;
}

double TilingCostEvaluator::GetRealL2Bw(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo)
{
    // 单核峰值带宽由总带宽按满核数换算，核数不足时按比例缩减；
    // burst_len/src_stride 未对齐的拆包开销已按实际搬运流量放大建模，此处不再重复折损带宽
    double perCoreBw = socParams_.l2Bw / static_cast<double>(compileInfo.aicNum);
    return std::min(socParams_.l2Bw, perCoreBw * static_cast<double>(caseInfo.usedCoreNum));
}

double TilingCostEvaluator::GetRealHbmBw(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo)
{
    // 单核峰值带宽由总带宽按满核数换算，核数不足时按比例缩减；
    // burst_len/src_stride 未对齐的拆包开销已按实际搬运流量放大建模，此处不再重复折损带宽
    double perCoreBw = socParams_.hbmBw / static_cast<double>(compileInfo.aicNum);
    return std::min(socParams_.hbmBw, perCoreBw * static_cast<double>(caseInfo.usedCoreNum));
}

void TilingCostEvaluator::EsitmateMmadTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                           AicTimeCost& res)
{
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t totalTiles = mCnt * nCnt;
    uint64_t roundPerCore = MathUtil::CeilDivision(totalTiles, caseInfo.usedCoreNum);

    uint64_t baseMFracM = MathUtil::CeilDivision(caseInfo.baseM, socParams_.mmadFracM);
    uint64_t baseNFracN = MathUtil::CeilDivision(caseInfo.baseN, socParams_.mmadFracN);
    uint64_t baseKFracK = MathUtil::CeilDivision(GetSizeWithDataType(caseInfo.baseK, inputInfo.aDtype),
                                                 socParams_.mmadFracK);
    double freqMhz = static_cast<double>(socParams_.freq * GHZ_TO_MHZ);
    double oneBlockMmadtime = static_cast<double>(baseMFracM * baseNFracN * baseKFracK) / freqMhz;

    uint64_t fullKIter = caseInfo.kSize / caseInfo.baseK;
    uint64_t kTail = caseInfo.kSize % caseInfo.baseK;
    uint64_t kTailFracK = 0UL;
    double oneRoundMmadTime = oneBlockMmadtime * static_cast<double>(fullKIter);
    if (kTail != 0UL) {
        kTailFracK = MathUtil::CeilDivision(GetSizeWithDataType(kTail, inputInfo.aDtype), socParams_.mmadFracK);
        double tailBlockMmadtime = static_cast<double>(baseMFracM * baseNFracN * kTailFracK) / freqMhz;
        oneRoundMmadTime += tailBlockMmadtime;
    }

    bool mHasTail = (caseInfo.mSize % caseInfo.baseM != 0);
    bool nHasTail = (caseInfo.nSize % caseInfo.baseN != 0);
    uint64_t mTail = mHasTail ? (caseInfo.mSize % caseInfo.baseM) : caseInfo.baseM;
    uint64_t nTail = nHasTail ? (caseInfo.nSize % caseInfo.baseN) : caseInfo.baseN;

    // 尾轮 tile 范围：单轮时全部 tile 都在尾轮，多轮时仅最后一轮
    uint64_t fullRoundTiles = (roundPerCore > 1UL) ? (roundPerCore - 1UL) * caseInfo.usedCoreNum : 0UL;
    double maxLastRoundTime = 0;
    for (uint64_t t = fullRoundTiles; t < totalTiles; t++) {
        uint64_t mi = t / nCnt;
        uint64_t ni = t % nCnt;
        uint64_t mDim = (mi == mCnt - 1UL && mHasTail) ? mTail : caseInfo.baseM;
        uint64_t nDim = (ni == nCnt - 1UL && nHasTail) ? nTail : caseInfo.baseN;
        uint64_t tileMFracM = MathUtil::CeilDivision(mDim, socParams_.mmadFracM);
        uint64_t tileNFracN = MathUtil::CeilDivision(nDim, socParams_.mmadFracN);
        double tileTime = static_cast<double>(tileMFracM * tileNFracN * baseKFracK) / freqMhz *
                          static_cast<double>(fullKIter);
        if (kTail != 0UL) {
            tileTime += static_cast<double>(tileMFracM * tileNFracN * kTailFracK) / freqMhz;
        }
        if (tileTime > maxLastRoundTime) {
            maxLastRoundTime = tileTime;
        }
    }
    res.mmadLastRoundMaxtime = maxLastRoundTime;

    if (roundPerCore <= 1UL) {
        res.mmadTotalTime = maxLastRoundTime;
    } else {
        res.mmadTotalTime = (roundPerCore - 1UL) * oneRoundMmadTime + maxLastRoundTime;
    }
}

double TilingCostEvaluator::CalcTileMte1Time(const QuantBatchMatmulInfo& inputInfo, uint64_t mDim, uint64_t nDim,
                                             uint64_t kDim) const
{
    // FP4/HIF4 且 K 为外轴时才使用 l0ABwB4KoutterAxis，其余情况均用 l0ABw
    bool isFp4Type = (inputInfo.aDtype == ge::DT_FLOAT4_E2M1 || inputInfo.aDtype == ge::DT_FLOAT4_E1M2 ||
                      inputInfo.aDtype == Ops::NN::DT_HIFLOAT4);
    double aBw = (isFp4Type && inputInfo.transA) ? socParams_.l0BwB4KoutterAxis : socParams_.l0Bw;
    double bBw = (isFp4Type && !inputInfo.transB) ? socParams_.l0BwB4KoutterAxis : socParams_.l0Bw;
    double freqMhz = static_cast<double>(socParams_.freq * GHZ_TO_MHZ);

    double aBytes = GetSizeWithDataType(mDim * kDim, inputInfo.aDtype);
    double bBytes = GetSizeWithDataType(nDim * kDim, inputInfo.aDtype);
    double scaleBytes = 0;
    if (inputInfo.isMxPerGroup) {
        scaleBytes = static_cast<double>((mDim + nDim) * kDim) / SCALE_GROUP_BYTES_RATIO_MX;
    } else if (inputInfo.isHif4PerGroup) {
        scaleBytes = static_cast<double>((mDim + nDim) * kDim) / SCALE_GROUP_BYTES_RATIO_HIF4;
    }
    double time = scaleBytes / socParams_.l0mxBw + aBytes / aBw + bBytes / bBw;
    return time / freqMhz;
}

void TilingCostEvaluator::EstimateMte1Time(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                           AicTimeCost& res)
{
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t totalTiles = mCnt * nCnt;
    uint64_t roundPerCore = MathUtil::CeilDivision(totalTiles, caseInfo.usedCoreNum);

    uint64_t fullKIter = caseInfo.kSize / caseInfo.baseK;
    uint64_t kTail = caseInfo.kSize % caseInfo.baseK;

    double oneFullBlockMte1time = CalcTileMte1Time(inputInfo, caseInfo.baseM, caseInfo.baseN, caseInfo.baseK);
    double oneRoundMte1Time = oneFullBlockMte1time * static_cast<double>(fullKIter);
    if (kTail != 0UL) {
        oneRoundMte1Time += CalcTileMte1Time(inputInfo, caseInfo.baseM, caseInfo.baseN, kTail);
    }

    bool mHasTail = (caseInfo.mSize % caseInfo.baseM != 0);
    bool nHasTail = (caseInfo.nSize % caseInfo.baseN != 0);
    uint64_t mTail = mHasTail ? (caseInfo.mSize % caseInfo.baseM) : caseInfo.baseM;
    uint64_t nTail = nHasTail ? (caseInfo.nSize % caseInfo.baseN) : caseInfo.baseN;

    // 尾轮 tile 范围：单轮时全部 tile 都在尾轮，多轮时仅最后一轮
    uint64_t fullRoundTiles = (roundPerCore > 1UL) ? (roundPerCore - 1UL) * caseInfo.usedCoreNum : 0UL;
    double maxLastRoundTime = 0;
    for (uint64_t t = fullRoundTiles; t < totalTiles; t++) {
        uint64_t mi = t / nCnt;
        uint64_t ni = t % nCnt;
        uint64_t mDim = (mi == mCnt - 1UL && mHasTail) ? mTail : caseInfo.baseM;
        uint64_t nDim = (ni == nCnt - 1UL && nHasTail) ? nTail : caseInfo.baseN;
        double tileTime = CalcTileMte1Time(inputInfo, mDim, nDim, caseInfo.baseK) * static_cast<double>(fullKIter);
        if (kTail != 0UL) {
            tileTime += CalcTileMte1Time(inputInfo, mDim, nDim, kTail);
        }
        if (tileTime > maxLastRoundTime) {
            maxLastRoundTime = tileTime;
        }
    }
    res.mte1LastRoundMaxtime = maxLastRoundTime;

    if (roundPerCore <= 1UL) {
        res.mte1TotalTime = maxLastRoundTime;
    } else {
        res.mte1TotalTime = (roundPerCore - 1UL) * oneRoundMte1Time + maxLastRoundTime;
    }
}

// burst_len / src_stride 未对齐时，单笔 burst 覆盖的 128B 行数整行搬运，实际搬运量大于名义量：
// - burst_len 未对齐：每笔尾部按 128B 粒度补齐；
// - src_stride（burst 起始间行距）未对齐：起始相位逐笔漂移，跨行 burst 按覆盖行数整行搬运。
// 起始相位序列 p_i = (i * stepBytes) mod align，步进 d = stepBytes mod align，周期 L = align / gcd(d, align)，
// 一个周期内相位遍历 {0, g, 2g, ..., align-g}（g = gcd），整周期按相位集合闭式累加，尾笔按真实序列补齐；
// 整周期求和与首笔相位无关，首笔相位近似取 0，仅影响不足一个周期的尾笔（<= align - 1 笔）
double TilingCostEvaluator::CalcMte2TileMisalignRatio(uint64_t burstBytes, uint64_t stepBytes, uint64_t repeat)
{
    const double nominalBytes = static_cast<double>(repeat) * static_cast<double>(burstBytes);
    if (burstBytes == 0UL || repeat == 0UL) {
        return 1.0;
    }
    const uint64_t gcdVal = std::gcd(stepBytes % MTE2_BURST_ALIGN_SIZE, MTE2_BURST_ALIGN_SIZE);
    const uint64_t phaseCycle = MTE2_BURST_ALIGN_SIZE / gcdVal;
    const uint64_t fullCycles = repeat / phaseCycle;
    const uint64_t remainBursts = repeat % phaseCycle;

    double cycleBytes = 0.0;
    for (uint64_t phase = 0; phase < phaseCycle; ++phase) {
        cycleBytes += static_cast<double>(Mte2CeilToBurstAlign(phase * gcdVal + burstBytes));
    }
    double remainBytes = 0.0;
    uint64_t phase = 0;
    for (uint64_t burst = 0; burst < remainBursts; ++burst) {
        remainBytes += static_cast<double>(Mte2CeilToBurstAlign(phase + burstBytes));
        phase = (phase + stepBytes) % MTE2_BURST_ALIGN_SIZE;
    }
    const double actualBytes = static_cast<double>(fullCycles) * cycleBytes + remainBytes;
    return actualBytes / nominalBytes;
}

// dn2nz/nd2nz 连续整块拆分规则：读取数据连续（burst 内轴覆盖整行）且行距不超过指令上限
// （dn2nz 128B / nd2nz 256B）时，整个矩阵当成一个连续数据块按 128B 粒度拆分，
// 实际搬运量仅尾部一次补齐
double TilingCostEvaluator::CalcMte2ContiguousBlockRatio(uint64_t matrixBytes)
{
    if (matrixBytes == 0UL) {
        return 1.0;
    }
    return static_cast<double>(Mte2CeilToBurstAlign(matrixBytes)) / static_cast<double>(matrixBytes);
}

// MTE2 耗时评估：考虑 burst_len / src_stride 未 128B 对齐时实际搬运数据量对耗时的影响。
// 名义流量：L2 命中为 tile 间复用数据（A 在 nCnt 个列 tile 间复用 (nCnt-1) 次、B 在 mCnt 个行 tile
// 间复用 (mCnt-1) 次），HBM 命中为 A/B 首次加载的独占数据；
// A/B 按各自 tile 突发结构（转置方向决定搬运内轴）分别计算未对齐放大系数后加权到对应流量，
// per-group scale 流量随对应操作数数据量等比叠加并继承放大系数，最终除以按启动核数缩放的实际带宽
double TilingCostEvaluator::EstimateMte2TimeWithBurstMisalign(const CaseInfo& caseInfo,
                                                              const QuantBatchMatmulInfo& inputInfo,
                                                              const QuantBatchMatmulV3CompileInfo& compileInfo)
{
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    double l2HitBytes = 0;
    double hbmHitBytes = 0;
    if (mCnt > 0UL && nCnt > 0UL) {
        // A 的搬运内轴：transA 时 [K,M] 沿 M 突发（burst=baseM、行距 mSize），否则 [M,K] 沿 K 突发（burst=kL1、行距 kSize）
        double ratioA = CalcMte2TileMisalignRatio(
            GetSizeWithDataType(inputInfo.transA ? caseInfo.baseM : caseInfo.kL1, inputInfo.aDtype),
            GetSizeWithDataType(inputInfo.transA ? inputInfo.mSize : inputInfo.kSize, inputInfo.aDtype),
            inputInfo.transA ? caseInfo.kL1 : caseInfo.baseM);
        double aDataBytes = GetSizeWithDataType(mCnt * caseInfo.baseM * inputInfo.kSize, inputInfo.aDtype);
        double aRowBytes = static_cast<double>(GetSizeWithDataType(inputInfo.mSize, inputInfo.aDtype));
        double aScaleVolumeRatio = GetPerGroupScaleVolumeRatio(inputInfo, inputInfo.aDtype) - 1.0;
        // nd2nz 连续整块拆分：K 外轴 burst 覆盖整行（baseM>=mSize）且行距 mSize<=256B 时，
        // A[K,M] 整个矩阵按一个连续数据块拆分，实际搬运量仅尾部一次补齐
        bool aFullRow = inputInfo.transA && caseInfo.baseM >= inputInfo.mSize;
        if (aFullRow && aRowBytes <= ND2NZ_CONTIGUOUS_STRIDE_BYTES) {
            ratioA = CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(aDataBytes));
        }
        // scaleA 搬运指令随转置方向切换（B16）；HIF4 scale（4B）非 B16 通路，维持继承数据侧放大系数
        double aScaleRatio = ratioA;
        if (inputInfo.isMxPerGroup) {
            if (inputInfo.transA) {
                // K 外轴 scaleA：nd2nz(B16)，镜像布局 [K/32, M]，行距=每个 M 元素 1 字节 e8m0
                if (aFullRow && static_cast<double>(inputInfo.mSize) <= ND2NZ_CONTIGUOUS_STRIDE_BYTES) {
                    aScaleRatio = CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(aDataBytes * aScaleVolumeRatio));
                }
            } else {
                // K 内轴 scaleA：dn2nz(B16) 整 K 一次拷入，行距=行长=kSize*scale占比（每 32 元素 1 字节 e8m0），
                // 恒整行覆盖：行距<=128B 时整块拆分，否则按自身突发结构（burst=步进=行距）逐笔评估
                double aScaleStrideBytes = static_cast<double>(GetSizeWithDataType(inputInfo.kSize, inputInfo.aDtype)) *
                                            aScaleVolumeRatio;
                if (aScaleStrideBytes <= DN2NZ_CONTIGUOUS_STRIDE_BYTES) {
                    aScaleRatio = CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(aDataBytes * aScaleVolumeRatio));
                } else {
                    aScaleRatio = CalcMte2TileMisalignRatio(static_cast<uint64_t>(aScaleStrideBytes),
                                                             static_cast<uint64_t>(aScaleStrideBytes), caseInfo.baseM);
                }
            }
        }
        double aBytes = aDataBytes * ratioA + aDataBytes * aScaleVolumeRatio * aScaleRatio;

        // B 的搬运内轴：transB 时 [N,K] 沿 K 突发（burst=kL1、行距 kSize），否则 [K,N] 沿 N 突发（burst=baseN、行距 nSize）
        double ratioB = CalcMte2TileMisalignRatio(
            GetSizeWithDataType(inputInfo.transB ? caseInfo.kL1 : caseInfo.baseN, inputInfo.bDtype),
            GetSizeWithDataType(inputInfo.transB ? inputInfo.kSize : inputInfo.nSize, inputInfo.bDtype),
            inputInfo.transB ? caseInfo.baseN : caseInfo.kL1);
        double bDataBytes = GetSizeWithDataType(nCnt * caseInfo.baseN * inputInfo.kSize, inputInfo.bDtype);
        double bRowBytes = static_cast<double>(GetSizeWithDataType(inputInfo.nSize, inputInfo.bDtype));
        double bScaleVolumeRatio = GetPerGroupScaleVolumeRatio(inputInfo, inputInfo.bDtype) - 1.0;
        // nd2nz 连续整块拆分：K 外轴 burst 覆盖整行（baseN>=nSize）且行距 nSize<=256B 时整块拆分
        bool bFullRow = !inputInfo.transB && caseInfo.baseN >= inputInfo.nSize;
        if (bFullRow && bRowBytes <= ND2NZ_CONTIGUOUS_STRIDE_BYTES) {
            ratioB = CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(bDataBytes));
        }
        // scaleB 搬运指令随转置方向切换（B16）；HIF4 scale（4B）非 B16 通路，维持继承数据侧放大系数
        double bScaleRatio = ratioB;
        if (inputInfo.isMxPerGroup) {
            if (inputInfo.transB) {
                // K 内轴 scaleB：dn2nz(B16) 整 K 一次拷入，行距=行长=kSize*scale占比（每 32 元素 1 字节 e8m0），
                // 恒整行覆盖：行距<=128B 时整块拆分，否则按自身突发结构（burst=步进=行距）逐笔评估
                double bScaleStrideBytes = static_cast<double>(GetSizeWithDataType(inputInfo.kSize, inputInfo.bDtype)) *
                                            bScaleVolumeRatio;
                if (bScaleStrideBytes <= DN2NZ_CONTIGUOUS_STRIDE_BYTES) {
                    bScaleRatio = CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(bDataBytes * bScaleVolumeRatio));
                } else {
                    bScaleRatio = CalcMte2TileMisalignRatio(static_cast<uint64_t>(bScaleStrideBytes),
                                                             static_cast<uint64_t>(bScaleStrideBytes), caseInfo.baseN);
                }
            } else {
                // K 外轴 scaleB：nd2nz(B16)，镜像布局 [K/32, N]，行距=每个 N 元素 1 字节 e8m0
                if (bFullRow && static_cast<double>(inputInfo.nSize) <= ND2NZ_CONTIGUOUS_STRIDE_BYTES) {
                    bScaleRatio = CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(bDataBytes * bScaleVolumeRatio));
                }
            }
        }
        double bBytes = bDataBytes * ratioB + bDataBytes * bScaleVolumeRatio * bScaleRatio;

        // L2 命中：A 在 nCnt 个列 tile 间复用 (nCnt-1) 次、B 在 mCnt 个行 tile 间复用 (mCnt-1) 次
        l2HitBytes = static_cast<double>(nCnt - 1UL) * aBytes + static_cast<double>(mCnt - 1UL) * bBytes;
        hbmHitBytes = aBytes + bBytes;
    }

    double realL2Bw = GetRealL2Bw(caseInfo, compileInfo) * SECONDS_TO_US;
    double realHbmBw = GetRealHbmBw(caseInfo, compileInfo) * SECONDS_TO_US;
    return l2HitBytes / realL2Bw + hbmHitBytes / realHbmBw;
}

void TilingCostEvaluator::EstimateMte2Time(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                           const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res)
{
    // 后继会考虑全载的影响
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t totalTiles = mCnt * nCnt;
    uint64_t roundPerCore = MathUtil::CeilDivision(totalTiles, caseInfo.usedCoreNum);

    // burst_len/src_stride 未对齐的实际搬运量在 EstimateMte2TimeWithBurstMisalign 中按流量放大建模
    res.mte2TotalTime = EstimateMte2TimeWithBurstMisalign(caseInfo, inputInfo, compileInfo);

    // 尾轮MTE2耗时：单轮时等于总耗时，多轮时按尾轮tile数占比估算
    if (roundPerCore <= 1UL) {
        res.mte2LastRoundMaxtime = res.mte2TotalTime;
    } else {
        uint64_t fullRoundTiles = (roundPerCore - 1UL) * caseInfo.usedCoreNum;
        uint64_t lastRoundTiles = totalTiles - fullRoundTiles;
        res.mte2LastRoundMaxtime = res.mte2TotalTime *
                                   (static_cast<double>(lastRoundTiles) / static_cast<double>(totalTiles));
    }
}

void TilingCostEvaluator::EstimateFixpTime(const CaseInfo& caseInfo, const QuantBatchMatmulV3CompileInfo& compileInfo,
                                           AicTimeCost& res)
{
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t totalTiles = mCnt * nCnt;
    uint64_t roundPerCore = MathUtil::CeilDivision(totalTiles, caseInfo.usedCoreNum);
    uint64_t outTypeSize = caseInfo.outTypeSize;

    // 理想单核每cycle搬运字节，由l2Bw按满核数换算
    double l2BwInBPerCycle = socParams_.l2Bw * SECONDS_TO_US /
                             (static_cast<double>(socParams_.freq) * compileInfo.aicNum);

    // baseN或N非128B对齐时对fixp带宽影响最大，强惩罚影响所有轮的主块
    bool strongPenalty = (caseInfo.baseN * outTypeSize % FIXP_ALIGN_SIZE != 0) ||
                         (caseInfo.nSize * outTypeSize % FIXP_ALIGN_SIZE != 0);

    // 主块fixp耗时
    double mainBw = l2BwInBPerCycle;
    if (strongPenalty) {
        mainBw *= FIXP_ALIGN_PENALTY_FACTOR;
    }
    double mainFixpTime = caseInfo.baseM * caseInfo.baseN * outTypeSize /
                          (mainBw * static_cast<double>(socParams_.freq));

    // 尾块fixp耗时：仅当N方向有尾块时计算
    bool nHasTail = (caseInfo.nSize % caseInfo.baseN != 0);
    uint64_t nTail = caseInfo.nSize % caseInfo.baseN;
    double tailFixpTime = 0;
    if (nHasTail) {
        double tailBw = l2BwInBPerCycle;
        bool tailUnaligned = (nTail * outTypeSize % FIXP_ALIGN_SIZE != 0);
        if (strongPenalty) {
            // baseN或N非对齐，强惩罚
            tailBw *= FIXP_ALIGN_PENALTY_FACTOR;
        } else if (tailUnaligned) {
            // 主块对齐但尾块n非128B对齐，影响相对较小，弱惩罚
            tailBw *= FIXP_TAIL_ALIGN_PENALTY_FACTOR;
        }
        tailFixpTime = caseInfo.baseM * nTail * outTypeSize / (tailBw * static_cast<double>(socParams_.freq));
    }

    // 每轮取主块和尾块耗时最大值
    double oneRoundFixpTime = std::max(mainFixpTime, tailFixpTime);

    res.fixpipeTotalTime = oneRoundFixpTime * static_cast<double>(roundPerCore);

    if (roundPerCore <= 1UL) {
        res.fixpipeLastRoundMaxtime = res.fixpipeTotalTime;
    } else {
        res.fixpipeLastRoundMaxtime = oneRoundFixpTime;
    }
}

bool TilingCostEvaluator::EvaluateAicTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                          const QuantBatchMatmulV3CompileInfo& compileInfo, AicTimeCost& res)
{
    // 非零校验：除数为 0 的非法输入返回 false，避免除零。
    if (!IsValidCaseInfo(caseInfo) || compileInfo.aicNum == 0 || !IsValidSocParams()) {
        res = {};
        return false;
    }
    // 1. 分段耗时估算
    EsitmateMmadTime(caseInfo, inputInfo, res);
    EstimateMte1Time(caseInfo, inputInfo, res);
    EstimateMte2Time(caseInfo, inputInfo, compileInfo, res);
    EstimateFixpTime(caseInfo, compileInfo, res);

    // 2. 根据分段结果计算流水线总耗时
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t roundPerCore = MathUtil::CeilDivision(mCnt * nCnt, caseInfo.usedCoreNum);
    double kIter = static_cast<double>(caseInfo.kSize) / static_cast<double>(caseInfo.baseK);
    double kL1d = static_cast<double>(caseInfo.kL1);

    // 从分段结果推导单块/单轮耗时用于流水线分析
    double oneBlockMmadtime = res.mmadTotalTime / (kIter * static_cast<double>(roundPerCore));
    double oneBlockMte1time = res.mte1TotalTime / (kIter * static_cast<double>(roundPerCore));
    double oneRoundFixpTime = res.fixpipeTotalTime / static_cast<double>(roundPerCore);

    // 3. 流水线重叠分析
    bool isMmadlongerMte1 = oneBlockMmadtime > oneBlockMte1time;
    bool isMmadLongerMte2 = res.mmadTotalTime > res.mte2TotalTime;
    bool isMte2longerMte1 = res.mte2TotalTime > oneBlockMte1time * kIter;

    double totalTime = 0;
    double mte2TimeForFirstKl1 = (res.mte2TotalTime / static_cast<double>(roundPerCore)) *
                                 (kL1d / static_cast<double>(caseInfo.kSize));
    if (isMmadLongerMte2 && isMmadlongerMte1) {
        // mmad为瓶颈：mte2首次加载不重叠，后续被mmad掩盖
        totalTime = mte2TimeForFirstKl1 + res.mmadTotalTime;
    } else if (!isMmadLongerMte2 && isMte2longerMte1) {
        // mte2为瓶颈：mmad/mte1在每个kL1块内被mte2掩盖
        totalTime = res.mte2TotalTime +
                    (isMmadlongerMte1 ? oneBlockMmadtime : oneBlockMte1time) * (kL1d / caseInfo.baseK);
    } else if (!isMmadlongerMte1 && !isMte2longerMte1) {
        // mte1为瓶颈：mte2首次加载 + mte1全量 + mmad末尾块
        totalTime = mte2TimeForFirstKl1 + res.mte1TotalTime + oneBlockMmadtime;
    }

    // 4. fixp是否成为瓶颈
    if (oneRoundFixpTime > res.mmadTotalTime / static_cast<double>(roundPerCore)) {
        // fixp单轮耗时超过mmad单轮，fixp成为瓶颈
        totalTime = mte2TimeForFirstKl1 + oneBlockMmadtime * (kL1d / caseInfo.baseK) + res.fixpipeTotalTime;
    } else {
        // fixp可被mmad掩盖，仅追加单轮fixp耗时
        totalTime += oneRoundFixpTime;
    }

    res.totalTime = totalTime;
    return true;
}

void TilingCostEvaluator::EstimateStreamkAivTime(const CaseInfo& caseInfo, const QuantBatchMatmulInfo& inputInfo,
                                                 const QuantBatchMatmulV3CompileInfo& compileInfo, uint64_t kCnt,
                                                 StreamKTimeCost& res)
{
    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t mnCnt = mCnt * nCnt;
    uint64_t aicNum = static_cast<uint64_t>(compileInfo.aicNum);
    uint64_t aivNum = static_cast<uint64_t>(compileInfo.aivNum);

    // streamK 尾部 tile 数：未能占满一整轮核的 tile，需要跨 K 方向 reduce
    uint64_t tailMnCnt = mnCnt % aicNum;
    if (tailMnCnt == 0UL) {
        tailMnCnt = mnCnt;
    }

    bool mHasTail = (caseInfo.mSize % caseInfo.baseM != 0);
    bool nHasTail = (caseInfo.nSize % caseInfo.baseN != 0);
    uint64_t mTail = mHasTail ? (caseInfo.mSize % caseInfo.baseM) : caseInfo.baseM;
    uint64_t nTail = nHasTail ? (caseInfo.nSize % caseInfo.baseN) : caseInfo.baseN;

    // 参考 block_epilogue_streamk.h 的 UpdateAivParams 逻辑：
    //   taskRation = GetTaskRation() = aivNum / aicNum
    //   curML1InAiv 为该 tile 的实际 m 维度 (尾块为 mTail)
    //   curAlignedNInAiv = CeilAlign(curNL1InAiv, ONE_BLK_SIZE) (元素数, FP32 时 32 元素)
    //   mBurstBase = CeilAlign(CeilDiv(curML1InAiv, kCnt * taskRation),
    //                          CeilDiv(UB2GM_SRCGAP_UNIT=32, curAlignedNInAiv))
    //   mBurstCnt  = CeilDiv(curML1InAiv, mBurstBase)  <- 真正干活的 AIV 任务数
    //   kCntIndex < mBurstCnt 的 AIV 才搬运，其余 mBurst=0 直接返回
    uint64_t taskRation = (aicNum == 0UL) ? 1UL : aivNum / aicNum;
    taskRation = (taskRation == 0UL) ? 1UL : taskRation;
    constexpr uint64_t ONE_BLK_ELEMS_FP32 = 32UL; // AscendC::ONE_BLK_SIZE / sizeof(fp32)
    constexpr uint64_t UB2GM_SRCGAP_UNIT = 32UL;

    uint64_t totalWs2UBBytes = 0UL;
    uint64_t totalParticipatingAiv = 0UL;
    uint64_t maxSKblockPerCore = 0;

    // 这里可以统计每组的
    for (uint64_t i = 0UL; i < tailMnCnt; i++) {
        uint64_t t = mnCnt - 1UL - i;
        uint64_t mi = t / nCnt;
        uint64_t ni = t % nCnt;
        uint64_t mDim = (mi == mCnt - 1UL && mHasTail) ? mTail : caseInfo.baseM;
        uint64_t nDim = (ni == nCnt - 1UL && nHasTail) ? nTail : caseInfo.baseN;

        uint64_t curAlignedN = ops::CeilAlign(nDim, ONE_BLK_ELEMS_FP32);
        uint64_t mAlignUnit = (curAlignedN == 0UL) ? 1UL : MathUtil::CeilDivision(UB2GM_SRCGAP_UNIT, curAlignedN);
        uint64_t perTaskM = MathUtil::CeilDivision(mDim, kCnt * taskRation);
        uint64_t mBurstBase = ops::CeilAlign(perTaskM, mAlignUnit);
        if (mBurstBase == 0UL) {
            mBurstBase = 1UL;
        }
        uint64_t mBurstCnt = MathUtil::CeilDivision(mDim, mBurstBase);
        // 每个 tile 真正干活的 AIV 任务数 = min(mBurstCnt, kCnt * taskRation)
        uint64_t activeAiv = std::min(mBurstCnt, kCnt * taskRation);
        totalParticipatingAiv += activeAiv;

        // 每个 tile 将 kCnt 个 mDim*nDim 的 workspace partial sum 搬入 UB
        uint64_t curBlock = mDim * nDim * DATA_SIZE_FP32;
        totalWs2UBBytes += kCnt * curBlock;

        if (curBlock > maxSKblockPerCore) {
            maxSKblockPerCore = curBlock;
        }
    }

    // 总参与搬运核数不超过 aivNum
    uint64_t participatingAiv = std::min(totalParticipatingAiv, aivNum);
    if (participatingAiv == 0UL) {
        participatingAiv = 1UL;
    }

    // 实际 L2 带宽：按参与核数扩展，上限为总 L2 带宽
    double perAivBw = (aivNum == 0UL) ? socParams_.l2Bw : socParams_.l2Bw / static_cast<double>(aivNum);
    double realBw = std::min(socParams_.l2Bw, perAivBw * static_cast<double>(participatingAiv));

    // baseN 非对齐惩罚：workspace 为 FP32, baseN*FP32 需 128B 对齐，否则 MTE2 拆包导致带宽折损
    if (caseInfo.baseN * DATA_SIZE_FP32 % MTE2_BURST_ALIGN_SIZE != 0UL) {
        realBw *= MTE2_UNALIGNED_PENALTY;
    }
    res.workspace2UBCost = static_cast<double>(totalWs2UBBytes) / (realBw * SECONDS_TO_US);

    // 4. vecCalCost
    res.vecCalCost = static_cast<double>(maxSKblockPerCore) /
                     (VEC_CAL_BYTES_PER_CYCLE * static_cast<double>(socParams_.freq * GHZ_TO_MHZ) *
                      static_cast<double>(taskRation));

    // 5. ub2GMCost
    uint64_t cDtypeBytes = GetSizeWithDataType(1UL, inputInfo.cDtype);
    uint64_t outTileBytes = totalWs2UBBytes * cDtypeBytes / static_cast<uint64_t>(DATA_SIZE_FP32);
    if (caseInfo.baseN * cDtypeBytes % MTE2_BURST_ALIGN_SIZE != 0UL) {
        realBw *= MTE2_UNALIGNED_PENALTY;
    }
    res.ub2GMCost = static_cast<double>(outTileBytes) / (realBw * SECONDS_TO_US);

    res.aivTotalTime = res.vectorHeadCost + res.workspace2UBCost + res.vecCalCost + res.ub2GMCost;
}

bool TilingCostEvaluator::EvaluateStreamkCost(const CaseInfo& caseInfo, uint64_t skSingleCoreK,
                                              const QuantBatchMatmulInfo& inputInfo,
                                              const QuantBatchMatmulV3CompileInfo& compileInfo, StreamKTimeCost& res)
{
    // 非零校验：除数为 0 的非法输入返回 false，避免除零。
    if (!IsValidCaseInfo(caseInfo) || compileInfo.aicNum == 0 || compileInfo.aivNum == 0 || skSingleCoreK == 0UL ||
        !IsValidSocParams()) {
        return false;
    }

    uint64_t mCnt = MathUtil::CeilDivision(caseInfo.mSize, caseInfo.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(caseInfo.nSize, caseInfo.baseN);
    uint64_t mnCnt = mCnt * nCnt;
    uint64_t aicNum = static_cast<uint64_t>(compileInfo.aicNum);
    uint64_t kCnt = MathUtil::CeilDivision(caseInfo.kSize, skSingleCoreK);
    uint64_t cDtypeBytes = GetSizeWithDataType(1UL, inputInfo.cDtype);

    // 1. aicCost: DP+SK or pure SK
    if (mnCnt > aicNum) {
        // DP+SK
        int64_t tailMNTileNum = static_cast<int64_t>(mnCnt % aicNum);
        int64_t totalMNTileNumInDP = static_cast<int64_t>(mnCnt) - tailMNTileNum;

        int64_t dpMTileNum = static_cast<int64_t>(mCnt);
        int64_t dpNTileNum = static_cast<int64_t>(nCnt);
        if (tailMNTileNum > 0) {
            dpNTileNum = totalMNTileNumInDP / static_cast<int64_t>(mCnt);
        }

        uint64_t dpMCoveredSize = static_cast<uint64_t>(dpMTileNum) * caseInfo.baseM;
        if (dpMCoveredSize > caseInfo.mSize) {
            dpMCoveredSize = caseInfo.mSize;
        }
        uint64_t dpNCoveredSize = static_cast<uint64_t>(dpNTileNum) * caseInfo.baseN;
        if (dpNCoveredSize > caseInfo.nSize) {
            dpNCoveredSize = caseInfo.nSize;
        }

        CaseInfo dpCaseInfo = caseInfo;
        dpCaseInfo.mSize = dpMCoveredSize;
        dpCaseInfo.nSize = dpNCoveredSize;
        dpCaseInfo.usedCoreNum = aicNum;
        dpCaseInfo.outTypeSize = cDtypeBytes;
        if (!EvaluateAicTime(dpCaseInfo, inputInfo, compileInfo, res.dpAicCost)) {
            return false;
        }

        int64_t skUsedCoreNum = std::min(tailMNTileNum * static_cast<int64_t>(kCnt), static_cast<int64_t>(aicNum));
        int64_t skNTileNum = MathUtil::CeilDivision(tailMNTileNum, static_cast<int64_t>(mCnt));
        uint64_t skNCoveredSize = static_cast<uint64_t>(skNTileNum) * caseInfo.baseN;
        if (skNCoveredSize > caseInfo.nSize) {
            skNCoveredSize = caseInfo.nSize;
        }

        CaseInfo skCaseInfo = caseInfo;
        skCaseInfo.nSize = skNCoveredSize;
        skCaseInfo.kSize = skSingleCoreK;
        skCaseInfo.usedCoreNum = static_cast<uint64_t>(skUsedCoreNum);
        skCaseInfo.outTypeSize = DATA_SIZE_FP32;
        if (!EvaluateAicTime(skCaseInfo, inputInfo, compileInfo, res.skAicCost)) {
            return false;
        }

        res.aicCost = res.dpAicCost.totalTime + res.skAicCost.totalTime;
    } else {
        // pure SK
        uint64_t skUsedCoreNum = std::min(mnCnt * kCnt, aicNum);
        CaseInfo skCaseInfo = caseInfo;
        skCaseInfo.kSize = skSingleCoreK;
        skCaseInfo.usedCoreNum = skUsedCoreNum;
        skCaseInfo.outTypeSize = DATA_SIZE_FP32;
        if (!EvaluateAicTime(skCaseInfo, inputInfo, compileInfo, res.skAicCost)) {
            return false;
        }

        res.dpAicCost = {};
        res.aicCost = res.skAicCost.totalTime;
    }

    // tailMnCnt: tiles that produce workspace partial sums (need cross-K reduce)
    uint64_t tailMnCnt = mnCnt % aicNum;
    if (tailMnCnt == 0UL) {
        tailMnCnt = mnCnt;
    }

    // 2. vectorHeadCost
    res.vectorHeadCost = VECTOR_HEAD_COST_US;
    EstimateStreamkAivTime(caseInfo, inputInfo, compileInfo, kCnt, res);

    // 如果有DP时，SK的aiv部分耗时会被DP 掩盖
    if (res.aivTotalTime <= res.dpAicCost.totalTime) {
        res.totalTime = res.aicCost;
    } else {
        res.totalTime = res.aicCost + res.aivTotalTime;
    }

    return true;
}

} // namespace optiling
