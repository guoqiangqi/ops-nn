/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_tiling_util.cpp
 * \brief
 */
#include "quant_batch_matmul_v3_tiling_util.h"

#include <algorithm>
#include <new>
#include "error_util.h"
#include "platform/platform_infos_def.h"
#include "quant_batch_matmul_v3_checker.h"
#include "quant_batch_matmul_v3_checker_for_mmads8s4.h"
#include "quant_batch_matmul_v3_checker_arch_9201.h"
#include "op_common/op_host/util/op_const_def.h"

namespace optiling {
namespace {
// Minimum HBM bandwidth of DAV_3510 series, in TB/s.
constexpr double HBM_BW = 1.4;
// Minimum L2 bandwidth of DAV_3510 series, in TB/s.
constexpr double L2_BW = 5.2;
// MXFP4 Cube throughput of 32-core DAV_3510 series, in TFLOPS.
constexpr double MXFP4_CUBE_THROUGHPUT = 1728.0;
// MXFP8 Cube throughput of 32-core DAV_3510 series, in TFLOPS.
constexpr double MXFP8_CUBE_THROUGHPUT = 864.0;
constexpr double MMAD_OPS_PER_DOT = 2.0;
constexpr uint64_t MMAD_BLOCK_SIZE = 256UL;
constexpr uint64_t MX_SCALE_GROUP_SIZE = 32UL;
// 带宽换算系数：TB/s × 1e6 = B/us。
constexpr double SECONDS_TO_US = 1e6;
constexpr uint64_t L2_CACHE_SIZE = 128UL * 1024UL * 1024UL;
constexpr uint64_t L2_CACHE_THRESHOLD_PERCENT = 80UL;
constexpr uint64_t PERCENT_BASE = 100UL;
constexpr uint64_t L2_CACHE_THRESHOLD_SIZE = L2_CACHE_SIZE * L2_CACHE_THRESHOLD_PERCENT / PERCENT_BASE;
constexpr uint64_t MXFP8_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE = 128UL;
constexpr uint64_t MXFP4_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE = 256UL;
// DAV_9201/9202 L0C DB 准入模型的保守初值，可依据 profiler 标定：
// 显式 L0 tile 拆分后额外 L1→L0 搬运的等效每核带宽（TB/s）。
constexpr double DB_EXTRA_MTE1_BW_PER_CORE_TBPS = 4.0;
// fixpipe 与 MMAD 的实际重叠效率，用于估算 DB 能掩盖的 copyOut 时间。
constexpr double DB_FIXPIPE_OVERLAP_EFFICIENCY = 0.5;
// DB 至少要比 ASW 多省出的时间（us），避免噪声或微小收益导致模板抖动。
constexpr double DB_MIN_GAIN_US = 0.02;
// 每个额外 L0 迭代（MMAD/同步 flag/fixpipe 调用）的固定开销（us）。
constexpr double DB_EXTRA_L0_ITER_US = 0.00005;
// 9201 split 场景 stepK>2 时，每个 stepK 的发射队列惩罚（us）。
constexpr double DB_STEPK_PENALTY_US = 0.5;
// fixpipe 时间占可重叠计算富余（compute - read）的下限：低于该比例时 DB 可重叠的
// 输出时间相对固定/拆分开销太小（9201 profiler 实测分界，详见准入函数）。
constexpr double DB_MIN_FIXPIPE_TO_SLACK_RATIO = 0.091;

template <typename Checker>
bool CheckDtypeWithChecker(gert::TilingContext* context, const QuantBatchMatmulInfo& inputParams)
{
    auto* qmmV3Checker = new (std::nothrow) Checker(context, inputParams);
    OP_TILING_CHECK(qmmV3Checker == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams.opName, "Failed to instantiate qmmV3Checker."), return false);
    bool res = qmmV3Checker->CheckDtype();
    delete qmmV3Checker;
    return res;
}

template <typename Checker>
bool CheckShapeWithChecker(gert::TilingContext* context, const QuantBatchMatmulInfo& inputParams,
                           const std::vector<gert::Shape*>& mandatoryShape, const gert::StorageShape* biasShape,
                           const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN)
{
    auto* qmmV3Checker = new (std::nothrow) Checker(context, inputParams);
    OP_TILING_CHECK(qmmV3Checker == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams.opName, "Failed to instantiate qmmV3Checker."), return false);
    bool res = qmmV3Checker->CheckShape(mandatoryShape, biasShape, pertokenShape, dimValueOfMKN);
    delete qmmV3Checker;
    return res;
}
bool IsMxCubeBound(const QuantBatchMatmulInfo& inputParams)
{
    const uint64_t m = inputParams.mSize;
    const uint64_t n = inputParams.nSize;
    const uint64_t k = inputParams.kSize;
    const bool isMxfp4Input = inputParams.aDtype == ge::DT_FLOAT4_E2M1;
    const double cubeThroughput = isMxfp4Input ? MXFP4_CUBE_THROUGHPUT : MXFP8_CUBE_THROUGHPUT;
    const uint64_t aInputCost = m * k;
    const uint64_t bInputCost = n * k;
    const uint64_t aScaleCost = ops::CeilDiv(aInputCost, MX_SCALE_GROUP_SIZE);
    const uint64_t bScaleCost = ops::CeilDiv(bInputCost, MX_SCALE_GROUP_SIZE);
    const uint64_t copyOutBytes = GetSizeWithDataType(m * n, inputParams.cDtype);
    const uint64_t hbmBytes = GetSizeWithDataType(aInputCost, inputParams.aDtype) +
                              GetSizeWithDataType(aScaleCost, inputParams.perTokenScaleDtype) +
                              GetSizeWithDataType(bInputCost, inputParams.bDtype) +
                              GetSizeWithDataType(bScaleCost, inputParams.scaleDtype);
    const uint64_t aL2Cost = m * k * (ops::CeilDiv(n, MMAD_BLOCK_SIZE) - 1UL);
    const uint64_t bL2Cost = n * k * (ops::CeilDiv(m, MMAD_BLOCK_SIZE) - 1UL);
    const uint64_t l2Bytes = GetSizeWithDataType(aL2Cost, inputParams.aDtype) +
                             GetSizeWithDataType(ops::CeilDiv(aL2Cost, MX_SCALE_GROUP_SIZE),
                                                 inputParams.perTokenScaleDtype) +
                             GetSizeWithDataType(bL2Cost, inputParams.bDtype) +
                             GetSizeWithDataType(ops::CeilDiv(bL2Cost, MX_SCALE_GROUP_SIZE), inputParams.scaleDtype);
    const uint64_t l2Footprint = hbmBytes + copyOutBytes;
    const double copyOutBandwidth = l2Footprint < L2_CACHE_THRESHOLD_SIZE ? L2_BW : HBM_BW;
    const double transferCost = static_cast<double>(hbmBytes) / HBM_BW + static_cast<double>(l2Bytes) / L2_BW +
                                static_cast<double>(copyOutBytes) / copyOutBandwidth;
    const double computeCost = MMAD_OPS_PER_DOT * static_cast<double>(m) * static_cast<double>(n) *
                               static_cast<double>(k) / cubeThroughput;
    return computeCost > transferCost;
}

struct MxCostModel {
    double hbmUs = 0.0;
    double l2Us = 0.0;
    double copyOutUs = 0.0;
    double computeUs = 0.0;
    bool valid = false;
};

// 与 IsMxCubeBound 同口径的耗时拆解，供 cube-bound 判定和 L0C DB 准入共用。
MxCostModel BuildMxCostModel(const QuantBatchMatmulInfo& inputParams, const SocSpecifyParams& socParams,
                             uint32_t aicNum)
{
    MxCostModel cost;
    if (!HasPerGroupScale(inputParams) || aicNum == 0U || socParams.hbmBw <= 0.0 || socParams.l2Bw <= 0.0 ||
        socParams.freq <= 0.0) {
        return cost;
    }
    const uint64_t m = inputParams.mSize;
    const uint64_t n = inputParams.nSize;
    const uint64_t k = inputParams.kSize;
    // MX 每 32 K 元素一组 scale，hif4 每 64 K 元素一组 scale。
    const uint64_t scaleGroupSize = GetScaleGroupSize(inputParams.scaleDtype);
    const uint64_t aInputCost = m * k;
    const uint64_t bInputCost = n * k;
    const uint64_t aScaleCost = ops::CeilDiv(aInputCost, scaleGroupSize);
    const uint64_t bScaleCost = ops::CeilDiv(bInputCost, scaleGroupSize);
    const uint64_t copyOutBytes = GetSizeWithDataType(m * n, inputParams.cDtype);
    const uint64_t hbmBytes = GetSizeWithDataType(aInputCost, inputParams.aDtype) +
                              GetSizeWithDataType(aScaleCost, inputParams.perTokenScaleDtype) +
                              GetSizeWithDataType(bInputCost, inputParams.bDtype) +
                              GetSizeWithDataType(bScaleCost, inputParams.scaleDtype);
    const uint64_t aL2Cost = m * k * (ops::CeilDiv(n, MMAD_BLOCK_SIZE) - 1UL);
    const uint64_t bL2Cost = n * k * (ops::CeilDiv(m, MMAD_BLOCK_SIZE) - 1UL);
    const uint64_t l2Bytes = GetSizeWithDataType(aL2Cost, inputParams.aDtype) +
                             GetSizeWithDataType(ops::CeilDiv(aL2Cost, scaleGroupSize),
                                                 inputParams.perTokenScaleDtype) +
                             GetSizeWithDataType(bL2Cost, inputParams.bDtype) +
                             GetSizeWithDataType(ops::CeilDiv(bL2Cost, scaleGroupSize), inputParams.scaleDtype);
    const uint64_t l2Footprint = hbmBytes + copyOutBytes;
    const double copyOutBandwidth = l2Footprint < L2_CACHE_THRESHOLD_SIZE ? socParams.l2Bw : socParams.hbmBw;
    // MTE2 访存耗时（us）：带宽 TB/s × SECONDS_TO_US → B/us。
    cost.hbmUs = static_cast<double>(hbmBytes) / (socParams.hbmBw * SECONDS_TO_US);
    cost.l2Us = static_cast<double>(l2Bytes) / (socParams.l2Bw * SECONDS_TO_US);
    cost.copyOutUs = static_cast<double>(copyOutBytes) / (copyOutBandwidth * SECONDS_TO_US);

    // MMAD 计算耗时（us）：整片分片次数 / 整片频率（freqMHz × aicNum）。
    const uint64_t mFracM = ops::CeilDiv(m, socParams.mmadFracM);
    const uint64_t nFracN = ops::CeilDiv(n, socParams.mmadFracN);
    const uint64_t kFracK = ops::CeilDiv(GetSizeWithDataType(k, inputParams.aDtype), socParams.mmadFracK);
    const double freqMhz = static_cast<double>(socParams.freq) * static_cast<double>(GHZ_TO_MHZ);
    cost.computeUs = static_cast<double>(mFracM * nFracN * kFracK) / (freqMhz * static_cast<double>(aicNum));
    cost.valid = true;
    return cost;
}

// 9201 用 compileInfo.socSpec 的真实平台规格动态判定 cube bound（静态常量按 950 校准，在 9201 上会失真），
// 与 EstimateMte2Time/EstimateMmadTime 同口径。
bool IsMxCubeBound(const QuantBatchMatmulInfo& inputParams, const SocSpecifyParams& socParams, uint32_t aicNum)
{
    const MxCostModel cost = BuildMxCostModel(inputParams, socParams, aicNum);
    return cost.valid && cost.computeUs > cost.hbmUs + cost.l2Us + cost.copyOutUs;
}

// 平台规格默认值（平台信息缺失时回退）：v120/950 相近量级。
constexpr uint64_t LB_DEFAULT_FREQ_MHZ = 1650UL;
constexpr uint64_t LB_DEFAULT_DDR_RATE = 31UL;
constexpr uint64_t LB_DEFAULT_L2_RATE = 100UL;
constexpr uint64_t LB_DEFAULT_CORE_CNT = 32UL;
constexpr uint64_t LB_KB_SIZE = 1024UL;

// 平台规格字符串转数值，非法/负值/未完全解析时回退默认值。
int64_t LbStrToIntWithDefault(const std::string& str, int64_t defaultValue)
{
    if (str.empty()) {
        return defaultValue;
    }
    try {
        size_t pos = 0;
        long long parsed = std::stoll(str, &pos, 10); // 10: 十进制
        if (pos != str.size() || parsed < 0) {
            return defaultValue;
        }
        return static_cast<int64_t>(parsed);
    } catch (const std::exception&) {
        return defaultValue;
    }
}

// 平台规格字符串转正数值：在 LbStrToIntWithDefault 基础上，解析结果为 0 同样视为非法并回退默认值，
// 保证解析出的 hbmBw/l2Bw 恒大于 0。
int64_t LbStrToPositiveIntWithDefault(const std::string& str, int64_t defaultValue)
{
    int64_t parsed = LbStrToIntWithDefault(str, defaultValue);
    return parsed > 0 ? parsed : defaultValue;
}

} // namespace

void FillSocSpecifyParamsFromPlatform(fe::PlatFormInfos* platformInfo, SocSpecifyParams& outInfo)
{
    if (platformInfo == nullptr) {
        return;
    }
    std::string coreCntStr = std::to_string(LB_DEFAULT_CORE_CNT);
    std::string ddrRateStr = std::to_string(LB_DEFAULT_DDR_RATE);
    std::string l2RateStr = std::to_string(LB_DEFAULT_L2_RATE);
    std::string freqStr = std::to_string(LB_DEFAULT_FREQ_MHZ);

    (void)platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    (void)platformInfo->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);

    outInfo.freq = static_cast<double>(LbStrToPositiveIntWithDefault(freqStr, LB_DEFAULT_FREQ_MHZ)) /
                   static_cast<double>(GHZ_TO_MHZ);
    // 解析结果（含字符串 "0"）为 0 时统一回退默认规格，保证 hbmBw/l2Bw 恒大于 0。
    int64_t coreCnt = LbStrToPositiveIntWithDefault(coreCntStr, LB_DEFAULT_CORE_CNT);
    int64_t ddrRate = LbStrToPositiveIntWithDefault(ddrRateStr, LB_DEFAULT_DDR_RATE);
    int64_t l2Rate = LbStrToPositiveIntWithDefault(l2RateStr, LB_DEFAULT_L2_RATE);
    outInfo.hbmBw = outInfo.freq * static_cast<double>(coreCnt) * static_cast<double>(ddrRate) / LB_KB_SIZE;
    outInfo.l2Bw = outInfo.freq * static_cast<double>(coreCnt) * static_cast<double>(l2Rate) / LB_KB_SIZE;
}

bool GetSocSpecAdjustBalanceInfo(const QuantBatchMatmulInfo& inputParams,
                                 const QuantBatchMatmulV3CompileInfo& compileInfo, SocSpecifyParams& outInfo)
{
    // socSpec 未被 TilingParse/InitCompileInfo 填充时保守返回 false，等价旧版拿不到 platformInfo 的行为。
    if (compileInfo.socSpec.freq <= 0.0 || compileInfo.socSpec.hbmBw <= 0.0 || compileInfo.socSpec.l2Bw <= 0.0) {
        return false;
    }
    outInfo = compileInfo.socSpec;
    // 9202 对 hif4 逐组量化与 mxfp4 输入的 mmad N 方向碎片翻倍修正。
    if (compileInfo.npuArch == NpuArch::DAV_9202 &&
        (inputParams.isHif4PerGroup || (inputParams.isMxPerGroup && inputParams.aDtype == ge::DT_FLOAT4_E2M1))) {
        outInfo.mmadFracN *= 2UL;
    }
    outInfo.CalSingleCoreComputePower(inputParams.aDtype);
    return true;
}

// explicit plan 只缩小 L0 tile，BlockScheduler 仍按 baseM/baseN 迭代，因此 L2/HBM 流量与 ASW 相同。
// DB 的收益上限是 fixpipe 与下一块 MMAD 的重叠；代价是 L0 tile 拆分后 A/B 在 L1→L0 上按拆分数重搬、
// L0 迭代/同步/flipipe 调用次数增加，以及 9201 split 场景 stepK>2 的发射队列压力。
// 只有收益大于这些额外开销时才准入 explicit plan + dbL0C=2。
bool ShouldUseMxL0CExplicitPlan(const QuantBatchMatmulInfo& inputParams,
                                const QuantBatchMatmulV3CompileInfo& compileInfo,
                                uint64_t baseM, uint64_t baseN, uint64_t baseK,
                                uint64_t l0M, uint64_t l0N, uint64_t l0K, uint64_t stepK)
{
    // 仅 DAV_9201/DAV_9202 使用该准入模型，DAV_3510 保持原有 tiling 行为。
    if (compileInfo.npuArch != Ops::Base::DAV_9201 && compileInfo.npuArch != Ops::Base::DAV_9202) {
        return true;
    }
    if (baseM == 0UL || baseN == 0UL || baseK == 0UL || l0M == 0UL || l0N == 0UL || l0K == 0UL ||
        l0M > baseM || l0N > baseN || baseM % l0M != 0UL || baseN % l0N != 0UL) {
        return false;
    }

    SocSpecifyParams socParams;
    if (!GetSocSpecAdjustBalanceInfo(inputParams, compileInfo, socParams)) {
        return false;
    }
    const MxCostModel cost = BuildMxCostModel(inputParams, socParams, compileInfo.aicNum);
    if (!cost.valid) {
        return false;
    }

    // L0C DB 只能把 fixpipe 掩盖在计算富余里；没有计算富余时 DB 无法带来收益。
    const double readUs = cost.hbmUs + cost.l2Us;
    const double slackUs = cost.computeUs - readUs;
    if (slackUs <= 0.0) {
        return false;
    }
    // fixpipe 占可重叠计算富余的比例过低时，DB 能掩盖的输出时间相对固定/拆分开销太小。
    // 用 compute 作分母时 M=5404/5136,N=4608 与 M=7836,N=4096 的比值几乎相同（3.508% vs 3.509%），
    // 无法只用单一阈值区分；改用 compute - read 作分母可按实测把两者分开。
    if (cost.copyOutUs < DB_MIN_FIXPIPE_TO_SLACK_RATIO * slackUs) {
        return false;
    }
    const double benefitUs = DB_FIXPIPE_OVERLAP_EFFICIENCY * std::min(cost.copyOutUs, slackUs);

    const uint64_t splitM = baseM / l0M;
    const uint64_t splitN = baseN / l0N;
    if (splitM == 1UL && splitN == 1UL) {
        return benefitUs > DB_MIN_GAIN_US;
    }

    const uint64_t m = inputParams.mSize;
    const uint64_t n = inputParams.nSize;
    const uint64_t k = inputParams.kSize;
    const uint64_t batchCnt = inputParams.batchC == 0UL ? 1UL : inputParams.batchC;
    const uint64_t blockCnt = batchCnt * ops::CeilDiv(m, baseM) * ops::CeilDiv(n, baseN);
    const uint64_t scaleGroupSize = GetScaleGroupSize(inputParams.scaleDtype);
    const double scaleK = static_cast<double>(ops::CeilDiv(k, scaleGroupSize));
    const double extraABytes = static_cast<double>(blockCnt * (splitN - 1UL)) * static_cast<double>(baseM) *
                               static_cast<double>(k) * GetDtypeBytes(inputParams.aDtype);
    const double extraBBytes = static_cast<double>(blockCnt * (splitM - 1UL)) * static_cast<double>(baseN) *
                               static_cast<double>(k) * GetDtypeBytes(inputParams.bDtype);
    const double extraScaleBytes =
        static_cast<double>(blockCnt * (splitN - 1UL)) * static_cast<double>(baseM) * scaleK *
            GetDtypeBytes(inputParams.perTokenScaleDtype) +
        static_cast<double>(blockCnt * (splitM - 1UL)) * static_cast<double>(baseN) * scaleK *
            GetDtypeBytes(inputParams.scaleDtype);
    const double extraMte1Us = (extraABytes + extraBBytes + extraScaleBytes) /
                               (DB_EXTRA_MTE1_BW_PER_CORE_TBPS * static_cast<double>(compileInfo.aicNum) *
                                SECONDS_TO_US);

    const uint64_t l0KIter = ops::CeilDiv(k, l0K);
    const uint64_t baseKIter = ops::CeilDiv(k, baseK);
    const double extraL0IterCnt = static_cast<double>(blockCnt) *
                                  (static_cast<double>(splitM * splitN) * static_cast<double>(l0KIter) -
                                   static_cast<double>(baseKIter));
    const double extraL0IterUs = std::max(0.0, extraL0IterCnt) * DB_EXTRA_L0_ITER_US;

    // 9201 split 场景下 stepK 超过 2 时，scalar/MTE1 发射队列压力会放大。
    const double stepKPenaltyUs =
        (compileInfo.npuArch == Ops::Base::DAV_9201 && stepK > 2UL && splitM * splitN > 1UL) ?
            static_cast<double>(stepK - 2UL) * DB_STEPK_PENALTY_US : 0.0;

    const double extraCostUs = extraMte1Us + extraL0IterUs + stepKPenaltyUs + DB_MIN_GAIN_US;
    return benefitUs > extraCostUs;
}

MxL0CPingpongEligibility GetMxL0CPingpongEligibility(const QuantBatchMatmulInfo& inputParams,
                                                     const QuantBatchMatmulV3CompileInfo& compileInfo,
                                                     bool tensorApiEnabled, uint64_t totalWinCnt)
{
    const NpuArch npuArch = compileInfo.npuArch;
    // MX L0C ping-pong 模板在 DAV_3510/DAV_9201 生效。
    if ((npuArch != Ops::Base::DAV_3510 && npuArch != Ops::Base::DAV_9201) || !tensorApiEnabled ||
        !IsMxBasicApiCapable(inputParams)) {
        return {};
    }

    // 9201 上 mxfp4（A/B 均 4bit）在 ping-pong 模板下性能未达预期，暂回退常规 blaze 模板；
    // 3510 上该组合保持 shape 级判定不受影响。
    if (npuArch == Ops::Base::DAV_9201 &&
        ((inputParams.aDtype == ge::DT_FLOAT4_E2M1 && inputParams.bDtype == ge::DT_FLOAT4_E2M1) ||
         (inputParams.aDtype == ge::DT_HIFLOAT4 && inputParams.bDtype == ge::DT_HIFLOAT4))) {
        return {};
    }

    // 9201 仅 mxfp8 + cube bound + 每核多轮的完整条件集才走入 l0cDB，各门槛对 explicitPlan
    // 与 legacyTail 同步生效；3510 保持 master 行为（门槛仅关闭 legacy 尾）。
    const bool isDav9201 = npuArch == Ops::Base::DAV_9201;

    // The legacy tail path has additional gates and also controls the original scale window adjustment.
    if (inputParams.scaleDtype != ge::DT_FLOAT8_E8M0 ||
        (inputParams.cDtype != ge::DT_FLOAT16 && inputParams.cDtype != ge::DT_BF16)) {
        return {!isDav9201, false};
    }
    const uint64_t aInnerAxis = inputParams.transA ? inputParams.mSize : inputParams.kSize;
    const uint64_t bInnerAxis = inputParams.transB ? inputParams.kSize : inputParams.nSize;
    const uint64_t innerAxisAlignSize = inputParams.aDtype == ge::DT_FLOAT4_E2M1 ?
                                            MXFP4_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE :
                                            MXFP8_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE;
    const bool isInnerAxisAligned = GetSizeWithDataType(aInnerAxis, inputParams.aDtype) % innerAxisAlignSize == 0UL &&
                                    GetSizeWithDataType(bInnerAxis, inputParams.bDtype) % innerAxisAlignSize == 0UL;
    if (!isInnerAxisAligned) {
        // 9201 内轴不对齐不走入；3510 的 SelectMxL0TilePlan 内部另有对齐判定。
        return {!isDav9201, false};
    }
    // 3510 沿用静态估算；9201 用 compileInfo.socSpec 的真实平台规格动态判定 cube bound，
    // socSpec 未填充时保守不进。
    if (isDav9201) {
        // 9201 仅每核多轮（totalWinCnt > 1）的用例走入 L0C ping-pong：单轮时 L0C 双缓冲
        // 无下一轮计算可流水掩盖，只剩半幅 L0C 与 stepK 收敛的代价，回退常规 blaze 模板；
        // totalWinCnt == 0 表示调用方无窗口信息，跳过轮数判定。
        if (totalWinCnt == 1UL) {
            return {false, false};
        }
        SocSpecifyParams socParams;
        if (!GetSocSpecAdjustBalanceInfo(inputParams, compileInfo, socParams)) {
            return {false, false};
        }
        const bool isCubeBound = IsMxCubeBound(inputParams, socParams, compileInfo.aicNum);
        return {isCubeBound, isCubeBound};
    }
    return {true, IsMxCubeBound(inputParams)};
}

void QuantBatchMatMulV3TilingUtil::SetBasicTilingData(const QuantBatchMatmulInfo& inputParams,
                                                      const BasicRunInfoTiling& basicTiling,
                                                      DequantBmm::QuantBatchMatmulV3TilingDataParams& tilingData)
{
    SetCommonTilingData(inputParams, tilingData);
    tilingData.params.ubCalcN = basicTiling.ubCalcN;
    tilingData.params.ubCalcM = basicTiling.ubCalcM;
    tilingData.params.isPerTensor = static_cast<uint32_t>(inputParams.isPerTensor);
    tilingData.params.isPertoken = static_cast<uint32_t>(inputParams.isPertoken);
    tilingData.params.isDoubleScale = static_cast<uint32_t>(inputParams.isDoubleScale);
}

void QuantBatchMatMulV3TilingUtil::SetBasicLibApiTiling(const QuantBatchMatmulInfo& inputParams,
                                                        const BasicRunInfoTiling& basicTiling,
                                                        DequantBmm::QuantBatchMatmulV3TilingDataParams& tilingData)
{
    tilingData.matmulTiling.M = inputParams.mSize;
    tilingData.matmulTiling.N = inputParams.nSize;
    tilingData.matmulTiling.Ka = inputParams.kSize;
    tilingData.matmulTiling.Kb = inputParams.kSize;
    tilingData.matmulTiling.usedCoreNum = basicTiling.usedCoreNum;
    tilingData.matmulTiling.singleCoreM = basicTiling.singleCoreM;
    tilingData.matmulTiling.singleCoreN = basicTiling.singleCoreN;
    tilingData.matmulTiling.singleCoreK = basicTiling.singleCoreK;
    tilingData.matmulTiling.baseM = basicTiling.baseM;
    tilingData.matmulTiling.baseN = basicTiling.baseN;
    tilingData.matmulTiling.baseK = basicTiling.baseK;
    tilingData.matmulTiling.depthA1 = basicTiling.depthA1;
    tilingData.matmulTiling.depthB1 = basicTiling.depthB1;
    tilingData.matmulTiling.stepM = basicTiling.stepM;
    tilingData.matmulTiling.stepN = basicTiling.stepN;
    tilingData.matmulTiling.stepKa = basicTiling.stepKa;
    tilingData.matmulTiling.stepKb = basicTiling.stepKb;
    tilingData.matmulTiling.isBias = inputParams.hasBias ? 1 : 0;
    tilingData.matmulTiling.iterateOrder = basicTiling.iterateOrder;
    tilingData.matmulTiling.dbL0A = 2; // Double buffer flag: 1 disables DB, 2 enables DB.
    tilingData.matmulTiling.dbL0B = 2; // Double buffer flag: 1 disables DB, 2 enables DB.
    tilingData.matmulTiling.dbL0C = basicTiling.dbL0c;
}

bool QuantBatchMatMulV3TilingUtil::CheckDtype(gert::TilingContext* context, const QuantBatchMatmulInfo& inputParams,
                                              const QuantBatchMatmulV3CompileInfo& compileInfo)
{
    switch (compileInfo.npuArch) {
        case Ops::Base::DAV_3510:
            return CheckDtypeWithChecker<QuantBatchMatmulV3Checker>(context, inputParams);
        case Ops::Base::DAV_9201:
        case Ops::Base::DAV_9202:
            return CheckDtypeWithChecker<QuantBatchMatmulV3CheckerArch9201>(context, inputParams);
        case NpuArch::DAV_RESV:
            return CheckDtypeWithChecker<QuantBatchMatmulV3Checker4MmadS8S4>(context, inputParams);
        default:
            CUBE_INNER_ERR_REPORT(inputParams.opName,
                                  "Failed to find CheckDtype function for current NPU architecture.");
            return false;
    }
}

bool QuantBatchMatMulV3TilingUtil::CheckShape(gert::TilingContext* context, const QuantBatchMatmulInfo& inputParams,
                                              const QuantBatchMatmulV3CompileInfo& compileInfo,
                                              const std::vector<gert::Shape*>& mandatoryShape,
                                              const gert::StorageShape* biasShape,
                                              const gert::StorageShape* pertokenShape,
                                              const std::vector<int64_t>& dimValueOfMKN)
{
    switch (compileInfo.npuArch) {
        case Ops::Base::DAV_3510:
            return CheckShapeWithChecker<QuantBatchMatmulV3Checker>(context, inputParams, mandatoryShape, biasShape,
                                                                    pertokenShape, dimValueOfMKN);
        case Ops::Base::DAV_9201:
        case Ops::Base::DAV_9202:
            return CheckShapeWithChecker<QuantBatchMatmulV3CheckerArch9201>(context, inputParams, mandatoryShape,
                                                                            biasShape, pertokenShape, dimValueOfMKN);
        case NpuArch::DAV_RESV:
            return CheckShapeWithChecker<QuantBatchMatmulV3Checker4MmadS8S4>(context, inputParams, mandatoryShape,
                                                                             biasShape, pertokenShape, dimValueOfMKN);
        default:
            CUBE_INNER_ERR_REPORT(inputParams.opName,
                                  "Failed to find CheckShape function for current NPU architecture.");
            return false;
    }
}

} // namespace optiling
