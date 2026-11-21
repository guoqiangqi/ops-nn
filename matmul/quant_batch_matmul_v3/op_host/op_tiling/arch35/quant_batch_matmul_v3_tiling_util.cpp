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
// MXFP4 Cube throughput of 32-core DAV_3510 series, in TFLOPS.
constexpr double MXFP4_CUBE_THROUGHPUT = 1728.0;
// MXFP8 Cube throughput of 32-core DAV_3510 series, in TFLOPS.
constexpr double MXFP8_CUBE_THROUGHPUT = 864.0;
constexpr double MMAD_OPS_PER_DOT = 2.0;
constexpr uint64_t MMAD_BLOCK_SIZE = 256UL;
// 带宽换算系数：TB/s × 1e6 = B/us。
constexpr double SECONDS_TO_US = 1e6;
constexpr uint64_t L2_CACHE_SIZE = 128UL * 1024UL * 1024UL;
constexpr uint64_t L2_CACHE_THRESHOLD_PERCENT = 80UL;
constexpr uint64_t PERCENT_BASE = 100UL;
constexpr uint64_t L2_CACHE_THRESHOLD_SIZE = L2_CACHE_SIZE * L2_CACHE_THRESHOLD_PERCENT / PERCENT_BASE;
constexpr uint64_t MXFP8_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE = 128UL;
constexpr uint64_t MXFP4_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE = 256UL;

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
    const uint64_t aScaleCost = ops::CeilDiv(aInputCost, qmmv3_tiling_const::MX_GROUP_SIZE);
    const uint64_t bScaleCost = ops::CeilDiv(bInputCost, qmmv3_tiling_const::MX_GROUP_SIZE);
    const uint64_t copyOutBytes = GetSizeWithDataType(m * n, inputParams.cDtype);
    const uint64_t hbmBytes = GetSizeWithDataType(aInputCost, inputParams.aDtype) +
                              GetSizeWithDataType(aScaleCost, inputParams.perTokenScaleDtype) +
                              GetSizeWithDataType(bInputCost, inputParams.bDtype) +
                              GetSizeWithDataType(bScaleCost, inputParams.scaleDtype);
    const uint64_t aL2Cost = m * k * (ops::CeilDiv(n, MMAD_BLOCK_SIZE) - 1UL);
    const uint64_t bL2Cost = n * k * (ops::CeilDiv(m, MMAD_BLOCK_SIZE) - 1UL);
    const uint64_t l2Bytes = GetSizeWithDataType(aL2Cost, inputParams.aDtype) +
                             GetSizeWithDataType(ops::CeilDiv(aL2Cost, qmmv3_tiling_const::MX_GROUP_SIZE),
                                                 inputParams.perTokenScaleDtype) +
                             GetSizeWithDataType(bL2Cost, inputParams.bDtype) +
                             GetSizeWithDataType(ops::CeilDiv(bL2Cost, qmmv3_tiling_const::MX_GROUP_SIZE),
                                                 inputParams.scaleDtype);
    const uint64_t l2Footprint = hbmBytes + copyOutBytes;
    const double copyOutBandwidth = l2Footprint < L2_CACHE_THRESHOLD_SIZE ?
                                        qmmv3_tiling_const::DAV_3510_MAX_L2_BW_TBPS :
                                        HBM_BW;
    const double transferCost = static_cast<double>(hbmBytes) / HBM_BW +
                                static_cast<double>(l2Bytes) / qmmv3_tiling_const::DAV_3510_MAX_L2_BW_TBPS +
                                static_cast<double>(copyOutBytes) / copyOutBandwidth;
    const double computeCost = MMAD_OPS_PER_DOT * static_cast<double>(m) * static_cast<double>(n) *
                               static_cast<double>(k) / cubeThroughput;
    return computeCost > transferCost;
}

// 9201 用 compileInfo.socSpec 的真实平台规格动态判定 cube bound（静态常量按 950 校准，在 9201 上会失真），
// 与 EstimateMte2Time/EstimateMmadTime 同口径。
bool IsMxCubeBound(const QuantBatchMatmulInfo& inputParams, const SocSpecifyParams& socParams, uint32_t aicNum)
{
    const uint64_t m = inputParams.mSize;
    const uint64_t n = inputParams.nSize;
    const uint64_t k = inputParams.kSize;
    if (!HasPerGroupScale(inputParams) || aicNum == 0U) {
        return false;
    }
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
    const double transferCost = static_cast<double>(hbmBytes) / (socParams.hbmBw * SECONDS_TO_US) +
                                static_cast<double>(l2Bytes) / (socParams.l2Bw * SECONDS_TO_US) +
                                static_cast<double>(copyOutBytes) / (copyOutBandwidth * SECONDS_TO_US);

    // MMAD 计算耗时（us）：整片分片次数 / 整片频率（freqMHz × aicNum）。
    const uint64_t mFracM = ops::CeilDiv(m, socParams.mmadFracM);
    const uint64_t nFracN = ops::CeilDiv(n, socParams.mmadFracN);
    const uint64_t kFracK = ops::CeilDiv(GetSizeWithDataType(k, inputParams.aDtype), socParams.mmadFracK);
    const double freqMhz = static_cast<double>(socParams.freq) * static_cast<double>(GHZ_TO_MHZ);
    const double computeCost = static_cast<double>(mFracM * nFracN * kFracK) / (freqMhz * static_cast<double>(aicNum));
    return computeCost > transferCost;
}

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

struct SocSpecDefaults {
    uint64_t freqMhz;
    uint64_t coreCnt;
    uint64_t ddrRate;
    uint64_t l2Rate;
};
// DAV_3510 defaults: 1650MHz, 32 AIC, ddr_rate=31, l2_rate=100.
constexpr SocSpecDefaults DAV_3510_SPEC_DEFAULTS{1650UL, 32UL, 31UL, 100UL};
// DAV_9201 defaults: 1800MHz, 64 AIC, ddr_rate=66, l2_rate=113.
// DAV_9202 currently reuses the DAV_9201 defaults until its own spec is available.
constexpr SocSpecDefaults DAV_9201_SPEC_DEFAULTS{1800UL, 64UL, 66UL, 113UL};
constexpr uint64_t SOC_SPEC_BYTES_PER_KB = 1024UL;

constexpr const SocSpecDefaults& GetSocSpecDefaults(NpuArch npuArch)
{
    switch (npuArch) {
        case Ops::Base::DAV_9201:
        case Ops::Base::DAV_9202:
            return DAV_9201_SPEC_DEFAULTS;
        default:
            return DAV_3510_SPEC_DEFAULTS;
    }
}

} // namespace

void FillSocSpecifyParamsFromPlatform(fe::PlatFormInfos* platformInfo, SocSpecifyParams& outInfo, NpuArch npuArch)
{
    const SocSpecDefaults& defaults = GetSocSpecDefaults(npuArch);
    if (platformInfo == nullptr) {
        outInfo.freq = static_cast<double>(defaults.freqMhz) / static_cast<double>(GHZ_TO_MHZ);
        outInfo.hbmBw = outInfo.freq * static_cast<double>(defaults.coreCnt) *
                        static_cast<double>(defaults.ddrRate) / SOC_SPEC_BYTES_PER_KB;
        outInfo.l2Bw = outInfo.freq * static_cast<double>(defaults.coreCnt) *
                       static_cast<double>(defaults.l2Rate) / SOC_SPEC_BYTES_PER_KB;
        return;
    }
    std::string coreCntStr;
    std::string ddrRateStr;
    std::string l2RateStr;
    std::string freqStr;

    (void)platformInfo->GetPlatformRes("SoCInfo", "ai_core_cnt", coreCntStr);
    (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "ddr_rate", ddrRateStr);
    (void)platformInfo->GetPlatformRes("AICoreMemoryRates", "l2_rate", l2RateStr);
    (void)platformInfo->GetPlatformRes("AICoreSpec", "cube_freq", freqStr);

    // A negative sentinel distinguishes missing/invalid fields from valid positive values.
    int64_t freqMhz = LbStrToPositiveIntWithDefault(freqStr, -1);
    int64_t coreCnt = LbStrToPositiveIntWithDefault(coreCntStr, -1);
    int64_t ddrRate = LbStrToPositiveIntWithDefault(ddrRateStr, -1);
    int64_t l2Rate = LbStrToPositiveIntWithDefault(l2RateStr, -1);
    if (freqMhz <= 0) {
        freqMhz = static_cast<int64_t>(defaults.freqMhz);
    }
    if (coreCnt <= 0) {
        coreCnt = static_cast<int64_t>(defaults.coreCnt);
    }
    if (ddrRate <= 0) {
        ddrRate = static_cast<int64_t>(defaults.ddrRate);
    }
    if (l2Rate <= 0) {
        l2Rate = static_cast<int64_t>(defaults.l2Rate);
    }
    outInfo.freq = static_cast<double>(freqMhz) / static_cast<double>(GHZ_TO_MHZ);
    outInfo.hbmBw = outInfo.freq * static_cast<double>(coreCnt) * static_cast<double>(ddrRate) /
                    SOC_SPEC_BYTES_PER_KB;
    outInfo.l2Bw = outInfo.freq * static_cast<double>(coreCnt) * static_cast<double>(l2Rate) /
                   SOC_SPEC_BYTES_PER_KB;
}

double GetPerfHbmBwTbps(NpuArch npuArch, const SocSpecifyParams& socSpec)
{
    if (npuArch == Ops::Base::DAV_9201 || npuArch == Ops::Base::DAV_9202) {
        return socSpec.hbmBw;
    }
    return qmmv3_tiling_const::DAV_3510_MAX_HBM_BW_TBPS;
}

double GetPerfL2BwTbps(NpuArch npuArch, const SocSpecifyParams& socSpec)
{
    if (npuArch == Ops::Base::DAV_9201 || npuArch == Ops::Base::DAV_9202) {
        return socSpec.l2Bw;
    }
    return qmmv3_tiling_const::DAV_3510_MAX_L2_BW_TBPS;
}

MxL0CPingpongEligibility GetMxL0CPingpongEligibility(const QuantBatchMatmulInfo& inputParams, NpuArch npuArch,
                                                     bool tensorApiEnabled)
{
    if (npuArch != Ops::Base::DAV_3510 || !tensorApiEnabled || !IsMxBasicApiCapable(inputParams)) {
        return {};
    }

    // The legacy tail path has additional gates and also controls the original scale window adjustment.
    if (inputParams.scaleDtype != ge::DT_FLOAT8_E8M0 ||
        (inputParams.cDtype != ge::DT_FLOAT16 && inputParams.cDtype != ge::DT_BF16)) {
        return {true, false};
    }
    const uint64_t aInnerAxis = inputParams.transA ? inputParams.mSize : inputParams.kSize;
    const uint64_t bInnerAxis = inputParams.transB ? inputParams.kSize : inputParams.nSize;
    const uint64_t innerAxisAlignSize = inputParams.aDtype == ge::DT_FLOAT4_E2M1 ?
                                            MXFP4_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE :
                                            MXFP8_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE;
    const bool legacyTail = GetSizeWithDataType(aInnerAxis, inputParams.aDtype) % innerAxisAlignSize == 0UL &&
                            GetSizeWithDataType(bInnerAxis, inputParams.bDtype) % innerAxisAlignSize == 0UL &&
                            IsMxCubeBound(inputParams);
    return {true, legacyTail};
}

MxL0CPingpongEligibility GetMxL0CPingpongEligibility(const QuantBatchMatmulInfo& inputParams,
                                                     const QuantBatchMatmulV3CompileInfo& compileInfo,
                                                     bool tensorApiEnabled)
{
    const NpuArch npuArch = compileInfo.npuArch;
    // MX L0C ping-pong 模板在 DAV_3510/DAV_9201 生效。
    if ((npuArch != Ops::Base::DAV_3510 && npuArch != Ops::Base::DAV_9201) || !tensorApiEnabled ||
        !IsMxBasicApiCapable(inputParams)) {
        return {};
    }

    // 9201 上 mxfp4（A/B 均 4bit）在 ping-pong 模板下性能未达预期，暂回退常规 blaze 模板。
    if (npuArch == Ops::Base::DAV_9201 &&
        ((inputParams.aDtype == ge::DT_FLOAT4_E2M1 && inputParams.bDtype == ge::DT_FLOAT4_E2M1) ||
         (inputParams.aDtype == ge::DT_HIFLOAT4 && inputParams.bDtype == ge::DT_HIFLOAT4))) {
        return {};
    }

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
        return {!isDav9201, false};
    }
    if (!isDav9201) {
        return {true, IsMxCubeBound(inputParams)};
    }
    // 9201 用 compileInfo.socSpec 的真实平台规格动态判定 cube bound；socSpec 未填充时保守不进。
    const SocSpecifyParams& socSpec = compileInfo.socSpec;
    if (socSpec.freq <= 0.0 || socSpec.hbmBw <= 0.0 || socSpec.l2Bw <= 0.0 || compileInfo.aicNum == 0U) {
        return {false, false};
    }
    const bool isCubeBound = IsMxCubeBound(inputParams, socSpec, compileInfo.aicNum);
    return {isCubeBound, isCubeBound};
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
