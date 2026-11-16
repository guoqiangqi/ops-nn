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

#include <cstdlib>
#include <cstring>
#include <new>
#include "error_util.h"
#include "quant_batch_matmul_v3_checker.h"
#include "quant_batch_matmul_v3_checker_for_mmads8s4.h"
#include "quant_batch_matmul_v3_checker_arch_9201.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"
#include "op_common/op_host/util/op_const_def.h"

namespace optiling {
namespace {
constexpr double MMAD_OPS_PER_DOT = 2.0;
// 1024: KB to B and 1000: MHz to GHz for the platform rate-based bandwidth formula.
constexpr double KB_SIZE = 1024.0;
constexpr double MHZ_PER_GHZ = 1000.0;
// The switch allows disabling the MX L0C ping-pong template per process without a rebuild.
constexpr const char* MX_L0C_PINGPONG_SWITCH = "QBMM_V3_MX_L0C_PINGPONG";
// The switch falls the performance model back to the per-arch defaults when platform values misbehave.
constexpr const char* PERF_MODEL_SWITCH = "QBMM_V3_PERF_MODEL";
constexpr uint64_t MMAD_BLOCK_SIZE = 256UL;
constexpr uint64_t MX_SCALE_GROUP_SIZE = 32UL;
constexpr uint64_t L2_CACHE_SIZE = 128UL * 1024UL * 1024UL;
constexpr uint64_t L2_CACHE_THRESHOLD_PERCENT = 80UL;
constexpr uint64_t PERCENT_BASE = 100UL;
constexpr uint64_t L2_CACHE_THRESHOLD_SIZE = L2_CACHE_SIZE * L2_CACHE_THRESHOLD_PERCENT / PERCENT_BASE;
constexpr uint64_t MXFP8_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE = 128UL;
constexpr uint64_t MXFP4_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE = 256UL;
// Pre-normalization fixed DAV_3510 constants. They are kept verbatim so the 3510 MX L0C ping-pong
// predicate (and therefore the 3510 tiling) stays identical to the version before the perf model.
constexpr double LEGACY_DAV_3510_HBM_BW_TBPS = 1.4;
constexpr double LEGACY_DAV_3510_L2_BW_TBPS = 5.2;
constexpr double LEGACY_DAV_3510_MXFP8_CUBE_TFLOPS = 864.0;
constexpr double LEGACY_DAV_3510_MXFP4_CUBE_TFLOPS = 1728.0;

struct MxCubeBoundModel {
    double hbmBwTbps;
    double l2BwTbps;
    double cubeTflops;
};

MxCubeBoundModel GetMxCubeBoundModel(NpuArch npuArch, const PerfModelParams& perfModel, bool isMxfp4Input)
{
    if (npuArch == Ops::Base::DAV_3510) {
        // Legacy 32-core DAV_3510 constants, independent of the platform-reported rates.
        return {LEGACY_DAV_3510_HBM_BW_TBPS, LEGACY_DAV_3510_L2_BW_TBPS,
                isMxfp4Input ? LEGACY_DAV_3510_MXFP4_CUBE_TFLOPS : LEGACY_DAV_3510_MXFP8_CUBE_TFLOPS};
    }
    return {perfModel.hbmBwTbps, perfModel.l2BwTbps, GetCubeThroughputTflops(perfModel, isMxfp4Input ? 2UL : 1UL)};
}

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
bool IsMxCubeBound(NpuArch npuArch, const QuantBatchMatmulInfo& inputParams, const PerfModelParams& perfModel)
{
    const uint64_t m = inputParams.mSize;
    const uint64_t n = inputParams.nSize;
    const uint64_t k = inputParams.kSize;
    bool isMxfp4Input = inputParams.isMxPerGroup && inputParams.aDtype == ge::DT_FLOAT4_E2M1 &&
                        inputParams.bDtype == ge::DT_FLOAT4_E2M1;
    bool isMxfp8Input = inputParams.isMxPerGroup &&
                        (inputParams.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams.aDtype == ge::DT_FLOAT8_E5M2) &&
                        (inputParams.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams.bDtype == ge::DT_FLOAT8_E5M2);
    if (!isMxfp4Input && !isMxfp8Input) {
        return false;
    }
    // MXFP4 packs 32 K elements per MMAD cycle, twice the MXFP8 count.
    // DAV_3510 keeps the legacy fixed rates so its tiling is independent of the perf model.
    const MxCubeBoundModel model = GetMxCubeBoundModel(npuArch, perfModel, isMxfp4Input);
    const double cubeThroughput = model.cubeTflops;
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
    const double copyOutBandwidth = l2Footprint < L2_CACHE_THRESHOLD_SIZE ? model.l2BwTbps : model.hbmBwTbps;
    const double transferCost = static_cast<double>(hbmBytes) / model.hbmBwTbps +
                                static_cast<double>(l2Bytes) / model.l2BwTbps +
                                static_cast<double>(copyOutBytes) / copyOutBandwidth;
    const double computeCost = MMAD_OPS_PER_DOT * static_cast<double>(m) * static_cast<double>(n) *
                               static_cast<double>(k) / cubeThroughput;
    return computeCost > transferCost;
}

// 平台规格字符串转非负数值；空串、负数、尾部垃圾、非法或溢出时返回 0，由调用方回退默认值。
int64_t ParsePlatformRate(const std::string& str)
{
    if (str.empty()) {
        return 0;
    }
    try {
        size_t pos = 0;
        long long parsed = std::stoll(str, &pos, 10); // 10: 十进制
        if (pos != str.size() || parsed < 0) {
            return 0;
        }
        return static_cast<int64_t>(parsed);
    } catch (const std::exception&) {
        return 0;
    }
}

void ReadPlatformRate(fe::PlatFormInfos& platformInfo, const char* label, const char* key, int64_t& value)
{
    std::string text;
    if (platformInfo.GetPlatformRes(label, key, text)) {
        value = ParsePlatformRate(text);
    }
}

uint32_t GetCapabilityAivNumPerAic(NpuArch npuArch)
{
    const uint32_t aivNumPerAic = strategy::GetAivNumPerAic(npuArch);
    return aivNumPerAic == 0U ? qmmv3_tiling_const::CORE_RATIO : aivNumPerAic;
}

ArchCapabilities MakeDefaultCapabilities(NpuArch npuArch)
{
    ArchCapabilities capabilities;
    capabilities.aivNumPerAic = GetCapabilityAivNumPerAic(npuArch);
    capabilities.perfModel = GetArchDefaultPerfModel(npuArch, qmmv3_tiling_const::DAV_3510_CORE_NUM);
    return capabilities;
}

ArchCapabilities MakeLoadBalanceCapabilities(NpuArch npuArch)
{
    ArchCapabilities capabilities;
    capabilities.aivNumPerAic = GetCapabilityAivNumPerAic(npuArch);
    capabilities.useLoadBalanceBaseBlock = true;
    capabilities.useAdaptiveL1Plan = false;
    capabilities.useAdaptiveAFullLoad = false;
    capabilities.normalizeTailSplit = false;
    capabilities.useDedicatedChecker = true;
    // 9 * 64 + 1 blocks is exactly the historical 10-round early exit on 64 cores; retuned per arch later.
    capabilities.maxSearchBlocks = 9UL * qmmv3_tiling_const::DAV_9201_CORE_NUM + 1UL;
    capabilities.perfModel = GetArchDefaultPerfModel(npuArch, qmmv3_tiling_const::DAV_9201_CORE_NUM);
    return capabilities;
}
} // namespace

PerfModelParams GetArchDefaultPerfModel(NpuArch npuArch, uint32_t aicNum)
{
    PerfModelParams perfModel;
    switch (npuArch) {
        case NpuArch::DAV_9201:
        case NpuArch::DAV_9202:
            perfModel.aicNum = aicNum == 0U ? qmmv3_tiling_const::DAV_9201_CORE_NUM : aicNum;
            perfModel.hbmBwTbps = qmmv3_tiling_const::DAV_9201_MAX_HBM_BW_TBPS;
            perfModel.l2BwTbps = qmmv3_tiling_const::DAV_9201_MAX_L2_BW_TBPS;
            perfModel.cubeFreqMhz = qmmv3_tiling_const::DAV_9201_CUBE_FREQ_MHZ;
            break;
        default:
            perfModel.aicNum = aicNum == 0U ? qmmv3_tiling_const::DAV_3510_CORE_NUM : aicNum;
            break;
    }
    return perfModel;
}

PerfModelParams GetPerfModel(const QuantBatchMatmulV3CompileInfo& compileInfo, fe::PlatFormInfos* platformInfo)
{
    // DAV_3510 keeps the fixed pre-normalization constants and must never depend on platform values;
    // this keeps the 3510 tiling identical to the version before the perf model was introduced.
    if (compileInfo.npuArch == Ops::Base::DAV_3510) {
        return GetArchDefaultPerfModel(compileInfo.npuArch, compileInfo.aicNum);
    }
    if (!IsTilingFeatureEnabled(PERF_MODEL_SWITCH, true)) {
        return GetArchDefaultPerfModel(compileInfo.npuArch, compileInfo.aicNum);
    }
    uint32_t coreNum = compileInfo.aicNum;
    int64_t platformCoreNum = 0;
    int64_t freqMhz = 0;
    int64_t ddrRate = 0;
    int64_t l2Rate = 0;
    if (platformInfo != nullptr) {
        ReadPlatformRate(*platformInfo, "SoCInfo", "ai_core_cnt", platformCoreNum);
        ReadPlatformRate(*platformInfo, "AICoreSpec", "cube_freq", freqMhz);
        ReadPlatformRate(*platformInfo, "AICoreMemoryRates", "ddr_rate", ddrRate);
        ReadPlatformRate(*platformInfo, "AICoreMemoryRates", "l2_rate", l2Rate);
        if (platformCoreNum > 0) {
            coreNum = static_cast<uint32_t>(platformCoreNum);
        }
    }
    PerfModelParams perfModel = GetArchDefaultPerfModel(compileInfo.npuArch, coreNum);
    if (freqMhz > 0) {
        perfModel.cubeFreqMhz = static_cast<double>(freqMhz);
    }
    if (ddrRate > 0) {
        perfModel.hbmBwTbps = perfModel.cubeFreqMhz / MHZ_PER_GHZ * static_cast<double>(perfModel.aicNum) *
                              static_cast<double>(ddrRate) / KB_SIZE;
    }
    if (l2Rate > 0) {
        perfModel.l2BwTbps = perfModel.cubeFreqMhz / MHZ_PER_GHZ * static_cast<double>(perfModel.aicNum) *
                             static_cast<double>(l2Rate) / KB_SIZE;
    }
    // TilingParse caches the resolved model; cached non-zero values take precedence over re-querying.
    if (compileInfo.hbmBwTbps > 0.0) {
        perfModel.hbmBwTbps = compileInfo.hbmBwTbps;
    }
    if (compileInfo.l2BwTbps > 0.0) {
        perfModel.l2BwTbps = compileInfo.l2BwTbps;
    }
    if (compileInfo.cubeFreqMhz > 0.0) {
        perfModel.cubeFreqMhz = compileInfo.cubeFreqMhz;
    }
    return perfModel;
}

const ArchCapabilities& GetArchCapabilities(NpuArch npuArch)
{
    static const ArchCapabilities dav3510Capabilities = [] {
        ArchCapabilities capabilities = MakeDefaultCapabilities(Ops::Base::DAV_3510);
        capabilities.useMxL0CPingpong = true;
        return capabilities;
    }();
    // The 9201 MX L0C ping-pong template defaults off after the P0 regression; the env switch
    // QBMM_V3_MX_L0C_PINGPONG=1 re-enables it explicitly for A/B testing.
    static const ArchCapabilities dav9201Capabilities = MakeLoadBalanceCapabilities(NpuArch::DAV_9201);
    static const ArchCapabilities dav9202Capabilities = MakeLoadBalanceCapabilities(NpuArch::DAV_9202);
    static const ArchCapabilities defaultCapabilities = [] {
        ArchCapabilities capabilities = MakeDefaultCapabilities(NpuArch::DAV_RESV);
        capabilities.useAdaptiveL1Plan = false;
        capabilities.useAdaptiveAFullLoad = false;
        capabilities.normalizeTailSplit = false;
        return capabilities;
    }();
    switch (npuArch) {
        case Ops::Base::DAV_3510:
            return dav3510Capabilities;
        case NpuArch::DAV_9201:
            return dav9201Capabilities;
        case NpuArch::DAV_9202:
            return dav9202Capabilities;
        default:
            return defaultCapabilities;
    }
}

bool IsTilingFeatureEnabled(const char* featureName, bool defaultValue)
{
    if (featureName == nullptr) {
        return defaultValue;
    }
    const char* value = std::getenv(featureName);
    if (value == nullptr) {
        return defaultValue;
    }
    if (std::strcmp(value, "0") == 0) {
        return false;
    }
    if (std::strcmp(value, "1") == 0) {
        return true;
    }
    return defaultValue;
}

bool IsMxL0CPingpong(NpuArch npuArch, const QuantBatchMatmulInfo& inputParams, const PerfModelParams& perfModel)
{
    bool isMxfp4Input = inputParams.aDtype == ge::DT_FLOAT4_E2M1 && inputParams.bDtype == ge::DT_FLOAT4_E2M1;
    bool isMxfp8Input = (inputParams.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams.aDtype == ge::DT_FLOAT8_E5M2) &&
                        (inputParams.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams.bDtype == ge::DT_FLOAT8_E5M2);
    bool isMxDataInput = isMxfp4Input || isMxfp8Input;
    bool isSupportedOutputDtype = inputParams.cDtype == ge::DT_FLOAT16 || inputParams.cDtype == ge::DT_BF16;
    uint64_t aInnerAxis = inputParams.transA ? inputParams.mSize : inputParams.kSize;
    uint64_t bInnerAxis = inputParams.transB ? inputParams.kSize : inputParams.nSize;
    uint64_t innerAxisAlignSize = isMxfp4Input ? MXFP4_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE :
                                                 MXFP8_L0C_PINGPONG_INNER_AXIS_ALIGN_SIZE;
    bool isInnerAxisAligned = GetSizeWithDataType(aInnerAxis, inputParams.aDtype) % innerAxisAlignSize == 0UL &&
                              GetSizeWithDataType(bInnerAxis, inputParams.bDtype) % innerAxisAlignSize == 0UL;
    return inputParams.isMxPerGroup && inputParams.scaleDtype == ge::DT_FLOAT8_E8M0 && IsTensorapiCapable() &&
           isMxDataInput && isSupportedOutputDtype && isInnerAxisAligned &&
           IsMxCubeBound(npuArch, inputParams, perfModel);
}

bool IsMxL0CPingpongEnabled(NpuArch npuArch, const QuantBatchMatmulInfo& inputParams,
                            const PerfModelParams& perfModel)
{
    // The capability bit is the per-arch default; the env switch may force it on/off for A/B tests.
    const bool enabledByDefault = GetArchCapabilities(npuArch).useMxL0CPingpong;
    return IsTilingFeatureEnabled(MX_L0C_PINGPONG_SWITCH, enabledByDefault) &&
           IsMxL0CPingpong(npuArch, inputParams, perfModel);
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
        case NpuArch::DAV_9201:
        case NpuArch::DAV_9202:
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
        case NpuArch::DAV_9201:
        case NpuArch::DAV_9202:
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
