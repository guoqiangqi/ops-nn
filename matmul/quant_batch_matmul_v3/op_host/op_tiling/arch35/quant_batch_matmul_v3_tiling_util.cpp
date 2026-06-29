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
#include "quant_batch_matmul_v3_checker.h"
#include "quant_batch_matmul_v3_checker_for_mmads8s4.h"

namespace optiling {
namespace {
constexpr double CUBE_BOUND_GM_BW = 1.6;
constexpr uint64_t CUBE_BOUND_BLOCK_SIZE = 256UL;
constexpr double CUBE_BOUND_L2_BW = 5.2;
constexpr uint64_t CUBE_BOUND_SCALE_GROUP_SIZE = 32UL;
constexpr uint64_t CUBE_BOUND_OUTPUT_DTYPE_BYTES = 2UL;
constexpr uint64_t CUBE_BOUND_L2_CACHE_SIZE = 128UL * 1024UL * 1024UL;
constexpr uint64_t CUBE_BOUND_L2_CACHE_THRESHOLD_SIZE = CUBE_BOUND_L2_CACHE_SIZE * 80UL / 100UL;
constexpr double CUBE_BOUND_FP4_CUBE_THROUGHPUT = 1728.0;
constexpr double CUBE_BOUND_FP8_CUBE_THROUGHPUT = 864.0;

uint64_t GetCubeBoundSizeWithDataType(uint64_t shape, ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT4_E2M1) {
        return ops::CeilDiv(shape, 2UL);
    }
    return shape * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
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
bool IsCubeBound(const QuantBatchMatmulInfo& inputParams)
{
    const uint64_t m = inputParams.mSize;
    const uint64_t n = inputParams.nSize;
    const uint64_t k = inputParams.kSize;
    const bool isFp4Input = inputParams.aDtype == ge::DT_FLOAT4_E2M1 || inputParams.bDtype == ge::DT_FLOAT4_E2M1;
    const double cubeThroughput = isFp4Input ? CUBE_BOUND_FP4_CUBE_THROUGHPUT : CUBE_BOUND_FP8_CUBE_THROUGHPUT;
    const uint64_t aGmCost = m * k;
    const uint64_t bGmCost = n * k;
    const uint64_t aScaleCost = ops::CeilDiv(aGmCost, CUBE_BOUND_SCALE_GROUP_SIZE);
    const uint64_t bScaleCost = ops::CeilDiv(bGmCost, CUBE_BOUND_SCALE_GROUP_SIZE);
    const uint64_t copyOutCost = m * n * CUBE_BOUND_OUTPUT_DTYPE_BYTES;
    const uint64_t l2Footprint =
        GetCubeBoundSizeWithDataType(aGmCost, inputParams.aDtype) +
        aScaleCost * static_cast<uint64_t>(ge::GetSizeByDataType(inputParams.perTokenScaleDtype)) +
        GetCubeBoundSizeWithDataType(bGmCost, inputParams.bDtype) +
        bScaleCost * static_cast<uint64_t>(ge::GetSizeByDataType(inputParams.scaleDtype)) + copyOutCost;
    const double copyOutBandwidth =
        l2Footprint < CUBE_BOUND_L2_CACHE_THRESHOLD_SIZE ? CUBE_BOUND_L2_BW : CUBE_BOUND_GM_BW;
    const uint64_t aL2Cost = m * k * (ops::CeilDiv(n, CUBE_BOUND_BLOCK_SIZE) - 1UL);
    const uint64_t bL2Cost = n * k * (ops::CeilDiv(m, CUBE_BOUND_BLOCK_SIZE) - 1UL);
    const uint64_t gmCost = aGmCost + aScaleCost + bGmCost + bScaleCost;
    const uint64_t l2Cost =
        aL2Cost + ops::CeilDiv(aL2Cost, CUBE_BOUND_SCALE_GROUP_SIZE) + bL2Cost +
        ops::CeilDiv(bL2Cost, CUBE_BOUND_SCALE_GROUP_SIZE);
    const double transferCost =
        static_cast<double>(gmCost) / CUBE_BOUND_GM_BW + static_cast<double>(l2Cost) / CUBE_BOUND_L2_BW +
        static_cast<double>(copyOutCost) / copyOutBandwidth;
    const double cubeCost = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) /
                            cubeThroughput;
    return cubeCost > transferCost;
}

bool IsMxSplitMPerfCapable(const QuantBatchMatmulInfo& inputParams)
{
    bool isMxDataInput =
        (inputParams.aDtype == ge::DT_FLOAT4_E2M1 || inputParams.aDtype == ge::DT_FLOAT8_E4M3FN ||
         inputParams.aDtype == ge::DT_FLOAT8_E5M2) &&
        (inputParams.bDtype == ge::DT_FLOAT4_E2M1 || inputParams.bDtype == ge::DT_FLOAT8_E4M3FN ||
         inputParams.bDtype == ge::DT_FLOAT8_E5M2);
    bool isSupportedOutputDtype = inputParams.cDtype == ge::DT_FLOAT16 || inputParams.cDtype == ge::DT_BF16;
    return inputParams.isMxPerGroup && inputParams.scaleDtype == ge::DT_FLOAT8_E8M0 && IsTensorapiCapable() &&
           isMxDataInput && isSupportedOutputDtype && IsCubeBound(inputParams);
}
} // namespace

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
        case NpuArch::DAV_3510:
            return CheckDtypeWithChecker<QuantBatchMatmulV3Checker>(context, inputParams);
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
        case NpuArch::DAV_3510:
            return CheckShapeWithChecker<QuantBatchMatmulV3Checker>(context, inputParams, mandatoryShape, biasShape,
                                                                    pertokenShape, dimValueOfMKN);
        case NpuArch::DAV_RESV:
            return CheckShapeWithChecker<QuantBatchMatmulV3Checker4MmadS8S4>(context, inputParams, mandatoryShape,
                                                                             biasShape, pertokenShape, dimValueOfMKN);
        default:
            CUBE_INNER_ERR_REPORT(inputParams.opName,
                                  "Failed to find CheckShape function for current NPU architecture.");
            return false;
    }
}

uint64_t QuantBatchMatMulV3TilingUtil::GetBiasMode(const QuantBatchMatmulInfo& inputParams)
{
    uint64_t biasMode = 0UL;
    if (!inputParams.hasBias) {
        biasMode = static_cast<uint64_t>(BiasMode::EXCLUEDE_FROM_TEMPLATE);
    } else if (inputParams.aDtype == ge::DT_INT8) {
        biasMode = static_cast<uint64_t>(BiasMode::EXCLUEDE_FROM_TEMPLATE);
    } else {
        if (inputParams.biasDtype == ge::DT_FLOAT) {
            biasMode = static_cast<uint64_t>(BiasMode::EXCLUEDE_FROM_TEMPLATE);
        } else if (inputParams.biasDtype == ge::DT_BF16) {
            biasMode = static_cast<uint64_t>(BiasMode::CUBE_BIAS_BF16_TEMPLATE);
        } else if (inputParams.biasDtype == ge::DT_FLOAT16) {
            biasMode = static_cast<uint64_t>(BiasMode::CUBE_BIAS_FP16_TEMPLATE);
        }
    }
    return biasMode;
}

uint64_t QuantBatchMatMulV3TilingUtil::GetKernelType(const QuantBatchMatmulInfo& inputParams,
                                                     const BasicRunInfoTiling& basicTiling, bool isBf16Mix,
                                                     bool isAFullLoad, bool isBFullLoad, bool isABFullLoad)
{
    uint64_t kernelType = 0UL;
    bool isScaleVecPostProcess = inputParams.isPerChannel &&
                                 !(inputParams.scaleDtype == ge::DT_UINT64 || inputParams.scaleDtype == ge::DT_INT64);
    bool isVecPostProcess = (isScaleVecPostProcess || inputParams.isPertoken || inputParams.isPerBlock || isBf16Mix) &&
                            (inputParams.cDtype != ge::DT_INT32);
    bool isMxWithoutBatch = IsTensorapiCapable() && inputParams.isMxPerGroup && inputParams.batchC == 1UL;
    bool isMxSplitMPerf = IsMxSplitMPerfCapable(inputParams);
    if (basicTiling.iterBatch >= 1U) {
        if (basicTiling.baseM == basicTiling.singleCoreM && basicTiling.baseN == basicTiling.singleCoreN) {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_BMMAPI);
        } else {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_BMMAPI_NO_BATCH_OUT);
        }
    } else if (!isVecPostProcess && isABFullLoad) {
        kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI);
    } else if (!isVecPostProcess && isAFullLoad) {
        if (isMxSplitMPerf && isMxWithoutBatch) {
            kernelType = static_cast<uint64_t>(
                QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_SPLIT_M_WITHOUT_BATCH);
        } else if (isMxSplitMPerf) {
            kernelType = static_cast<uint64_t>(
                QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_SPLIT_M);
        } else if (isMxWithoutBatch) {
            kernelType = static_cast<uint64_t>(
                QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_WITHOUT_BATCH);
        } else {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI);
        }
    } else if (!isVecPostProcess && isMxWithoutBatch) {
        if (isMxSplitMPerf) {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI_MX_SPLIT_M_WITHOUT_BATCH);
        } else {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI_WITHOUT_BATCH);
        }
    } else if (!isVecPostProcess && !isAFullLoad && !isBFullLoad) {
        if (isMxSplitMPerf) {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI_MX_SPLIT_M);
        } else {
            kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI);
        }
    } else if (!isVecPostProcess && isBFullLoad) {
        kernelType = static_cast<uint64_t>(QMMKernelType::NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI);
    } else if ((isScaleVecPostProcess || inputParams.isPertoken || isBf16Mix) && !isAFullLoad) {
        kernelType = static_cast<uint64_t>(QMMKernelType::VEC_EPILOGUE_WITH_MMAPI);
    } else if ((isScaleVecPostProcess || inputParams.isPertoken || isBf16Mix) && isAFullLoad) {
        kernelType = static_cast<uint64_t>(QMMKernelType::VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI);
    } else if (inputParams.isPerBlock) {
        kernelType = static_cast<uint64_t>(QMMKernelType::VEC_EPILOGUE_WITH_CUSTOM_MM);
    }
    return kernelType;
}

} // namespace optiling
