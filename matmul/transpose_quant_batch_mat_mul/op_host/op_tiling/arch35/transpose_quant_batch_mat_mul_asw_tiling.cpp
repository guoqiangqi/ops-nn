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
 * \file transpose_quant_batch_mat_mul_v3_tiling.cc
 * \brief
 */
#include "transpose_quant_batch_mat_mul_asw_tiling.h"
#include "transpose_quant_batch_mat_mul_common.h"
#include "../../../../../common/inc/op_host/op_const_def_nn.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "transpose_quant_batch_mat_mul_tiling_strategy.h"
#include "op_host/tiling_key.h"
#include "../../../op_kernel/arch35/transpose_quant_batch_mat_mul_tiling_key.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/base_block_calculator.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_compile_info.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling_base.h"

using Ops::NN::MathUtil;
namespace optiling {
namespace transpose_quant_batch_mat_mul_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(TransposeQuantBatchMatMul, TransposeQuantBatchMatMulAswTiling, DAV_3510, BASE);
MM_REGISTER_TILING_TEMPLATE(TransposeQuantBatchMatMul, TransposeQuantBatchMatMulAswTiling, DAV_9201, BASE);

ge::graphStatus TransposeQuantBatchMatMulAswTiling::DoOpTiling()
{
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    apiLevel_ = TQBMMApiLevel::TENSOR_LEVEL;
    isMXFP4_ = IsMXFP4(context_->GetInputDesc(X1_IDX), context_->GetInputDesc(X2_IDX),
                       context_->GetOptionalInputDesc(SCALE_X1_IDX), context_->GetOptionalInputDesc(SCALE_X2_IDX));
    isHIFP4_ = IsHIFP4(context_->GetInputDesc(X1_IDX), context_->GetInputDesc(X2_IDX),
                       context_->GetOptionalInputDesc(SCALE_X1_IDX), context_->GetOptionalInputDesc(SCALE_X2_IDX));
    if (isHIFP4_) {
        runInfo_.baseK = BASIC_BLOCK_K_128_BYTE * NUM_TWO;
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_HIFP4;
    } else if (isMXFP4_) {
        runInfo_.baseK = BASIC_BLOCK_K_128_BYTE;
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_MXFP4;
    } else if (IsMxFp8(context_->GetInputDesc(X1_IDX), context_->GetInputDesc(X2_IDX),
                       context_->GetOptionalInputDesc(SCALE_X1_IDX), context_->GetOptionalInputDesc(SCALE_X2_IDX))) {
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_MXFP8;
    } else if (IsHIFP8(context_->GetInputDesc(X1_IDX), context_->GetInputDesc(X2_IDX))) {
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_HIFP8;
        if (context_->GetOptionalInputShape(BIAS_IDX) != nullptr &&
            context_->GetOptionalInputDesc(BIAS_IDX)->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(args_.opName, "HIFP8 only supports float32 bias, but got dtype %d",
                    static_cast<int32_t>(context_->GetOptionalInputDesc(BIAS_IDX)->GetDataType()));
            return ge::GRAPH_FAILED;
        }
    } else {
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_FP8;
    }
    // DAV_9201 共用 qbmm 的负载均衡基块搜索（BaseBlockMode::LOAD_BALANCE），成功时覆盖默认
    // baseM/baseN/baseK；失败或非 9201 时沿用上方各精度模式的默认基块。
    ApplyQbmmLoadBalanceBaseBlock();
    if (precisionMode_ == TQBMMPrecisionMode::PRECISION_MODE_FP8) {
        // UB 布局约束须在负载均衡结果之上收敛 baseM（960 系列 dequant epilogue 单 AIV 约束）
        CapBaseMForDequantUb();
        MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    } else {
        CalL1Tiling();
    }
    GetTransposeBatchMatMulInfo();
    return ge::GRAPH_SUCCESS;
}

bool TransposeQuantBatchMatMulAswTiling::IsCapable()
{
    uint64_t aivToAicRatio = (compileInfo_.npuArch == NpuArch::DAV_3510) ? NUM_TWO : NUM_ONE;
    if (!IsMicroScaling(context_->GetOptionalInputDesc(SCALE_X1_IDX), context_->GetOptionalInputDesc(SCALE_X2_IDX)) &&
        compileInfo_.aivNum != compileInfo_.aicNum * aivToAicRatio) {
        OP_LOGE(args_.opName,
                "TransposeQuantBatchMatMul is only supported for aivNum == aicNum *%lu.aivNum:%llu,aicNum:%llu",
                aivToAicRatio, compileInfo_.aivNum, compileInfo_.aicNum);
        return false;
    }
    return true;
}

void TransposeQuantBatchMatMulAswTiling::GetTransposeBatchMatMulInfo()
{
    auto attrs = context_->GetAttrs();
    const gert::ContinuousVector* aPermList = attrs->GetAttrPointer<gert::ContinuousVector>(PERM_X1_IDX);
    const gert::ContinuousVector* bPermList = attrs->GetAttrPointer<gert::ContinuousVector>(PERM_X2_IDX);
    if (aPermList != nullptr && aPermList->GetSize() == ALLOW_DIM) {
        const int64_t* aPerm = static_cast<const int64_t*>(aPermList->GetData());
        if ((aPerm[BATCH_IDX] == 1L) && (aPerm[M_IDX] == 0L) && (aPerm[KA_IDX] == 2L)) {
            permX1_ = TQBMMPermX1::PERM_X1_1_0_2;
        } else if ((aPerm[BATCH_IDX] == 0L) && (aPerm[M_IDX] == 1L) && (aPerm[KA_IDX] == 2L)) {
            permX1_ = TQBMMPermX1::PERM_X1_0_1_2;
        }
    }
    if (bPermList != nullptr && bPermList->GetSize() == ALLOW_DIM) {
        const int64_t* bPerm = static_cast<const int64_t*>(bPermList->GetData());
        if ((bPerm[BATCH_IDX] == 0L) && (bPerm[M_IDX] == 1L) && (bPerm[KA_IDX] == 2L)) {
            permX2_ = TQBMMPermX2::PERM_X2_0_1_2;
        } else if ((bPerm[BATCH_IDX] == 0L) && (bPerm[M_IDX] == 2L) && (bPerm[KA_IDX] == 1L)) {
            permX2_ = TQBMMPermX2::PERM_X2_0_2_1;
        }
    }
    if (attrs->GetAttrNum() >= ATTR_NUM) {
        batchSplitFactor_ = std::max(*(attrs->GetAttrPointer<int32_t>(ATTR_NUM - 1)), 1);
        batchSplitMode_ = batchSplitFactor_ > 1 ? TQBMMBatchSplit::BATCH_SPLIT_TRUE :
                                                  TQBMMBatchSplit::BATCH_SPLIT_FALSE;
    }
}

// 960 系列（9201/9202）AIC:AIV 核数比为 1:1（fixpipe 1v1，非 3510 的双 AIV 半 M 切分）：
// AIC 会把整块 baseM x baseN 的 fp32 L0C 累加器一次 fixpipe 进单个 AIV 的 UB，
// BlockEpilogueDequant::SetupUbLayout 按该整块预留 UB 空间。若 baseM*baseN*4 超出 UB
// （如 256x256x4B=256KB > 248KB），UB 布局必然越界。此处按 epilogue 布局逐字节计算 UB 占用，
// 以 16 为粒度下调 baseM，保证布局可放下；过小则保持不收敛。
void TransposeQuantBatchMatMulAswTiling::CapBaseMForDequantUb()
{
    if (compileInfo_.npuArch != NpuArch::DAV_9201 && compileInfo_.npuArch != NpuArch::DAV_9202) {
        return;
    }
    // 与 BlockEpilogueDequant::SetupUbLayout（CV=1）一致的预算公式：
    //   L0C  : baseM * align(baseN, 32/sizeof(L0CType)) * sizeof(L0CType)   (FP8 -> fp32, 4B)
    //   scale: align(baseN*4, 32) + align(baseM*4, 32)                     (x2Scale/x1Scale 均 fp32)
    //   bias : align(baseN*biasSize, 32)                                   (可选)
    //   out  : 2 * align(ceil(baseM/fp32OutTimes) * align(baseN, 32/ySize) * ySize, 32)
    const uint64_t nAligned = ops::CeilAlign(runInfo_.baseN, BASIC_BLOCK_SIZE_32 / DATA_SIZE_FP32);
    const uint64_t x2ScaleBytes = ops::CeilAlign(runInfo_.baseN * DATA_SIZE_FP32, BASIC_BLOCK_SIZE_32);
    // bias 运行期 dtype 可能为 bf16/fp16/fp32，统一按 4B 保守估计，最多只会让 baseM 略小。
    const uint64_t biasBytes = args_.hasBias ? ops::CeilAlign(runInfo_.baseN * DATA_SIZE_FP32, BASIC_BLOCK_SIZE_32) :
                                               0UL;
    uint64_t outDtypeSize = ge::GetSizeByDataType(args_.cType);
    const bool isFp32Out = outDtypeSize == DATA_SIZE_FP32;
    if (!isFp32Out) {
        outDtypeSize = 2UL; // FP8 MIX 的 Y 仅支持 fp16/bf16
    }
    const uint64_t fp32OutTimes = isFp32Out ? 4UL : 2UL;
    while (runInfo_.baseM > BASIC_BLOCK_SIZE_16) {
        const uint64_t curBaseM = runInfo_.baseM;
        const uint64_t l0cBytes = curBaseM * nAligned * DATA_SIZE_FP32;
        const uint64_t x1ScaleBytes = ops::CeilAlign(curBaseM * DATA_SIZE_FP32, BASIC_BLOCK_SIZE_32);
        const uint64_t outOnceBytes = ops::CeilAlign(
            ops::CeilDiv(curBaseM, fp32OutTimes) * ops::CeilAlign(runInfo_.baseN, BASIC_BLOCK_SIZE_32 / outDtypeSize) *
                outDtypeSize,
            BASIC_BLOCK_SIZE_32);
        if (l0cBytes + x2ScaleBytes + x1ScaleBytes + biasBytes + 2UL * outOnceBytes <= compileInfo_.ubSize) {
            break;
        }
        runInfo_.baseM -= BASIC_BLOCK_SIZE_16;
    }
    runInfo_.singleCoreM = runInfo_.baseM;
}

void TransposeQuantBatchMatMulAswTiling::ApplyQbmmLoadBalanceBaseBlock()
{
    if (compileInfo_.npuArch != NpuArch::DAV_9201) {
        return;
    }
    auto scaleX1Desc = context_->GetOptionalInputDesc(SCALE_X1_IDX);
    auto scaleX2Desc = context_->GetOptionalInputDesc(SCALE_X2_IDX);
    QuantBatchMatmulInfo qbmmParams;
    qbmmParams.opName = args_.opName;
    qbmmParams.mSize = args_.mValue;
    qbmmParams.nSize = args_.nValue;
    qbmmParams.kSize = args_.kValue;
    qbmmParams.transA = args_.isATrans;
    qbmmParams.transB = args_.isBTrans;
    qbmmParams.aDtype = args_.aType;
    qbmmParams.bDtype = args_.bType;
    qbmmParams.cDtype = args_.cType;
    qbmmParams.scaleDtype = scaleX2Desc != nullptr ? scaleX2Desc->GetDataType() : ge::DT_FLOAT;
    qbmmParams.perTokenScaleDtype = scaleX1Desc != nullptr ? scaleX1Desc->GetDataType() : ge::DT_FLOAT;
    qbmmParams.isMxPerGroup = precisionMode_ == TQBMMPrecisionMode::PRECISION_MODE_MXFP4 ||
                              precisionMode_ == TQBMMPrecisionMode::PRECISION_MODE_MXFP8;
    qbmmParams.isHif4PerGroup = precisionMode_ == TQBMMPrecisionMode::PRECISION_MODE_HIFP4;
    qbmmParams.batchA = batchInfo_->batchA;
    qbmmParams.batchB = batchInfo_->batchB;
    qbmmParams.batchC = batchInfo_->batchC;

    QuantBatchMatmulV3CompileInfo qbmmCompileInfo = {};
    qbmmCompileInfo.ubSize = compileInfo_.ubSize;
    qbmmCompileInfo.l1Size = compileInfo_.l1Size;
    qbmmCompileInfo.l2Size = compileInfo_.l2Size;
    qbmmCompileInfo.l0cSize = compileInfo_.l0CSize;
    qbmmCompileInfo.l0aSize = compileInfo_.l0ASize;
    qbmmCompileInfo.l0bSize = compileInfo_.l0BSize;
    qbmmCompileInfo.aicNum = static_cast<uint32_t>(compileInfo_.aicNum);
    qbmmCompileInfo.aivNum = static_cast<uint32_t>(compileInfo_.aivNum);
    qbmmCompileInfo.npuArch = compileInfo_.npuArch;
    qbmmCompileInfo.socVersion = compileInfo_.socVersion;

    BaseBlockCalculator calculator(qbmmParams, qbmmCompileInfo, batchInfo_->batchC, context_->GetPlatformInfo());
    if (!calculator.Compute(BaseBlockMode::LOAD_BALANCE)) {
        OP_LOGD(args_.opName, "TQBMM load balance base block search failed, keep default base block.");
        return;
    }
    const BaseBlockRes& baseBlock = calculator.GetOutput();
    runInfo_.baseM = baseBlock.baseM;
    runInfo_.baseN = baseBlock.baseN;
    runInfo_.baseK = baseBlock.baseK;
    runInfo_.singleCoreM = baseBlock.baseM;
    runInfo_.singleCoreN = baseBlock.baseN;
    OP_LOGD(args_.opName, "TQBMM load balance base block: baseM %lu, baseN %lu, baseK %lu.", runInfo_.baseM,
            runInfo_.baseN, runInfo_.baseK);
}

void TransposeQuantBatchMatMulAswTiling::CalL1Tiling()
{
    uint64_t leftL1Size = compileInfo_.l1Size;
    if (args_.hasBias) {
        leftL1Size -= runInfo_.baseN * ge::GetSizeByDataType(args_.biasType);
    }
    const bool isHalfByteData = isMXFP4_ || isHIFP4_;
    uint64_t baseASize = isHalfByteData ? ((runInfo_.baseM * runInfo_.baseK + 1) >> 1) :
                                          runInfo_.baseM * runInfo_.baseK * args_.aDtypeSize;
    uint64_t baseBSize = isHalfByteData ? ((runInfo_.baseN * runInfo_.baseK + 1) >> 1) :
                                          runInfo_.baseN * runInfo_.baseK * args_.bDtypeSize;
    bool hasMXScale = IsMicroScaling(context_->GetOptionalInputDesc(SCALE_X1_IDX),
                                     context_->GetOptionalInputDesc(SCALE_X2_IDX)) ||
                      isHIFP4_;
    uint64_t baseScaleK = isHIFP4_ ? ops::CeilDiv(static_cast<uint64_t>(runInfo_.baseK), HIF4_GROUP_SIZE) :
                                     ops::CeilAlign(ops::CeilDiv(static_cast<uint64_t>(runInfo_.baseK), MX_GROUP_SIZE),
                                                    MXFP_MULTI_BASE_SIZE);
    uint64_t baseScaleASize = !hasMXScale ? 0 :
                                            baseScaleK * runInfo_.baseM *
                                                ge::GetSizeByDataType(
                                                    context_->GetOptionalInputDesc(SCALE_X1_IDX)->GetDataType());
    uint64_t baseScaleBSize = !hasMXScale ? 0 :
                                            baseScaleK * runInfo_.baseN *
                                                ge::GetSizeByDataType(
                                                    context_->GetOptionalInputDesc(SCALE_X2_IDX)->GetDataType());
    uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;
    uint64_t depthInit = GetDepthA1B1(leftL1Size, baseL1Size, 1UL);
    uint64_t leftL1SizeByDepthInit = leftL1Size - depthInit * (baseL1Size);
    uint64_t depthASec = GetDepthA1B1(leftL1SizeByDepthInit, (baseASize + baseScaleASize) * depthInit, depthInit);
    uint64_t depthBSec = GetDepthA1B1(leftL1SizeByDepthInit, (baseBSize + baseScaleBSize) * depthInit, depthInit);
    runInfo_.depthA1 = std::max(depthASec, depthBSec);
    runInfo_.depthB1 = runInfo_.depthA1;
    if (runInfo_.depthA1 * baseL1Size > leftL1Size) {
        runInfo_.depthA1 = depthASec >= depthBSec ? depthASec : depthInit;
        runInfo_.depthB1 = depthASec < depthBSec ? depthBSec : depthInit;
    }
    CalStepKs();
    if (hasMXScale) {
        CalScaleFactors(baseASize, baseBSize, baseScaleASize, baseScaleBSize);
    }
    runInfo_.singleCoreM = runInfo_.baseM;
    runInfo_.singleCoreN = runInfo_.baseN;
    return;
}

void TransposeQuantBatchMatMulAswTiling::CalScaleFactors(uint64_t baseASize, uint64_t baseBSize,
                                                         uint64_t baseScaleASize, uint64_t baseScaleBSize)
{
    uint64_t biasDtypeSize = ge::GetSizeByDataType(args_.biasType);
    uint64_t baseBiasSize = args_.hasBias ? runInfo_.baseN * biasDtypeSize : 0;

    // 计算scaleFactorA, scaleFactorB
    // 来自K轴的约束
    uint32_t scaleFactorAMax = std::min(static_cast<uint32_t>(ops::FloorDiv(MTE2_MIN_LOAD_SIZE_V100, baseScaleASize)),
                                        SCALER_FACTOR_MAX);
    uint32_t scaleFactorBMax = std::min(static_cast<uint32_t>(ops::FloorDiv(MTE2_MIN_LOAD_SIZE_V100, baseScaleBSize)),
                                        SCALER_FACTOR_MAX);
    uint32_t scaleFactorA = static_cast<uint32_t>(args_.kValue) / (runInfo_.stepKa * runInfo_.baseK);
    uint32_t scaleFactorB = static_cast<uint32_t>(args_.kValue) / (runInfo_.stepKb * runInfo_.baseK);
    scaleFactorA_ = std::max(SCALER_FACTOR_MIN, scaleFactorA);
    scaleFactorB_ = std::max(SCALER_FACTOR_MIN, scaleFactorB);
    scaleFactorA_ = std::min(scaleFactorAMax, scaleFactorA);
    scaleFactorB_ = std::min(scaleFactorBMax, scaleFactorB);

    // 来自L1 size 的约束
    uint64_t leftL1sie = compileInfo_.l1Size -
                         (runInfo_.depthA1 * baseASize + runInfo_.depthB1 * baseBSize + baseBiasSize);
    uint32_t scaleInit = static_cast<uint32_t>(leftL1sie /
                                               (runInfo_.depthA1 * baseScaleASize + runInfo_.depthB1 * baseScaleBSize));
    if (scaleFactorA_ <= scaleInit && scaleFactorB_ > scaleInit) {
        leftL1sie -= (static_cast<uint64_t>(scaleFactorA_) * runInfo_.depthA1 * baseScaleASize);
        scaleFactorB_ = std::min(static_cast<uint32_t>(leftL1sie / (runInfo_.depthB1 * baseScaleBSize)), scaleFactorB_);
    } else if (scaleFactorB_ <= scaleInit && scaleFactorA_ > scaleInit) {
        leftL1sie -= (static_cast<uint64_t>(scaleFactorB_) * runInfo_.depthB1 * baseScaleBSize);
        scaleFactorA_ = std::min(static_cast<uint32_t>(leftL1sie / (runInfo_.depthA1 * baseScaleASize)), scaleFactorA_);
    } else if (scaleFactorA_ > scaleInit && scaleFactorB_ > scaleInit) {
        leftL1sie -= (static_cast<uint64_t>(scaleInit) * runInfo_.depthB1 * baseScaleBSize +
                      static_cast<uint64_t>(scaleInit) * runInfo_.depthA1 * baseScaleASize);
        uint32_t scaleASec = std::min(static_cast<uint32_t>(leftL1sie / (runInfo_.depthA1 * baseScaleASize)),
                                      scaleFactorA_ - scaleInit);
        uint32_t scaleBSec = std::min(static_cast<uint32_t>(leftL1sie / (runInfo_.depthB1 * baseScaleBSize)),
                                      scaleFactorB_ - scaleInit);
        scaleFactorA_ = scaleASec >= scaleBSec ? (scaleASec + scaleInit) : scaleInit;
        scaleFactorB_ = scaleASec < scaleBSec ? (scaleBSec + scaleInit) : scaleInit;
    }
}

void TransposeQuantBatchMatMulAswTiling::CalStepKs()
{
    runInfo_.stepKa = std::max(runInfo_.depthA1 / DB_SIZE, 1UL);
    runInfo_.stepKb = std::max(runInfo_.depthB1 / DB_SIZE, 1UL);

    if (static_cast<uint64_t>(runInfo_.stepKa * runInfo_.baseK) > args_.kValue) {
        runInfo_.stepKa = ops::CeilDiv(args_.kValue, static_cast<uint64_t>(runInfo_.baseK));
    }

    if (static_cast<uint64_t>(runInfo_.stepKb * runInfo_.baseK) > args_.kValue) {
        runInfo_.stepKb = ops::CeilDiv(args_.kValue, static_cast<uint64_t>(runInfo_.baseK));
    }

    if (runInfo_.stepKa > runInfo_.stepKb) {
        runInfo_.stepKa = ops::FloorAlign(runInfo_.stepKa, runInfo_.stepKb);
    }
    if (runInfo_.stepKb > runInfo_.stepKa) {
        runInfo_.stepKb = ops::FloorAlign(runInfo_.stepKb, runInfo_.stepKa);
    }
    runInfo_.stepKa = std::min(runInfo_.stepKa, static_cast<uint64_t>(4)); // 限制stepKa最大为4, 防止issue queue阻塞
    runInfo_.stepKb = std::min(runInfo_.stepKb, static_cast<uint64_t>(4)); // 限制stepKb最大为4, 防止issue queue阻塞
    runInfo_.depthA1 = runInfo_.stepKa * DB_SIZE;
    runInfo_.depthB1 = runInfo_.stepKb * DB_SIZE;
}

uint64_t TransposeQuantBatchMatMulAswTiling::GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit)
{
    if (depthInit > 1UL && perDepthSize > DB_SIZE * MTE2_MIN_LOAD_SIZE_V100) {
        return depthInit;
    }
    uint64_t depthScale = ops::FloorDiv(leftSize, perDepthSize);
    if (depthInit > 1UL) {
        uint64_t baseKSize = (isMXFP4_ || isHIFP4_) ? ((static_cast<uint64_t>(runInfo_.baseK) + 1) >> 1) :
                                                      static_cast<uint64_t>(runInfo_.baseK) * args_.aDtypeSize;
        while ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0UL &&
               (depthScale * baseKSize) > BASIC_BLOCK_SIZE_512) {
            depthScale -= 1UL;
        }
        if ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0UL &&
            (depthScale * baseKSize) >= BASIC_BLOCK_SIZE_256) {
            depthScale = BASIC_BLOCK_SIZE_256 / baseKSize;
        }
        depthScale = std::max(depthScale, static_cast<uint64_t>(1));
    } else {
        constexpr uint64_t index = 2; // 2: depth的值是2的幂
        depthScale = 1UL;
        while (depthScale * (perDepthSize) < leftSize) {
            depthScale *= index;
        }
        depthScale = depthScale == 1UL ? depthScale : depthScale / index;
    }
    return depthInit * depthScale;
}

uint64_t TransposeQuantBatchMatMulAswTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(permX1_), static_cast<uint64_t>(permX2_),
                              static_cast<uint64_t>(batchSplitMode_), static_cast<uint64_t>(precisionMode_),
                              static_cast<uint64_t>(apiLevel_));
}

uint64_t TransposeQuantBatchMatMulAswTiling::GetNumBlocks() const { return compileInfo_.aicNum; }

ge::graphStatus TransposeQuantBatchMatMulAswTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
}

ge::graphStatus TransposeQuantBatchMatMulAswTiling::GetTilingDataProcess(BatchMatMulV3TilingData& tilingData) const
{
    ge::graphStatus ret = MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    auto x1Scale = context_->GetOptionalInputDesc(SCALE_X1_IDX);
    bool isMxScale = x1Scale != nullptr && (x1Scale->GetDataType() == ge::DT_FLOAT8_E8M0 ||
                                            x1Scale->GetDataType() == Ops::NN::DT_HIFLOAT4_SCALE);
    if (isMxScale) {
        tilingData.matMulTilingData.tCubeTiling.mxTypePara = (SCALER_FACTOR_MIN << SCALER_FACTOR_N_BIT) +
                                                             (SCALER_FACTOR_MIN << SCALER_FACTOR_M_BIT);
        if (x1Scale->GetDataType() == ge::DT_FLOAT8_E8M0 && scaleFactorA_ >= SCALER_FACTOR_MIN &&
            scaleFactorA_ <= SCALER_FACTOR_MAX && scaleFactorB_ >= SCALER_FACTOR_MIN &&
            scaleFactorB_ <= SCALER_FACTOR_MAX) {
            tilingData.matMulTilingData.tCubeTiling.mxTypePara += (scaleFactorB_ << SCALER_FACTOR_B_BIT) +
                                                                  scaleFactorA_;
        } else {
            tilingData.matMulTilingData.tCubeTiling.mxTypePara += (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_B_BIT) +
                                                                  SCALER_FACTOR_DEFAULT;
        }
    }
    tilingData.batchSplitFactor = batchSplitFactor_;
    return ret;
}

std::vector<size_t> TransposeQuantBatchMatMulAswTiling::GetWorkspaceSize() const
{
    std::vector<size_t> workspaceSize{0};
    return workspaceSize;
};
} // namespace transpose_quant_batch_mat_mul_advanced

} // namespace optiling
