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
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/l1_tiling_data_calculator.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/quant_batch_matmul_v3_tiling_util.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_compile_info.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling_base.h"
#include "tiling/platform/platform_ascendc.h"

using Ops::NN::MathUtil;
namespace optiling {
namespace transpose_quant_batch_mat_mul_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(TransposeQuantBatchMatMul, TransposeQuantBatchMatMulAswTiling, DAV_3510, BASE);
MM_REGISTER_TILING_TEMPLATE(TransposeQuantBatchMatMul, TransposeQuantBatchMatMulAswTiling, DAV_9201, BASE);
MM_REGISTER_TILING_TEMPLATE(TransposeQuantBatchMatMul, TransposeQuantBatchMatMulAswTiling, DAV_9202, BASE);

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
        CalL1Tiling();
    } else if (isMXFP4_) {
        runInfo_.baseK = BASIC_BLOCK_K_128_BYTE;
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_MXFP4;
        CalL1Tiling();
    } else if (IsMxFp8(context_->GetInputDesc(X1_IDX), context_->GetInputDesc(X2_IDX),
                       context_->GetOptionalInputDesc(SCALE_X1_IDX), context_->GetOptionalInputDesc(SCALE_X2_IDX))) {
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_MXFP8;
        if (compileInfo_.npuArch == NpuArch::DAV_9201 || compileInfo_.npuArch == NpuArch::DAV_3510) {
            QuantBatchMatmulInfo qbmmParams;
            BuildQbmmParams(qbmmParams);
            QuantBatchMatmulV3CompileInfo qbmmCompileInfo = {};
            if (!BuildQbmmCompileInfo(qbmmCompileInfo)) {
                CalL1Tiling();
            } else {
                ApplyQbmmLoadBalanceBaseBlock(qbmmParams, qbmmCompileInfo);
                ApplyQbmmMxTailWindow(qbmmCompileInfo);
                ApplyQbmmMxL1Tiling(qbmmParams, qbmmCompileInfo);
            }
        } else {
            CalL1Tiling();
        }
    } else if (IsHIFP8(context_->GetInputDesc(X1_IDX), context_->GetInputDesc(X2_IDX))) {
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_HIFP8;
        if (context_->GetOptionalInputShape(BIAS_IDX) != nullptr &&
            context_->GetOptionalInputDesc(BIAS_IDX)->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(args_.opName, "HIFP8 only supports float32 bias, but got dtype %d",
                    static_cast<int32_t>(context_->GetOptionalInputDesc(BIAS_IDX)->GetDataType()));
            return ge::GRAPH_FAILED;
        }
        CalL1Tiling();
    } else {
        precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_FP8;
        // 960 系列（9201/9202）为 fixpipe 1v1（AIC:AIV=1:1），dequant epilogue 需在单个 AIV 的
        // UB 内同时容纳整块 fp32 L0C 与 scale/bias/输出；先按 UB 预算收敛 baseM，再做 L1 切分。
        CapBaseMForDequantUb();
        MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    }
    GetTransposeBatchMatMulInfo();
    return ge::GRAPH_SUCCESS;
}

bool TransposeQuantBatchMatMulAswTiling::IsCapable()
{
    uint64_t aivToAicRatio = (compileInfo_.npuArch == Ops::Base::DAV_3510) ? NUM_TWO : NUM_ONE;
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

void TransposeQuantBatchMatMulAswTiling::BuildQbmmParams(QuantBatchMatmulInfo& qbmmParams) const
{
    qbmmParams.opName = args_.opName;
    qbmmParams.mSize = args_.mValue;
    qbmmParams.nSize = args_.nValue;
    qbmmParams.kSize = args_.kValue;
    qbmmParams.transA = args_.isATrans;
    qbmmParams.transB = args_.isBTrans;
    qbmmParams.aDtype = args_.aType;
    qbmmParams.bDtype = args_.bType;
    qbmmParams.cDtype = args_.cType;
    qbmmParams.hasBias = args_.hasBias;
    qbmmParams.biasDtype = args_.biasType;
    qbmmParams.bFormat = args_.bFormat;
    qbmmParams.scaleDtype = context_->GetOptionalInputDesc(SCALE_X2_IDX)->GetDataType();
    qbmmParams.perTokenScaleDtype = context_->GetOptionalInputDesc(SCALE_X1_IDX)->GetDataType();
    qbmmParams.isMxPerGroup = true;
    qbmmParams.batchA = batchInfo_->batchA;
    qbmmParams.batchB = batchInfo_->batchB;
    qbmmParams.batchC = batchInfo_->batchC;
    qbmmParams.batchBias = batchInfo_->batchBias;
}

bool TransposeQuantBatchMatMulAswTiling::BuildQbmmCompileInfo(QuantBatchMatmulV3CompileInfo& qbmmCompileInfo) const
{
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(args_.opName, "platformInfo is null, skip qbmm tiling.");
        return false;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    qbmmCompileInfo.ubSize = 0UL;
    qbmmCompileInfo.l1Size = 0UL;
    qbmmCompileInfo.l2Size = 0UL;
    qbmmCompileInfo.l0cSize = 0UL;
    qbmmCompileInfo.l0aSize = 0UL;
    qbmmCompileInfo.l0bSize = 0UL;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, qbmmCompileInfo.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, qbmmCompileInfo.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, qbmmCompileInfo.l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, qbmmCompileInfo.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, qbmmCompileInfo.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, qbmmCompileInfo.l0bSize);
    qbmmCompileInfo.aicNum = ascendcPlatform.GetCoreNumAic();
    qbmmCompileInfo.aivNum = ascendcPlatform.GetCoreNumAiv();
    qbmmCompileInfo.npuArch = compileInfo_.npuArch;
    qbmmCompileInfo.socVersion = compileInfo_.socVersion;
    if (qbmmCompileInfo.aicNum == 0UL || qbmmCompileInfo.l1Size == 0UL) {
        OP_LOGE(args_.opName, "invalid qbmm platform info, aicNum: %u, l1Size: %lu, skip qbmm tiling.",
                qbmmCompileInfo.aicNum, qbmmCompileInfo.l1Size);
        return false;
    }
    return true;
}

void TransposeQuantBatchMatMulAswTiling::ApplyQbmmLoadBalanceBaseBlock(
    const QuantBatchMatmulInfo& qbmmParams, const QuantBatchMatmulV3CompileInfo& qbmmCompileInfo)
{
    // qbmm uses two base-block flows: 960DT/960PR run the load-balance search, while 3510 keeps its
    // DEFAULT flow (core-utilization adjust + 3510-specific load-balance refinement).
    const bool isA6Arch = compileInfo_.npuArch == NpuArch::DAV_9201 || compileInfo_.npuArch == NpuArch::DAV_9202;
    const BaseBlockMode mode = isA6Arch ? BaseBlockMode::LOAD_BALANCE : BaseBlockMode::DEFAULT;
    fe::PlatFormInfos* platformInfo = isA6Arch ? context_->GetPlatformInfo() : nullptr;
    BaseBlockCalculator calculator(qbmmParams, qbmmCompileInfo, batchInfo_->batchC, platformInfo);
    if (!calculator.Compute(mode)) {
        OP_LOGD(args_.opName, "qbmm base block search failed, keep default base block.");
        return;
    }
    const BaseBlockRes& baseBlock = calculator.GetOutput();
    runInfo_.baseM = baseBlock.baseM;
    runInfo_.baseN = baseBlock.baseN;
    runInfo_.baseK = baseBlock.baseK;
    runInfo_.singleCoreM = baseBlock.baseM;
    runInfo_.singleCoreN = baseBlock.baseN;
    useQbmmTailWinLogic_ = baseBlock.useTailWinLogic;
}

void TransposeQuantBatchMatMulAswTiling::ComputeMxTailWindowInfo(uint64_t aicNum)
{
    if (aicNum == 0UL) {
        OP_LOGE(args_.opName, "aicNum is 0, skip MX tail window computation.");
        return;
    }
    mxTailWinInfo_.mBlockCnt = ops::CeilDiv(args_.mValue, runInfo_.baseM);
    mxTailWinInfo_.nBlockCnt = ops::CeilDiv(args_.nValue, runInfo_.baseN);
    mxTailWinInfo_.totalBlockCnt = batchInfo_->batchC * mxTailWinInfo_.mBlockCnt * mxTailWinInfo_.nBlockCnt;
    mxTailWinInfo_.mTail = args_.mValue - (mxTailWinInfo_.mBlockCnt - 1UL) * runInfo_.baseM;
    mxTailWinInfo_.nTail = args_.nValue - (mxTailWinInfo_.nBlockCnt - 1UL) * runInfo_.baseN;
    mxTailWinInfo_.totalWinCnt = ops::CeilDiv(mxTailWinInfo_.totalBlockCnt, aicNum);
    mxTailWinInfo_.tailWinBlockCnt = mxTailWinInfo_.totalBlockCnt % aicNum;
    mxTailWinInfo_.windowLen = optiling::GetAswWindowLen(compileInfo_.npuArch, aicNum);
}

void TransposeQuantBatchMatMulAswTiling::OptimizeMxEdgeBasicBlock(uint64_t& mBaseTailSplitCnt,
                                                                  uint64_t& nBaseTailSplitCnt, uint64_t& mTailMain,
                                                                  uint64_t& nTailMain) const
{
    constexpr uint64_t balanceFixpKThreshold = 1024UL;
    constexpr uint64_t minNBlockCntFixpBalanced = 8UL;
    const uint64_t baseM = runInfo_.baseM;
    const uint64_t baseN = runInfo_.baseN;
    const uint64_t aicNum = qbmmAicNum_;
    const MxTailWindowInfo& info = mxTailWinInfo_;

    if (info.mBlockCnt == 1UL || info.nBlockCnt == 1UL) {
        return;
    }
    const uint64_t mBaseTail = args_.mValue % baseM;
    const uint64_t nBaseTail = args_.nValue % baseN;
    const bool isInnerAxisAlign = args_.kValue * args_.aDtypeSize % qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE == 0UL;
    const bool balanceAfterFixp = args_.kValue < balanceFixpKThreshold ||
                                  (args_.kValue == balanceFixpKThreshold && info.nBlockCnt >= minNBlockCntFixpBalanced);
    if (mBaseTail > 0UL && !args_.isATrans &&
        (isInnerAxisAlign || args_.mValue >= qmmv3_tiling_const::LOAD_BALANCE_THRESHOLD)) {
        const uint64_t baseTailCntMax = std::min((baseM - mBaseTail) / BASIC_BLOCK_SIZE_16, info.mBlockCnt);
        const uint64_t windowSize = std::min(info.windowLen, info.mBlockCnt);
        const uint64_t mainWindowNum = info.mBlockCnt / windowSize - 1UL;
        const uint64_t tailWindowSize = info.mBlockCnt - mainWindowNum * windowSize;
        uint64_t perfRes = (mainWindowNum + 1UL) * baseM;
        uint64_t mergeWindowNum = 1UL;
        for (uint64_t mergeLen = tailWindowSize - 1UL; mergeLen < baseTailCntMax;
             mergeLen += windowSize, ++mergeWindowNum) {
            const uint64_t newTailMain = MathUtil::Align(
                MathUtil::CeilDivision(mergeLen * baseM + mBaseTail, mergeLen + 1UL), BASIC_BLOCK_SIZE_16);
            const uint64_t curPerf = (mainWindowNum + 1UL - mergeWindowNum) * baseM + mergeWindowNum * newTailMain;
            if (curPerf <= perfRes) {
                perfRes = curPerf;
                mTailMain = newTailMain;
                mBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }
    if (nBaseTail > 0UL && args_.isBTrans && !balanceAfterFixp &&
        (isInnerAxisAlign || args_.nValue >= qmmv3_tiling_const::LOAD_BALANCE_THRESHOLD)) {
        const uint64_t baseTailCntMax = std::min((baseN - nBaseTail) / BASIC_BLOCK_SIZE_16, info.nBlockCnt);
        const uint64_t totalWindows = MathUtil::CeilDivision(info.nBlockCnt * info.mBlockCnt, aicNum);
        uint64_t mainWindows = MathUtil::CeilDivision(
            (info.nBlockCnt - 1UL) * info.mBlockCnt + info.mBlockCnt % aicNum, aicNum);
        if (info.nBlockCnt * info.mBlockCnt <= aicNum ||
            (info.mBlockCnt % aicNum == 0UL &&
             (info.nBlockCnt % info.windowLen == 0UL || info.windowLen % info.nBlockCnt == 0UL))) {
            mainWindows = totalWindows;
        }
        const uint64_t tailWindows = totalWindows - mainWindows;
        uint64_t perfRes = mainWindows * baseN + tailWindows * nBaseTail;
        for (uint64_t mergeLen = 1UL; mergeLen < baseTailCntMax; ++mergeLen) {
            const uint64_t newTailMain = MathUtil::Align(
                MathUtil::CeilDivision(mergeLen * baseN + nBaseTail, mergeLen + 1UL), BASIC_BLOCK_SIZE_16);
            const uint64_t newMainRound =
                (mergeLen < info.nBlockCnt - 1UL) ?
                    MathUtil::CeilDivision((info.nBlockCnt - 1UL - mergeLen) * info.mBlockCnt +
                                               (mergeLen + 1UL) * info.mBlockCnt % aicNum,
                                           aicNum) :
                    0UL;
            const uint64_t newTailRound =
                (mergeLen > 0UL) ?
                    std::min(MathUtil::CeilDivision(mergeLen * info.mBlockCnt + info.mBlockCnt % aicNum, aicNum),
                             totalWindows - newMainRound) :
                    0UL;
            const uint64_t newTailLast = mergeLen * (baseN - newTailMain) + nBaseTail;
            const uint64_t curPerf = newMainRound * baseN + newTailRound * newTailMain +
                                     (totalWindows - newMainRound - newTailRound) * newTailLast;
            if (curPerf < perfRes) {
                perfRes = curPerf;
                nTailMain = newTailMain;
                nBaseTailSplitCnt = mergeLen + 1UL;
            }
        }
    }
}

void TransposeQuantBatchMatMulAswTiling::CalcMxTailTiles(uint64_t aicNum, uint64_t mBaseTailSplitCnt,
                                                         uint64_t mTailMain)
{
    mTailTile_ = 1U;
    nTailTile_ = 1U;
    const MxTailWindowInfo& info = mxTailWinInfo_;
    if (info.tailWinBlockCnt == 0UL) {
        return;
    }
    const uint64_t baseM = runInfo_.baseM;
    const uint64_t baseN = runInfo_.baseN;
    const bool isPreSplitM = info.mTail >= info.nTail;
    const uint64_t tileMax = aicNum / info.tailWinBlockCnt;
    const uint64_t tailBaseM = mBaseTailSplitCnt != 1UL ? mTailMain : baseM;
    const uint64_t mTailSplitSize = std::min(args_.mValue, tailBaseM);
    const uint64_t nTailSplitSize = std::min(args_.nValue, baseN);
    const auto getSplitAlignNum = [&args = args_](bool isMSplit) -> uint64_t {
        return isMSplit ? qmmv3_tiling_const::CUBE_BLOCK :
                          (args.isBTrans ? qmmv3_tiling_const::CUBE_BLOCK :
                                           qmmv3_tiling_const::L1_ALIGN_SIZE / args.bDtypeSize);
    };
    const uint64_t mTileMax = std::min(tileMax, MathUtil::CeilDivision(mTailSplitSize, getSplitAlignNum(true)));
    const uint64_t nTileMax = std::min(tileMax, MathUtil::CeilDivision(nTailSplitSize, getSplitAlignNum(false)));
    const uint64_t preSplitMax = isPreSplitM ? mTileMax : nTileMax;
    const uint64_t secSplitMax = isPreSplitM ? nTileMax : mTileMax;

    uint64_t preSplit = 1UL;
    uint64_t secSplit = 1UL;
    uint64_t preSplitValid = 1UL;
    uint64_t secSplitValid = 1UL;
    uint64_t preSplitAlignValid = 1UL;
    uint64_t secSplitAlignValid = 1UL;
    const auto canIncreaseTailSplit = [&](bool isPreSplit) -> bool {
        const uint64_t nextPreSplit = isPreSplit ? preSplit + 1UL : preSplit;
        const uint64_t nextSecSplit = isPreSplit ? secSplit : secSplit + 1UL;
        const uint64_t mTile = isPreSplitM ? nextPreSplit : nextSecSplit;
        const uint64_t nTile = isPreSplitM ? nextSecSplit : nextPreSplit;
        return (isPreSplit ? preSplit : secSplit) < (isPreSplit ? preSplitMax : secSplitMax) &&
               mTile * nTile * info.tailWinBlockCnt <= aicNum;
    };
    const auto getTailSplitState = [&](bool isPreSplit, uint64_t split) -> uint64_t {
        const bool isMSplit = isPreSplit == isPreSplitM;
        const bool needWeightNzCheck = args_.bFormat == ge::FORMAT_FRACTAL_NZ && !isMSplit;
        if (needWeightNzCheck) {
            if (!((isPreSplit && info.mTail >= info.nTail) || (!isPreSplit && info.mTail < info.nTail))) {
                const uint64_t tailN = baseN / split;
                if (tailN % (qmmv3_tiling_const::L1_ALIGN_SIZE / args_.bDtypeSize) != 0UL) {
                    return 0UL;
                }
            }
        }
        const bool isInnerAxis = !isMSplit && !args_.isBTrans;
        if (!isInnerAxis || info.totalWinCnt != 1UL) {
            return 1UL;
        }
        const uint64_t splitAlignNum = isMSplit ? BASIC_BLOCK_SIZE_32 / args_.aDtypeSize :
                                                  BASIC_BLOCK_SIZE_32 / args_.bDtypeSize;
        return MathUtil::CeilDivision(isMSplit ? mTailSplitSize : nTailSplitSize, split) % splitAlignNum == 0UL ? 2UL :
                                                                                                                 1UL;
    };
    while (canIncreaseTailSplit(true) || canIncreaseTailSplit(false)) {
        if (canIncreaseTailSplit(true)) {
            ++preSplit;
            const uint64_t splitState = getTailSplitState(true, preSplit);
            if (splitState > 0UL) {
                preSplitValid = preSplit;
            }
            if (splitState > 1UL) {
                preSplitAlignValid = preSplit;
            }
        }
        if (canIncreaseTailSplit(false)) {
            ++secSplit;
            const uint64_t splitState = getTailSplitState(false, secSplit);
            if (splitState > 0UL) {
                secSplitValid = secSplit;
            }
            if (splitState > 1UL) {
                secSplitAlignValid = secSplit;
            }
        }
    }
    const uint64_t preTile = preSplitAlignValid != 1UL ? preSplitAlignValid : preSplitValid;
    const uint64_t secTile = secSplitAlignValid != 1UL ? secSplitAlignValid : secSplitValid;
    if (isPreSplitM) {
        mTailTile_ = static_cast<uint32_t>(preTile);
        nTailTile_ = static_cast<uint32_t>(secTile);
    } else {
        mTailTile_ = static_cast<uint32_t>(secTile);
        nTailTile_ = static_cast<uint32_t>(preTile);
    }
}

bool TransposeQuantBatchMatMulAswTiling::NormalizeSingleRoundTailSplit()
{
    const MxTailWindowInfo& info = mxTailWinInfo_;
    if (info.totalWinCnt != 1UL || info.tailWinBlockCnt == 0UL || (mTailTile_ == 1UL && nTailTile_ == 1UL)) {
        return false;
    }
    const uint64_t baseMAlignSize = args_.isATrans ? qmmv3_tiling_const::L1_ALIGN_SIZE / args_.aDtypeSize :
                                                     qmmv3_tiling_const::CUBE_BLOCK;
    const uint64_t baseNAlignSize = args_.isBTrans ? qmmv3_tiling_const::CUBE_BLOCK :
                                                     qmmv3_tiling_const::L1_ALIGN_SIZE / args_.bDtypeSize;
    const auto getSingleRoundTailSplitBase = [](uint64_t axisSize, uint64_t baseSize, uint64_t tailTile,
                                                uint64_t alignSize) -> uint64_t {
        if (tailTile <= 1UL) {
            return baseSize;
        }
        const uint64_t splitBase = MathUtil::CeilDivision(std::min(axisSize, baseSize), tailTile);
        return MathUtil::Align(splitBase, alignSize);
    };
    const uint64_t newBaseM = getSingleRoundTailSplitBase(args_.mValue, runInfo_.baseM, mTailTile_, baseMAlignSize);
    const uint64_t newBaseN = getSingleRoundTailSplitBase(args_.nValue, runInfo_.baseN, nTailTile_, baseNAlignSize);
    if (newBaseM == 0UL || newBaseN == 0UL || newBaseM > runInfo_.baseM || newBaseN > runInfo_.baseN) {
        return false;
    }
    if (newBaseM == runInfo_.baseM && newBaseN == runInfo_.baseN) {
        return false;
    }
    runInfo_.baseM = newBaseM;
    runInfo_.baseN = newBaseN;
    runInfo_.singleCoreM = newBaseM;
    runInfo_.singleCoreN = newBaseN;
    mTailTile_ = 1U;
    nTailTile_ = 1U;
    return true;
}

uint64_t TransposeQuantBatchMatMulAswTiling::CalQbmmUsedCoreNum(uint64_t aicNum) const
{
    if (mxTailWinInfo_.totalWinCnt > 1UL || mxTailWinInfo_.tailWinBlockCnt == 0UL) {
        return aicNum;
    }
    return mxTailWinInfo_.tailWinBlockCnt * mTailTile_ * nTailTile_;
}

void TransposeQuantBatchMatMulAswTiling::ApplyQbmmMxTailWindow(const QuantBatchMatmulV3CompileInfo& qbmmCompileInfo)
{
    qbmmAicNum_ = qbmmCompileInfo.aicNum;
    if (qbmmAicNum_ == 0UL) {
        OP_LOGE(args_.opName, "qbmm aicNum is 0, skip MX tail window logic.");
        return;
    }
    mTailTile_ = 1U;
    nTailTile_ = 1U;
    ComputeMxTailWindowInfo(qbmmAicNum_);
    uint64_t mBaseTailSplitCnt = 1UL;
    uint64_t nBaseTailSplitCnt = 1UL;
    uint64_t mTailMain = 0UL;
    uint64_t nTailMain = 0UL;
    OptimizeMxEdgeBasicBlock(mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain);
    if (useQbmmTailWinLogic_) {
        CalcMxTailTiles(qbmmAicNum_, mBaseTailSplitCnt, mTailMain);
        if (compileInfo_.npuArch == NpuArch::DAV_3510 && NormalizeSingleRoundTailSplit()) {
            mBaseTailSplitCnt = 1UL;
            nBaseTailSplitCnt = 1UL;
            mTailMain = 0UL;
            nTailMain = 0UL;
            ComputeMxTailWindowInfo(qbmmAicNum_);
            OptimizeMxEdgeBasicBlock(mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain);
        }
    }
    runInfo_.mBaseTailSplitCnt = mBaseTailSplitCnt;
    runInfo_.nBaseTailSplitCnt = nBaseTailSplitCnt;
    runInfo_.tailInfo.mTailMain = mTailMain;
    runInfo_.tailInfo.nTailMain = nTailMain;
    runInfo_.usedCoreNum = CalQbmmUsedCoreNum(qbmmAicNum_);
    isMxTailWindowed_ = true;
}

void TransposeQuantBatchMatMulAswTiling::ApplyQbmmMxL1Tiling(const QuantBatchMatmulInfo& qbmmParams,
                                                             const QuantBatchMatmulV3CompileInfo& qbmmCompileInfo)
{
    qbmmL1Size_ = qbmmCompileInfo.l1Size;

    L1TilingDataCalculator l1Calculator(qbmmParams, qbmmCompileInfo, runInfo_.baseM, runInfo_.baseN, runInfo_.baseK);
    if (!l1Calculator.Compute(L1TilingMode::DEFAULT)) {
        OP_LOGD(args_.opName, "qbmm L1 tiling failed, fallback to legacy CalL1Tiling path.");
        CalL1Tiling();
        return;
    }
    const bool l0cEnough = runInfo_.baseM * runInfo_.baseN * qmmv3_tiling_const::DATA_SIZE_L0C *
                               qmmv3_tiling_const::DOUBLE_BUFFER_NUM <=
                           qbmmCompileInfo.l0cSize;
    runInfo_.dbL0C = (l0cEnough && CheckQbmmBiasAndScale(runInfo_.baseN, qmmv3_tiling_const::DOUBLE_BUFFER_NUM)) ?
                         qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                         1UL;
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    const uint64_t baseK = runInfo_.baseK;
    const uint64_t stepKa = l1TilingData.stepKa_;
    const uint64_t stepKb = l1TilingData.stepKb_;
    runInfo_.stepKa = stepKa;
    runInfo_.stepKb = stepKb;
    runInfo_.depthA1 = l1TilingData.depthKa_;
    runInfo_.depthB1 = l1TilingData.depthKb_;
    scaleFactorA_ = static_cast<uint32_t>(l1TilingData.scaleFactorA_);
    scaleFactorB_ = static_cast<uint32_t>(l1TilingData.scaleFactorB_);
    runInfo_.singleCoreM = runInfo_.baseM;
    runInfo_.singleCoreN = runInfo_.baseN;

    if (compileInfo_.npuArch == NpuArch::DAV_3510) {
        ApplyQbmmMxL1TilingA5(qbmmParams, baseK, stepKa, stepKb);
    } else {
        const uint64_t kL1 = std::min(stepKa, stepKb) * baseK;
        const uint64_t rawScaleKL1 =
            std::min(l1TilingData.scaleFactorA_ * stepKa, l1TilingData.scaleFactorB_ * stepKb) * baseK;
        // Libapi scaleFactor is scaleKL1 / kL1, so scaleKL1 must be rounded down to a kL1 multiple.
        scaleKL1_ = static_cast<uint32_t>(rawScaleKL1 / kL1 * kL1);
        const uint64_t scaleGroupSize = qmmv3_tiling_const::MX_GROUP_SIZE;
        auto getSizeWithDtype = [](uint64_t shape, ge::DataType dtype) -> uint64_t {
            return shape * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
        };
        uint64_t usedL1Size = getSizeWithDtype(runInfo_.baseN * kL1, qbmmParams.bDtype) *
                              qmmv3_tiling_const::L1_FOUR_BUFFER;
        usedL1Size += getSizeWithDtype(runInfo_.baseN * ops::CeilDiv(static_cast<uint64_t>(scaleKL1_), scaleGroupSize),
                                       qbmmParams.scaleDtype) *
                      qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        usedL1Size += getSizeWithDtype(runInfo_.baseM * kL1, qbmmParams.aDtype) * qmmv3_tiling_const::L1_FOUR_BUFFER;
        usedL1Size += getSizeWithDtype(runInfo_.baseM * ops::CeilDiv(static_cast<uint64_t>(scaleKL1_), scaleGroupSize),
                                       qbmmParams.perTokenScaleDtype) *
                      qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        runInfo_.l1BufferNum = usedL1Size < qbmmCompileInfo.l1Size ? qmmv3_tiling_const::L1_FOUR_BUFFER :
                                                                     qmmv3_tiling_const::L1_TWO_BUFFER;
    }
    isMxL1Tiled_ = true;
}

bool TransposeQuantBatchMatMulAswTiling::CheckQbmmBiasAndScale(uint64_t baseN, uint64_t dbL0c) const
{
    const uint64_t maxBiasBaseN = dbL0c == 1UL ? 1024UL : BASIC_BLOCK_SIZE_512;
    const uint64_t maxScaleBaseN = dbL0c == 1UL ? BASIC_BLOCK_SIZE_512 : qmmv3_tiling_const::BASIC_BLOCK_SIZE_256;
    const bool isBiasInvalid = args_.hasBias && args_.biasType != ge::DT_BF16 && baseN > maxBiasBaseN;
    const bool isUbQuant = args_.cType == ge::DT_BF16;
    const bool isScaleInvalid = !isUbQuant && baseN > maxScaleBaseN;
    return !(isBiasInvalid || isScaleInvalid);
}

void TransposeQuantBatchMatMulAswTiling::ApplyQbmmMxL1TilingA5(const QuantBatchMatmulInfo& qbmmParams, uint64_t baseK,
                                                               uint64_t stepKa, uint64_t stepKb)
{
    const uint64_t kL1 = std::min(stepKa, stepKb) * baseK;
    uint32_t scaleFactorA = scaleFactorA_;
    uint32_t scaleFactorB = scaleFactorB_;
    const uint64_t baseScaleKL1 = DeriveScaleKL1(qbmmParams, scaleFactorA, stepKa, scaleFactorB, stepKb, baseK);
    scaleFactorA_ = scaleFactorA;
    scaleFactorB_ = scaleFactorB;

    const MxL1EstimateParams currentParams =
        BuildL1EstimateParams(qbmmParams, kL1, baseScaleKL1, runInfo_.baseM, runInfo_.baseN);
    MxL1Plan plan = {kL1, baseScaleKL1, qmmv3_tiling_const::L1_TWO_BUFFER};
    SelectMxL1Plan(qbmmParams, currentParams, baseK, baseScaleKL1, plan);

    const uint64_t planStepK = plan.kL1 / baseK;
    runInfo_.stepKa = planStepK;
    runInfo_.stepKb = planStepK;
    scaleKL1_ = static_cast<uint32_t>(plan.scaleKL1);
    runInfo_.l1BufferNum = plan.l1BufferNum;
}

uint64_t TransposeQuantBatchMatMulAswTiling::DeriveScaleKL1(const QuantBatchMatmulInfo& qbmmParams,
                                                            uint32_t& scaleFactorA, uint64_t stepKa,
                                                            uint32_t& scaleFactorB, uint64_t stepKb,
                                                            uint64_t baseK) const
{
    constexpr uint64_t mxL0CPingpongScaleKL1Target = 2048UL;
    constexpr uint64_t mxL0CPingpongOutputSizeLimit = 128UL * 1024UL * 1024UL;
    uint64_t scaleKL1 = std::min(static_cast<uint64_t>(scaleFactorA) * stepKa * baseK,
                                 static_cast<uint64_t>(scaleFactorB) * stepKb * baseK);
    const uint64_t outputSize = GetSizeWithDataType(qbmmParams.mSize * qbmmParams.nSize, qbmmParams.cDtype);
    if (compileInfo_.npuArch == NpuArch::DAV_3510 && IsMxL0CPingpong(qbmmParams) &&
        outputSize <= mxL0CPingpongOutputSizeLimit && scaleKL1 > mxL0CPingpongScaleKL1Target) {
        AdjustScaleFactorForL0CPingpong(scaleFactorA, static_cast<uint32_t>(stepKa), static_cast<uint32_t>(baseK));
        AdjustScaleFactorForL0CPingpong(scaleFactorB, static_cast<uint32_t>(stepKb), static_cast<uint32_t>(baseK));
        scaleKL1 = std::min(static_cast<uint64_t>(scaleFactorA) * stepKa * baseK,
                            static_cast<uint64_t>(scaleFactorB) * stepKb * baseK);
    }
    return scaleKL1;
}

void TransposeQuantBatchMatMulAswTiling::AdjustScaleFactorForL0CPingpong(uint32_t& scaleFactor, uint32_t step,
                                                                         uint32_t baseK) const
{
    constexpr uint64_t mxL0CPingpongScaleKL1Target = 2048UL;
    const uint64_t scaleKUnit = static_cast<uint64_t>(step) * baseK;
    if (scaleKUnit == 0UL) {
        return;
    }
    const uint64_t adjustedScaleFactor =
        std::max<uint64_t>(qmmv3_tiling_const::SCALER_FACTOR_MIN, mxL0CPingpongScaleKL1Target / scaleKUnit);
    scaleFactor = static_cast<uint32_t>(std::min<uint64_t>(scaleFactor, adjustedScaleFactor));
}

TransposeQuantBatchMatMulAswTiling::MxL1EstimateParams TransposeQuantBatchMatMulAswTiling::BuildL1EstimateParams(
    const QuantBatchMatmulInfo& qbmmParams, uint64_t kL1, uint64_t baseScaleKL1, uint64_t baseM, uint64_t baseN) const
{
    return {kL1, GetHalfKFallbackScaleKL1(qbmmParams, baseScaleKL1, kL1), baseM, baseN, false};
}

void TransposeQuantBatchMatMulAswTiling::SelectMxL1Plan(const QuantBatchMatmulInfo& qbmmParams,
                                                        const MxL1EstimateParams& currentParams, uint64_t baseK,
                                                        uint64_t baseScaleKL1, MxL1Plan& plan) const
{
    constexpr uint64_t stepKTwo = 2UL;
    const uint64_t currentKL1 = currentParams.kL1;
    const uint64_t stepK = currentKL1 / baseK;
    const bool isCurrentTwoBufferNotOverK =
        currentKL1 * qmmv3_tiling_const::L1_TWO_BUFFER < qbmmParams.kSize;
    if (CanFitL1BufferNum(qbmmParams, currentParams, qmmv3_tiling_const::L1_FOUR_BUFFER)) {
        MakeMxL1Plan(qbmmParams, currentParams, qmmv3_tiling_const::L1_FOUR_BUFFER, plan);
        return;
    }

    const uint64_t stepKTwoKL1 = stepKTwo * baseK;
    const bool canReduceStepK = isCurrentTwoBufferNotOverK && (stepK == 3UL || stepK == 4UL) &&
                                CanReduceStepKToTwo(qbmmParams, stepKTwoKL1);
    MxL1EstimateParams stepKTwoParams = currentParams;
    if (canReduceStepK) {
        stepKTwoParams = BuildL1EstimateParams(qbmmParams, stepKTwoKL1, baseScaleKL1, currentParams.baseM,
                                               currentParams.baseN);
        if (CanFitL1BufferNum(qbmmParams, stepKTwoParams, qmmv3_tiling_const::L1_FOUR_BUFFER)) {
            MakeMxL1Plan(qbmmParams, stepKTwoParams, qmmv3_tiling_const::L1_FOUR_BUFFER, plan);
            return;
        }
    }

    const bool canUseCurrentThreeBuffer =
        isCurrentTwoBufferNotOverK &&
        IsMte2Bound(qbmmParams,
                    qmmv3_tiling_const::DAV_3510_MAX_HBM_BW_TBPS * qmmv3_tiling_const::MTE2_BW_UTILIZATION,
                    qmmv3_tiling_const::DAV_3510_MAX_L2_BW_TBPS * qmmv3_tiling_const::MTE2_BW_UTILIZATION);
    if (canUseCurrentThreeBuffer &&
        CanFitL1BufferNum(qbmmParams, currentParams, qmmv3_tiling_const::L1_THREE_BUFFER)) {
        MakeMxL1Plan(qbmmParams, currentParams, qmmv3_tiling_const::L1_THREE_BUFFER, plan);
        return;
    }
    if (canReduceStepK && canUseCurrentThreeBuffer &&
        CanFitL1BufferNum(qbmmParams, stepKTwoParams, qmmv3_tiling_const::L1_THREE_BUFFER)) {
        MakeMxL1Plan(qbmmParams, stepKTwoParams, qmmv3_tiling_const::L1_THREE_BUFFER, plan);
        return;
    }
    MakeMxL1Plan(qbmmParams, currentParams, qmmv3_tiling_const::L1_TWO_BUFFER, plan);
}

void TransposeQuantBatchMatMulAswTiling::MakeMxL1Plan(const QuantBatchMatmulInfo& qbmmParams,
                                                      const MxL1EstimateParams& params, uint32_t l1BufferNum,
                                                      MxL1Plan& plan) const
{
    const uint64_t scaleKL1 = l1BufferNum == qmmv3_tiling_const::L1_TWO_BUFFER ?
                                  params.scaleKL1 :
                                  GetFullCoverScaleKL1IfPossible(qbmmParams, params, l1BufferNum);
    plan = {params.kL1, scaleKL1, l1BufferNum};
}

uint64_t TransposeQuantBatchMatMulAswTiling::GetHalfKFallbackScaleKL1(const QuantBatchMatmulInfo& qbmmParams,
                                                                      uint64_t scaleKL1, uint64_t kL1) const
{
    if (scaleKL1 % qmmv3_tiling_const::ESTIMATED_SCALE_K == 0UL) {
        return scaleKL1;
    }
    const uint64_t halfK = ops::CeilDiv(qbmmParams.kSize, 2UL);
    if (scaleKL1 > halfK && scaleKL1 < qbmmParams.kSize) {
        const uint64_t adjustedScaleKL1 = ops::CeilAlign(halfK, kL1);
        scaleKL1 = adjustedScaleKL1 < scaleKL1 ? adjustedScaleKL1 : scaleKL1;
    }
    return scaleKL1;
}

uint64_t TransposeQuantBatchMatMulAswTiling::GetFullCoverScaleKL1IfPossible(
    const QuantBatchMatmulInfo& qbmmParams, const MxL1EstimateParams& params, uint32_t l1BufferNum) const
{
    const uint64_t fullCoverScaleKL1 = ops::CeilAlign(qbmmParams.kSize, params.kL1);
    if (fullCoverScaleKL1 <= params.scaleKL1) {
        return params.scaleKL1;
    }
    MxL1EstimateParams fullCoverParams = params;
    fullCoverParams.scaleKL1 = fullCoverScaleKL1;
    return CalcUsedL1Size(qbmmParams, fullCoverParams, l1BufferNum) <= qbmmL1Size_ ? fullCoverScaleKL1 :
                                                                                     params.scaleKL1;
}

bool TransposeQuantBatchMatMulAswTiling::CanReduceStepKToTwo(const QuantBatchMatmulInfo& qbmmParams,
                                                             uint64_t stepKTwoKL1) const
{
    return AreKInnerAxesAligned(qbmmParams) && IsKInnerKL1AlignedTo256Bytes(qbmmParams, stepKTwoKL1);
}

bool TransposeQuantBatchMatMulAswTiling::CanFitL1BufferNum(const QuantBatchMatmulInfo& qbmmParams,
                                                           const MxL1EstimateParams& params,
                                                           uint32_t l1BufferNum) const
{
    if (l1BufferNum == qmmv3_tiling_const::L1_THREE_BUFFER && !IsTensorapiCapable()) {
        return false;
    }
    return CalcUsedL1Size(qbmmParams, params, l1BufferNum) <= qbmmL1Size_;
}

uint64_t TransposeQuantBatchMatMulAswTiling::CalcUsedL1Size(const QuantBatchMatmulInfo& qbmmParams,
                                                            const MxL1EstimateParams& params,
                                                            uint32_t l1BufferNum) const
{
    const uint64_t scaleGroupSize = GetScaleGroupSize(qbmmParams);
    uint64_t usedL1Size = GetSizeWithDataType(params.baseN * params.kL1, qbmmParams.bDtype) * l1BufferNum;
    usedL1Size += GetSizeWithDataType(params.baseN * ops::CeilDiv(params.scaleKL1, scaleGroupSize),
                                      qbmmParams.scaleDtype) *
                  qmmv3_tiling_const::L1_TWO_BUFFER;
    if (qbmmParams.hasBias) {
        usedL1Size += GetSizeWithDataType(params.baseN, qbmmParams.biasDtype) * qmmv3_tiling_const::L1_TWO_BUFFER;
    }
    usedL1Size += GetSizeWithDataType(params.baseM * params.kL1, qbmmParams.aDtype) * l1BufferNum;
    usedL1Size += GetSizeWithDataType(params.baseM * ops::CeilDiv(params.scaleKL1, scaleGroupSize),
                                      qbmmParams.perTokenScaleDtype) *
                  qmmv3_tiling_const::L1_TWO_BUFFER;
    return usedL1Size;
}

uint64_t TransposeQuantBatchMatMulAswTiling::CalcMxFullKLoadSize(const QuantBatchMatmulInfo& qbmmParams,
                                                                 uint64_t outerSize, ge::DataType dataDtype,
                                                                 ge::DataType scaleDtype) const
{
    const uint64_t kAligned = ops::CeilAlign(qbmmParams.kSize, qmmv3_tiling_const::MXFP_DIVISOR_SIZE);
    const uint64_t scaleK = GetScaleBaseK(qbmmParams, qbmmParams.kSize);
    return GetSizeWithDataType(outerSize * kAligned, dataDtype) +
           GetSizeWithDataType(outerSize * scaleK, scaleDtype);
}

bool TransposeQuantBatchMatMulAswTiling::IsMte2Bound(const QuantBatchMatmulInfo& qbmmParams, double gmBandwidthTbps,
                                                     double l2BandwidthTbps) const
{
    const uint64_t usedCoreNum = CalQbmmUsedCoreNum(qbmmAicNum_);
    if (gmBandwidthTbps <= 0.0 || l2BandwidthTbps <= 0.0 || runInfo_.baseM == 0UL || runInfo_.baseN == 0UL ||
        usedCoreNum == 0UL) {
        return false;
    }
    if (!AreOperandInnerAxesAligned(qbmmParams)) {
        return true;
    }
    return EstimateMte2TimeUs(qbmmParams, gmBandwidthTbps, l2BandwidthTbps) > EstimateMacTimeUs(qbmmParams);
}

double TransposeQuantBatchMatMulAswTiling::EstimateMte2TimeUs(const QuantBatchMatmulInfo& qbmmParams,
                                                              double gmBandwidthTbps, double l2BandwidthTbps) const
{
    const double singleRoundABytes = static_cast<double>(CalcMxFullKLoadSize(
        qbmmParams, qbmmParams.mSize, qbmmParams.aDtype, qbmmParams.perTokenScaleDtype));
    const double singleRoundBBytes = static_cast<double>(
        CalcMxFullKLoadSize(qbmmParams, qbmmParams.nSize, qbmmParams.bDtype, qbmmParams.scaleDtype));
    const double singleRoundBiasBytes =
        qbmmParams.hasBias ? static_cast<double>(GetSizeWithDataType(qbmmParams.nSize, qbmmParams.biasDtype)) : 0.0;
    const uint64_t mBlockCnt = ops::CeilDiv(qbmmParams.mSize, runInfo_.baseM);
    const uint64_t nBlockCnt = ops::CeilDiv(qbmmParams.nSize, runInfo_.baseN);
    const uint64_t batchCount = std::max<uint64_t>(1UL, qbmmParams.batchC);
    const uint64_t aLoadCount = batchCount * nBlockCnt;
    const uint64_t bLoadCount = batchCount * mBlockCnt;
    const uint64_t biasLoadCount = qbmmParams.hasBias ? batchCount * mBlockCnt : 0UL;
    const uint64_t aGmLoadCount = std::min(aLoadCount, std::max<uint64_t>(1UL, qbmmParams.batchA));
    const uint64_t bGmLoadCount = std::min(bLoadCount, std::max<uint64_t>(1UL, qbmmParams.batchB));
    const uint64_t biasGmLoadCount = std::min(biasLoadCount, std::max<uint64_t>(1UL, qbmmParams.batchBias));
    const double gmLoadBytes = singleRoundABytes * static_cast<double>(aGmLoadCount) +
                               singleRoundBBytes * static_cast<double>(bGmLoadCount) +
                               singleRoundBiasBytes * static_cast<double>(biasGmLoadCount);
    const double l2LoadBytes = singleRoundABytes * static_cast<double>(aLoadCount - aGmLoadCount) +
                               singleRoundBBytes * static_cast<double>(bLoadCount - bGmLoadCount) +
                               singleRoundBiasBytes * static_cast<double>(biasLoadCount - biasGmLoadCount);
    return gmLoadBytes / (gmBandwidthTbps * qmmv3_tiling_const::BYTES_PER_US_PER_TBPS) +
           l2LoadBytes / (l2BandwidthTbps * qmmv3_tiling_const::BYTES_PER_US_PER_TBPS);
}

double TransposeQuantBatchMatMulAswTiling::EstimateMacTimeUs(const QuantBatchMatmulInfo& qbmmParams) const
{
    const uint64_t alignedM = ops::CeilAlign(qbmmParams.mSize, qmmv3_tiling_const::CUBE_BLOCK);
    const uint64_t alignedN = ops::CeilAlign(qbmmParams.nSize, qmmv3_tiling_const::CUBE_BLOCK);
    const uint64_t alignedK = ops::CeilAlign(qbmmParams.kSize, qmmv3_tiling_const::MXFP_DIVISOR_SIZE);
    const uint64_t batchCount = std::max<uint64_t>(1UL, qbmmParams.batchC);
    const double totalMacs = static_cast<double>(batchCount) * static_cast<double>(alignedM) *
                             static_cast<double>(alignedN) * static_cast<double>(alignedK);
    const double macsPerCycle =
        static_cast<double>(GetShapeWithDataType(qmmv3_tiling_const::B8_CUBE_MACS_PER_CYCLE, qbmmParams.aDtype));
    return totalMacs / static_cast<double>(CalQbmmUsedCoreNum(qbmmAicNum_)) / macsPerCycle /
           qmmv3_tiling_const::DAV_3510_CUBE_FREQ_MHZ;
}

bool TransposeQuantBatchMatMulAswTiling::AreOperandInnerAxesAligned(const QuantBatchMatmulInfo& qbmmParams) const
{
    const uint64_t aInnerAxis = qbmmParams.transA ? qbmmParams.mSize : qbmmParams.kSize;
    const uint64_t bInnerAxis = qbmmParams.transB ? qbmmParams.kSize : qbmmParams.nSize;
    const uint64_t aInnerAxisBytes = GetSizeWithDataType(aInnerAxis, qbmmParams.aDtype);
    const uint64_t bInnerAxisBytes = GetSizeWithDataType(bInnerAxis, qbmmParams.bDtype);
    return aInnerAxisBytes % qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE == 0UL &&
           bInnerAxisBytes % qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE == 0UL;
}

bool TransposeQuantBatchMatMulAswTiling::AreKInnerAxesAligned(const QuantBatchMatmulInfo& qbmmParams) const
{
    const uint64_t aKBytes = GetSizeWithDataType(qbmmParams.kSize, qbmmParams.aDtype);
    const uint64_t bKBytes = GetSizeWithDataType(qbmmParams.kSize, qbmmParams.bDtype);
    const bool isAInnerKAligned =
        qbmmParams.transA || aKBytes % qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE == 0UL;
    const bool isBInnerKAligned =
        !qbmmParams.transB || bKBytes % qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE == 0UL;
    return isAInnerKAligned && isBInnerKAligned;
}

bool TransposeQuantBatchMatMulAswTiling::IsKInnerKL1AlignedTo256Bytes(const QuantBatchMatmulInfo& qbmmParams,
                                                                      uint64_t kL1) const
{
    const uint64_t aKL1Bytes = GetSizeWithDataType(kL1, qbmmParams.aDtype);
    const uint64_t bKL1Bytes = GetSizeWithDataType(kL1, qbmmParams.bDtype);
    const bool isAInnerKAligned =
        qbmmParams.transA || aKL1Bytes % qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 == 0UL;
    const bool isBInnerKAligned =
        !qbmmParams.transB || bKL1Bytes % qmmv3_tiling_const::BASIC_BLOCK_SIZE_256 == 0UL;
    return isAInnerKAligned && isBInnerKAligned;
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
    if (isMxScale) {
        // 950/960 共用 Blaze MX kernel，两架构都消费 scaleKL1，不可按 npuArch 隔离写入；
        // 未走 qbmm L1 tiling 时兜底值必须等于 kL1（scaleFactor=1），直接引用基类写入的
        // tilingData.kL1，避免重复推导公式与基类 kL1 的 min+钳4 定义产生偏差。
        tilingData.scaleKL1 = isMxL1Tiled_ ? scaleKL1_ : tilingData.kL1;
    }
    if (isMxTailWindowed_) {
        tilingData.matMulTilingData.mTailCnt = mTailTile_;
        tilingData.matMulTilingData.nTailCnt = nTailTile_;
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
