/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_iterbatch_basicapi_tiling.cpp
 * \brief
 */

#include "batch_matmul_v3_iterbatch_basicapi_tiling.h"
#include "batch_matmul_v3_common_advanced.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"

namespace {
using namespace optiling;
using namespace optiling::matmul_v3_advanced;
// ------------------------------ GetL0C2OutFlag -------------------------------------------//
MatMulV3L0C2Out GetL0C2OutFlagDefault(const MatmulV3CompileInfo& /* compileInfo */, const MatMulV3Args& /* args */)
{
    return MatMulV3L0C2Out::ON_THE_FLY;
}

MatMulV3L0C2Out GetL0C2OutFlagDav3510(const MatmulV3CompileInfo& compileInfo, const MatMulV3Args& args)
{
    if (args.nValue * args.bDtypeSize > BASIC_BLOCK_SIZE_256 &&
        args.nValue % (BASIC_BLOCK_SIZE_256 / args.bDtypeSize) != 0 &&
        compileInfo.aivNum == (compileInfo.aicNum * NUM_TWO)) {
        return MatMulV3L0C2Out::ND_FIXPIPE_1_2;
    }
    return MatMulV3L0C2Out::ON_THE_FLY;
}

using GetL0C2OutFlagFunc = MatMulV3L0C2Out (*)(const MatmulV3CompileInfo&, const MatMulV3Args&);

const static std::map<NpuArch, GetL0C2OutFlagFunc> GetL0C2OutFlagFuncMap = {
    {NpuArch::DAV_3510, GetL0C2OutFlagDav3510},
};
} // namespace

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBasicApiTiling, DAV_3510, ITER_BATCH_BASICAPI);

// supportMmadS8S4平台
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBasicApiTiling, DAV_RESV, ITER_BATCH_BASICAPI);

MatMulV3L0C2Out BatchMatMulV3IterBatchBasicApiTiling::GetL0C2OutFlag() const
{
    auto iter = (GetL0C2OutFlagFuncMap.find(compileInfo_.npuArch) == GetL0C2OutFlagFuncMap.end()) ?
                    GetL0C2OutFlagDefault :
                    GetL0C2OutFlagFuncMap.at(compileInfo_.npuArch);
    return iter(compileInfo_, args_);
}

uint64_t BatchMatMulV3IterBatchBasicApiTiling::GetTilingKey() const
{
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetBatchModel(MatMulV3BatchModel::SINGLE_BIAS_MODEL)
        .SetL0C2Out(l0C2Out_)
        .SetApiLevel(apiLevel_)
        .GetTilingKey();
}

// DAV_RESV当前只支持基础API；非连续B(3D非连续transpose)仅基础API支持；后融合场景不支持TensorAPI
void BatchMatMulV3IterBatchBasicApiTiling::CheckTensorApiSupport()
{
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    bool isNonContiguousB = IsInputNonContiguousTranspose(context_, 1UL);
    apiLevel_ = (args_.isAvoidTensorApi || isNonContiguousB || compileInfo_.npuArch == NpuArch::DAV_RESV ||
                 !isBatchMatmul) ?
                    MatMulV3ApiLevel::BASIC_LEVEL :
                    MatMulV3ApiLevel::TENSOR_LEVEL;
}

bool BatchMatMulV3IterBatchBasicApiTiling::IsCapable()
{
    planKind_ = PlanKind::NONE;
    caseATile_ = {};
    caseCPlan_ = {};
    if (compileInfo_.aicNum == 0 || batchInfo_->batchC == 0 || args_.mValue == 0 || args_.nValue == 0 ||
        args_.kValue == 0) {
        return false;
    }
    if (TryFullInput()) {
        planKind_ = PlanKind::FULL_INPUT;
        return true;
    }
    // A failed full-input probe may already have selected a Case A tile.
    caseATile_ = {};
    if (TryCaseC()) {
        planKind_ = PlanKind::CASE_C;
        return true;
    }
    return false;
}

bool BatchMatMulV3IterBatchBasicApiTiling::TryCaseC()
{
    caseCPlan_ = {};
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 || compileInfo_.aicNum > UINT32_MAX ||
        strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0 || args_.isAvoidTensorApi || args_.isATrans ||
        args_.isBTrans || args_.hasBias || args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND ||
        args_.outFormat != ge::FORMAT_ND || (args_.aType != ge::DT_FLOAT16 && args_.aType != ge::DT_BF16) ||
        args_.aType != args_.bType || args_.aType != args_.cType || IsInputNonContiguousTranspose(context_, 0UL) ||
        IsInputNonContiguousTranspose(context_, 1UL)) {
        return false;
    }
    if (batchInfo_->batchA != batchInfo_->batchB || batchInfo_->batchA != batchInfo_->batchC ||
        batchInfo_->batchA0 != batchInfo_->batchB0 || batchInfo_->batchA1 != batchInfo_->batchB1 ||
        batchInfo_->batchA2 != batchInfo_->batchB2 || batchInfo_->batchA3 != batchInfo_->batchB3) {
        return false;
    }
    const IterBatchCaseCCapacity caps{compileInfo_.l1Size, compileInfo_.l0ASize, compileInfo_.l0BSize,
                                      compileInfo_.l0CSize, static_cast<uint32_t>(compileInfo_.aicNum)};
    return SelectIterBatchCaseCPlan(batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, caps, caseCPlan_);
}

bool BatchMatMulV3IterBatchBasicApiTiling::TryFullInput()
{
    caseATile_ = {};
    OP_LOGI(args_.opName,
            "[iterbatch_case_a_v1] probe: node=%s B=%lu M=%lu K=%lu N=%lu arch=%d aicNum=%lu "
            "types(A,B,C)=(%d,%d,%d) formats(A,B,C)=(%d,%d,%d) trans(A,B)=(%d,%d) bias=%d",
            context_->GetNodeType(), static_cast<unsigned long>(batchInfo_->batchC),
            static_cast<unsigned long>(args_.mValue), static_cast<unsigned long>(args_.kValue),
            static_cast<unsigned long>(args_.nValue), static_cast<int>(compileInfo_.npuArch),
            static_cast<unsigned long>(compileInfo_.aicNum),
            static_cast<int>(args_.aType), static_cast<int>(args_.bType), static_cast<int>(args_.cType),
            static_cast<int>(args_.aFormat), static_cast<int>(args_.bFormat), static_cast<int>(args_.outFormat),
            static_cast<int>(args_.isATrans), static_cast<int>(args_.isBTrans), static_cast<int>(args_.hasBias));
    if (IsInputNonContiguousTranspose(context_, 0UL)) {
        OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: non-contiguous transpose A");
        return false;
    }
    if (args_.aFormat == ge::FORMAT_FRACTAL_NZ || args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: NZ input format");
        return false;
    }
    if (batchInfo_->batchBias > 1UL) {
        OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: batchBias=%lu exceeds 1",
                static_cast<unsigned long>(batchInfo_->batchBias));
        return false;
    }
    bool isNotEqualBatch = batchInfo_->batchA0 != batchInfo_->batchB0 || batchInfo_->batchA1 != batchInfo_->batchB1 ||
                           batchInfo_->batchA2 != batchInfo_->batchB2 || batchInfo_->batchA3 != batchInfo_->batchB3;
    if (isNotEqualBatch) {
        OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: unequal batch dimensions between A and B");
        return false;
    }
    const bool isSingleBatchPerCore = batchInfo_->batchC <= compileInfo_.aicNum;
    const bool isSupportedSingleBatchType =
        (args_.aType == ge::DT_FLOAT16 || args_.aType == ge::DT_BF16) &&
        args_.aType == args_.bType && args_.aType == args_.cType;
    if (isSingleBatchPerCore) {
        // Extend equal-batch IterBatch to homogeneous FP16/BF16 ND single-batch cases on DAV_3510.
        // Tensor Case A uses one retained input set; Basic/MIX keep double buffering.
        if (compileInfo_.npuArch != NpuArch::DAV_3510 ||
            strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0 ||
            !isSupportedSingleBatchType ||
            args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND ||
            args_.isATrans || args_.isBTrans || args_.hasBias ||
            batchInfo_->batchC == 0UL || args_.mValue == 0UL || args_.nValue == 0UL || args_.kValue == 0UL) {
            OP_LOGI(args_.opName,
                    "[iterbatch_case_a_v1] reject: single-batch eligibility; "
                    "archOk=%d nodeOk=%d typesOk=%d formatsOk=%d transOk=%d biasOk=%d shapeOk=%d",
                    static_cast<int>(compileInfo_.npuArch == NpuArch::DAV_3510),
                    static_cast<int>(strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0),
                    static_cast<int>(isSupportedSingleBatchType),
                    static_cast<int>(args_.aFormat == ge::FORMAT_ND && args_.bFormat == ge::FORMAT_ND &&
                                     args_.outFormat == ge::FORMAT_ND),
                    static_cast<int>(!args_.isATrans && !args_.isBTrans), static_cast<int>(!args_.hasBias),
                    static_cast<int>(batchInfo_->batchC != 0UL && args_.mValue != 0UL &&
                                     args_.nValue != 0UL && args_.kValue != 0UL));
            return false;
        }
    }
    // when fp16 or (fp32 and m,k), m align to 16; when fp32 and k,m, m align to 8 * 2 for frac combine in loadtol0a
    alignMValue_ = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    alignKValue_ = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    // when fp16 or (fp32 and n,k), m align to 16; when fp32 and k,n, n align to 8 * 2 for frac combine in loadtol0b
    alignNValue_ = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignBiasSize = 0UL;
    if (args_.hasBias) {
        alignBiasSize = alignNValue_ * GetSizeByDataType(args_.biasType);
    }
    // Case A retains one complete input set and imports disjoint K slabs.
    // Basic API and MIX paths keep their existing two-slot L1 requirement.
    const bool usesCaseAEvents = isSingleBatchPerCore && !args_.isAvoidTensorApi &&
        !IsInputNonContiguousTranspose(context_, 1UL) && GetL0C2OutFlag() == MatMulV3L0C2Out::ON_THE_FLY;
    // Never relax L1 buffering unless the local kernel has a valid plan. Keep
    // dimensions wide until the planner validates the instruction field limits.
    if (usesCaseAEvents &&
        !SelectIterBatchCaseATile(args_.mValue, args_.nValue, args_.kValue,
                                 compileInfo_.l0ASize, compileInfo_.l0BSize, compileInfo_.l0CSize, caseATile_)) {
        OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: no legal events-k1 tile");
        return false;
    }
    const uint64_t l1Slots = usesCaseAEvents ? 1UL : DB_SIZE;
    if (((alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize) * l1Slots >
        compileInfo_.l1Size) {
        OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: L1 required=%lu available=%lu bytes",
                static_cast<unsigned long>(
                    ((alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize) *
                    l1Slots),
                static_cast<unsigned long>(compileInfo_.l1Size));
        return false;
    }

    iterBatchL0A_ = ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE, alignMValue_ * alignKValue_ * args_.aDtypeSize);
    iterBatchL0B_ = ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE, alignKValue_ * alignNValue_ * args_.aDtypeSize);
    iterBatchL0C_ = ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE, alignMValue_ * alignNValue_ * DATA_SIZE_FP32);
    iterBatchL1_ = ops::FloorDiv(
        compileInfo_.l1Size / l1Slots,
        (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize);
    l0CanLoadBatch_ = (std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_}) >= 1UL);
    if (args_.hasBias) {
        uint64_t iterBatchBiasBt = ops::FloorDiv(compileInfo_.btSize / DB_SIZE, alignNValue_ * DATA_SIZE_FP32);
        l0CanLoadBatch_ = l0CanLoadBatch_ && (iterBatchBiasBt >= 1UL);
    }
    constexpr static double defaultBalanceOfBatch = 0.8;
    // A single-batch core uses iterBatchL1 == 1; grouping by L1 capacity would
    // underestimate its balance, especially when fewer batches than cores are active.
    if (!l0CanLoadBatch_ && !isSingleBatchPerCore) {
        // if l0 can not load multi part of batch, cal to avoid formulate unbalance issue.
        double avgIterBatch = static_cast<double>(batchInfo_->batchC) / static_cast<double>(compileInfo_.aicNum);
        double actualMaxIterBatch = static_cast<double>(ops::CeilDiv(ops::CeilDiv(batchInfo_->batchC, iterBatchL1_),
                                                                     compileInfo_.aicNum) *
                                                        iterBatchL1_); // calculate one of the core load max batch
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch; // calculate fb rate of batch
        if (balanceRateOfBatch < defaultBalanceOfBatch) {              // balance of batch lower than 0.8
            OP_LOGI(args_.opName, "[iterbatch_case_a_v1] reject: balanceRate=%f below threshold=%f",
                    balanceRateOfBatch, defaultBalanceOfBatch);
            return false;
        }
    }
    OP_LOGI(args_.opName, "Enter BatchMatmul basicapi iterbatch module.");
    OP_LOGI(args_.opName, "[iterbatch_case_a_v1] accept: singleBatchPerCore=%d l0CanLoadBatch=%d",
            static_cast<int>(isSingleBatchPerCore), static_cast<int>(l0CanLoadBatch_));
    return true;
}

uint64_t BatchMatMulV3IterBatchBasicApiTiling::GetNumBlocks() const
{
    return planKind_ == PlanKind::CASE_C ? caseCPlan_.blocks : compileInfo_.aicNum;
}

ge::graphStatus BatchMatMulV3IterBatchBasicApiTiling::DoOpTiling()
{
    if (planKind_ == PlanKind::NONE) {
        return ge::GRAPH_FAILED;
    }
    if (planKind_ == PlanKind::CASE_C) {
        runInfo_.iterBatchL1 = runInfo_.iterBatchL0 = 1;
        runInfo_.innerBatch = 0;
        runInfo_.baseM = caseCPlan_.baseM;
        runInfo_.baseN = caseCPlan_.baseN;
        runInfo_.baseK = caseCPlan_.baseK;
        apiLevel_ = MatMulV3ApiLevel::TENSOR_LEVEL;
        l0C2Out_ = MatMulV3L0C2Out::ON_THE_FLY;
        OP_LOGI(args_.opName, "[iterbatch_case_c_v1] kernel_plan=resident_stream mode=%u blocks=%u kL1=%u",
                static_cast<uint32_t>(caseCPlan_.mode), caseCPlan_.blocks, caseCPlan_.kL1);
        return ge::GRAPH_SUCCESS;
    }
    if (caseATile_.baseK != 0) {
        // IsCapable already validated the complete Case A route and capacities.
        // Avoid calculating an unused legacy tile and repeating eligibility checks.
        runInfo_.iterBatchL1 = runInfo_.iterBatchL0 = 1;
        runInfo_.innerBatch = 0;
        runInfo_.baseM = caseATile_.baseM;
        runInfo_.baseN = caseATile_.baseN;
        runInfo_.baseK = caseATile_.baseK;
        apiLevel_ = MatMulV3ApiLevel::TENSOR_LEVEL;
        l0C2Out_ = MatMulV3L0C2Out::ON_THE_FLY;
        OP_LOGI(args_.opName,
                "[iterbatch_case_a_v1] kernel_plan=events_k1 baseM=%u baseN=%u baseK=%u kSegments=%lu",
                caseATile_.baseM, caseATile_.baseN, caseATile_.baseK,
                static_cast<unsigned long>(ops::CeilDiv(args_.kValue, uint64_t(caseATile_.baseK))));
        return ge::GRAPH_SUCCESS;
    }
    constexpr uint64_t mmadCount = 8UL;            // cube count which will cause issuequene
    constexpr uint64_t fullCopySize = 64 * 1024UL; // datasize moving once which can use full of bandwith
    if (mmadCount * (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize > fullCopySize) {
        runInfo_.iterBatchL1 = std::min(
            {iterBatchL1_, mmadCount, ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum)});
        runInfo_.iterBatchL0 = std::max(
            std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1, mmadCount}), 1UL);
    } else {
        runInfo_.iterBatchL1 = std::min({iterBatchL1_, ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum)});
        runInfo_.iterBatchL0 = std::max(std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1}),
                                        1UL);
    }

    // transpose
    auto mat2ViewShape = context_->GetInputShape(1)->GetOriginShape();
    // 特殊处理3D非连续场景
    if (IsInputNonContiguousTranspose(context_, 1UL)) {
        const size_t mat2DimNum = mat2ViewShape.GetDimNum();
        size_t innerBatch = 0;
        innerBatch = mat2ViewShape[mat2DimNum - NUM_THREE];
        size_t upperBound = std::min(innerBatch, runInfo_.iterBatchL1);
        size_t iterBatchL1 = 1;
        for (size_t x = upperBound; x >= 1; --x) {
            if (innerBatch % x == 0) {
                iterBatchL1 = x;
                break;
            }
        }
        runInfo_.iterBatchL1 = iterBatchL1;
        runInfo_.innerBatch = innerBatch;
        runInfo_.iterBatchL0 = std::max(
            std::min({iterBatchL0A_, iterBatchL0C_, runInfo_.iterBatchL0, runInfo_.iterBatchL1}), 1UL);
    }

    if (l0CanLoadBatch_) { // l0 can load multi batch, baseM,N,K equals to aligned ori m,n,k
        runInfo_.baseM = alignMValue_;
        runInfo_.baseN = alignNValue_;
        runInfo_.baseK = alignKValue_;
    } else { // l0 cannot load multi batch, adjust baseM, baseN, baseK for l0
        // adjust basic block by l0a/l0b shape, choice small side of small matrix
        if ((alignMValue_ < alignNValue_) && (alignMValue_ > alignKValue_)) { // fix K from mat A, adjust m,n
            runInfo_.baseK = alignKValue_;
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
        } else if ((alignMValue_ < alignNValue_) && (alignMValue_ <= alignKValue_)) { // fix M from mat A, adjust K,N
            runInfo_.baseM = alignMValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseM),
                                      alignKValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ > alignKValue_)) { // fix K from mat B, adjust M,N
            runInfo_.baseK = alignKValue_;
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ <= alignKValue_)) { // fix N from mat B, adjust M,K
            runInfo_.baseN = alignNValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseN),
                                      alignKValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
        }
        // baseN满足C2大小
        if (args_.hasBias) {
            runInfo_.baseN = std::min(runInfo_.baseN, compileInfo_.btSize / DB_SIZE / DATA_SIZE_FP32);
        }
        // adjust basic block by l0c shape
        if (runInfo_.baseM >= runInfo_.baseN) {
            runInfo_.baseM = std::min(runInfo_.baseM,
                                      ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR, runInfo_.baseN));
        } else {
            runInfo_.baseN = std::min(runInfo_.baseN,
                                      ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR, runInfo_.baseM));
        }
        runInfo_.baseM = ops::FloorAlign(std::max(runInfo_.baseM, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseN = ops::FloorAlign(std::max(runInfo_.baseN, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseK = ops::FloorAlign(std::max(runInfo_.baseK, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
    }

    // enable Fixpipe optimization
    l0C2Out_ = GetL0C2OutFlag();

    CheckTensorApiSupport();

    OP_LOGI(args_.opName, "In IterBatchBasicApi module, temp iterBatchL0A is %lu, temp iterBatchL0B is %lu, \
            temp iterBatchL0C is %lu, temp iterBatchL1 is %lu, after calculation actual runInfo_.iterBatchL0 is %lu, \
            runInfo_.iterBatchL1 is %lu, runInfo_.baseM is %lu, runInfo_.baseN is %lu",
            iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_, runInfo_.iterBatchL0, runInfo_.iterBatchL1,
            runInfo_.baseM, runInfo_.baseN);
    return ge::GRAPH_SUCCESS;
}

bool BatchMatMulV3IterBatchBasicApiTiling::UsesExtendedTiling() const
{
    return apiLevel_ == MatMulV3ApiLevel::TENSOR_LEVEL && !args_.isATrans && !args_.isBTrans &&
           l0C2Out_ == MatMulV3L0C2Out::ON_THE_FLY;
}

ge::graphStatus BatchMatMulV3IterBatchBasicApiTiling::GetTilingData(TilingResult& tiling) const
{
    if (planKind_ == PlanKind::NONE) {
        return ge::GRAPH_FAILED;
    }
    if (!UsesExtendedTiling()) {
        return GetTilingDataImpl<BatchMatMulV3IterBatchBasicTilingData>(tiling);
    }
    try {
        auto data = std::make_shared<BatchMatMulV3IterBatchTilingData>();
        const auto status = GetTilingDataProcess(data->basic);
        if (status != ge::GRAPH_SUCCESS) {
            return status;
        }
        if (planKind_ == PlanKind::CASE_C) {
            data->mode = static_cast<uint32_t>(caseCPlan_.mode);
            data->kL1 = caseCPlan_.kL1;
            data->streamPanel = case_c_detail::IsAResident(caseCPlan_) ? caseCPlan_.panelN : caseCPlan_.panelM;
            data->residentPrefetch = caseCPlan_.residentPrefetch;
            // Preserve the ASC Case C cached-input policy.
            data->basic.l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
        }
        tiling.tilingData = data;
        tiling.tilingDataSize = sizeof(BatchMatMulV3IterBatchTilingData);
    } catch (const std::bad_alloc&) {
        OP_LOGE(args_.opName, "Failed to allocate IterBatch tiling data");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace batch_matmul_v3_advanced
} // namespace optiling
