/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/union_sparse_gen_tiling_data.h"
#include "../union_sparse_gen_contract.h"
#include "../union_sparse_gen_dfx.h"
#include "../../op_kernel/arch22/union_sparse_gen_tiling_key.h"
#include "../../op_kernel/arch22/union_sparse_gen_membership_plan.h"

namespace optiling {
namespace {
constexpr const char* kOpName = "UnionSparseGen";
constexpr int64_t kRequiredBlockX = 1;
constexpr uint64_t kReservedUbBytes = 64U * 1024U;
constexpr uint64_t kBlockMaskUbBytes = 8U * 1024U;
constexpr int64_t kBlockMaskBufferCount = 2;
constexpr int64_t kDefaultThreadNum = 512;
constexpr int64_t kWorkspaceAlign = 512;

bool ProductFitsInt32(std::initializer_list<int64_t> factors)
{
    constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
    int64_t product = 1;
    for (int64_t factor : factors) {
        if (factor < 0 || (factor != 0 && product > kInt32Max / factor)) {
            return false;
        }
        product *= factor;
    }
    return product <= kInt32Max;
}

ge::graphStatus GetAttrInt(const gert::TilingContext* context, size_t index, const char* attrName, int64_t& value)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* attr = attrs->GetAttrPointer<int64_t>(index);
    if (attr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, attrName);
        return ge::GRAPH_FAILED;
    }
    value = *attr;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateInputs(const gert::TilingContext* context, int64_t blockX, int64_t blockY, int64_t unionSize,
                               int64_t maskType, int64_t capacity, int64_t numGroups, int64_t maxLogicalBlocks)
{
    const auto* lengthAttrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, lengthAttrs);
    const auto* maxQ = lengthAttrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kMaxQ);
    const auto* maxKv = lengthAttrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kMaxKv);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxQ);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxKv);
    constexpr size_t ranks[] = {3, 2, 1, 1, 1, 1};
    for (size_t i = 0; i < 6; ++i) {
        const auto* desc = i >= 2 ? context->GetOptionalInputDesc(i) : context->GetInputDesc(i);
        if (i >= 2 && desc == nullptr) {
            continue;
        }
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        const auto* shape = i >= 2 ? context->GetOptionalInputShape(i) : context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const auto dtype = (i == 2 || i == 3) ? ge::DT_INT64 : ge::DT_INT32;
        if (desc->GetDataType() != dtype || shape->GetStorageShape().GetDimNum() != ranks[i]) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                kOpName, UnionSparseGenDfx::kInputNames[i],
                (i == 2 || i == 3 ? "expected DT_INT64 rank " : "expected DT_INT32 rank ") + std::to_string(ranks[i]) +
                    ", got " + UnionSparseGenDfx::ShapeText(shape->GetStorageShape()));
            return ge::GRAPH_FAILED;
        }
    }
    const auto* sparseShape = context->GetInputShape(0);
    const auto* countShape = context->GetInputShape(1);
    const auto* qShape = context->GetOptionalInputShape(2);
    const auto* kvShape = context->GetOptionalInputShape(3);
    const auto* usedQShape = context->GetOptionalInputShape(4);
    const auto* usedKvShape = context->GetOptionalInputShape(5);
    if ((qShape == nullptr && usedQShape == nullptr) || (kvShape == nullptr && usedKvShape == nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "cuSqlenQ,seqUsedQ,cuSqlenKv,seqUsedKv",
                                                 "fixed Q requires seqUsedQ; KV requires cuSqlenKv or seqUsedKv");
        return ge::GRAPH_FAILED;
    }
    const auto& sd = sparseShape->GetStorageShape();
    const auto& cd = countShape->GetStorageShape();
    int64_t batch = 0;
    if (!UnionSparseGenContract::InputFits(sd.GetDim(0), sd.GetDim(1), sd.GetDim(2)) ||
        !UnionSparseGenContract::LengthGeometry(sd.GetDim(1), qShape ? qShape->GetStorageShape().GetDim(0) : -1,
                                                usedQShape ? usedQShape->GetStorageShape().GetDim(0) : -1, *maxQ,
                                                *maxKv, batch)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "cuSqlenQ,seqUsedQ,T",
                                                 "invalid input bytes or prefix/fixed-slot batch geometry");
        return ge::GRAPH_FAILED;
    }
    if (cd.GetDim(0) != sd.GetDim(0) || cd.GetDim(1) != sd.GetDim(1)) {
        OP_LOGE_FOR_INVALID_SHAPE(kOpName, "sparseBlockCount", UnionSparseGenDfx::ShapeText(cd), "[H,T]");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 2; i < 6; ++i) {
        const auto* shape = context->GetOptionalInputShape(i);
        const int64_t expected = i < 4 ? batch + 1 : batch;
        if (shape != nullptr && shape->GetStorageShape().GetDim(0) != expected) {
            OP_LOGE_FOR_INVALID_SHAPE(kOpName, UnionSparseGenDfx::kInputNames[i],
                                      UnionSparseGenDfx::ShapeText(shape->GetStorageShape()),
                                      "[" + std::to_string(expected) + "]");
            return ge::GRAPH_FAILED;
        }
    }
    if (blockX != kRequiredBlockX || blockY != 128 || unionSize != 8 ||
        !UnionSparseGenContract::SupportsMask(maskType)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "blockX,blockY,unionSize,maskType",
                                                 "actual=" + std::to_string(blockX) + "," + std::to_string(blockY) +
                                                     "," + std::to_string(unionSize) + "," + std::to_string(maskType) +
                                                     "; expected 1,128,8,maskType=0/1");
        return ge::GRAPH_FAILED;
    }
    if ((batch == 0 && numGroups != 0) || numGroups < 0 || maxLogicalBlocks <= 0 || capacity <= 0 ||
        sd.GetDim(2) <= 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "totalqUnionNum,maxLogicalBlocks,capacity,K",
                                                 "actual=" + std::to_string(numGroups) + "," +
                                                     std::to_string(maxLogicalBlocks) + "," + std::to_string(capacity) +
                                                     "," + std::to_string(sd.GetDim(2)) + "; expected >=0,>0,>0,>0");
        return ge::GRAPH_FAILED;
    }
    if (capacity > std::numeric_limits<int64_t>::max() / blockY) {
        OP_LOGE_FOR_INVALID_VALUE(kOpName, "capacity", std::to_string(capacity), "capacity*blockY <= INT64_MAX");
        return ge::GRAPH_FAILED;
    }
    if (maxLogicalBlocks > std::numeric_limits<int32_t>::max()) {
        OP_LOGE_FOR_INVALID_VALUE(kOpName, "maxLogicalBlocks", std::to_string(maxLogicalBlocks), "[1,INT32_MAX]");
        return ge::GRAPH_FAILED;
    }
    const auto* contractAttrs = context->GetAttrs();
    const auto* residual = contractAttrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kResidual);
    const auto* layout = contractAttrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kLayout);
    const auto* sorted = contractAttrs->GetAttrPointer<bool>(UnionSparseGenContract::kSorted);
    int64_t expectedCapacity = 0;
    if (residual == nullptr || layout == nullptr || sorted == nullptr ||
        !UnionSparseGenContract::SupportsSpec(blockX, blockY, unionSize, maskType, *layout, *sorted, *residual) ||
        !UnionSparseGenContract::Capacity(sd.GetDim(2), unionSize, maxLogicalBlocks, *residual, expectedCapacity) ||
        capacity != expectedCapacity ||
        !UnionSparseGenContract::OutputFits(sd.GetDim(0), numGroups, capacity, blockY)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "length/layout/capacity contract",
            "layoutSparsePattern=" + (layout ? std::to_string(*layout) : "absent") + ", residualBlockMode=" +
                (residual ? std::to_string(*residual) : "absent") + ", capacity=" + std::to_string(capacity) +
                ", H=" + std::to_string(sd.GetDim(0)) + ", G=" + std::to_string(numGroups) +
                ", K=" + std::to_string(sd.GetDim(2)) + ", W=" + std::to_string(unionSize) +
                ", Lmax=" + std::to_string(maxLogicalBlocks) + ", Y=" + std::to_string(blockY) +
                "; expected Y=128, W=8, layout=4, sorted=true, residual=0, capacity=min(W*(K+residual),Lmax), "
                "int64-safe bytes");
        return ge::GRAPH_FAILED;
    }
    const auto* unionOutput = context->GetOutputShape(0);
    const auto* countOutput = context->GetOutputShape(1);
    const auto* maskOutput = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, unionOutput);
    OP_CHECK_NULL_WITH_CONTEXT(context, countOutput);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskOutput);
    if (unionOutput->GetStorageShape().GetDimNum() != 3 || unionOutput->GetStorageShape().GetDim(0) != sd.GetDim(0) ||
        unionOutput->GetStorageShape().GetDim(1) != numGroups || unionOutput->GetStorageShape().GetDim(2) != capacity ||
        countOutput->GetStorageShape().GetDimNum() != 2 || countOutput->GetStorageShape().GetDim(0) != sd.GetDim(0) ||
        countOutput->GetStorageShape().GetDim(1) != numGroups || maskOutput->GetStorageShape().GetDimNum() != 3 ||
        maskOutput->GetStorageShape().GetDim(0) != sd.GetDim(0) ||
        maskOutput->GetStorageShape().GetDim(1) != numGroups ||
        maskOutput->GetStorageShape().GetDim(2) != capacity * blockY) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "output shapes",
            "unionSparseIdx=" + UnionSparseGenDfx::ShapeText(unionOutput->GetStorageShape()) +
                ", unionSparseCount=" + UnionSparseGenDfx::ShapeText(countOutput->GetStorageShape()) +
                ", exactMask=" + UnionSparseGenDfx::ShapeText(maskOutput->GetStorageShape()) +
                "; expected [H,G,U], [H,G], [H,G,U*Y] with H=" + std::to_string(sd.GetDim(0)) + ", G=" +
                std::to_string(numGroups) + ", U=" + std::to_string(capacity) + ", Y=" + std::to_string(blockY));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus TilingUnionSparseGen(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* blockShape = attrs->GetListInt(UnionSparseGenContract::kBlockShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockShape);
    if (!UnionSparseGenContract::SupportsBlockShape(blockShape->GetData(), blockShape->GetSize())) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "blockShape", "expected two elements [1,128]");
        return ge::GRAPH_FAILED;
    }
    const int64_t* blockX = blockShape->GetData();
    const int64_t* blockY = blockShape->GetData() + 1;
    const int64_t* unionSize = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kUnionSize);
    const int64_t* maskType = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kMaskType);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockX);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockY);
    OP_CHECK_NULL_WITH_CONTEXT(context, unionSize);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskType);
    int64_t capacity = 0;
    int64_t numGroups = 0;
    int64_t maxLogicalBlocks = 0;
    if (GetAttrInt(context, UnionSparseGenContract::kCapacity, "max_union_sparse_count", capacity) !=
            ge::GRAPH_SUCCESS ||
        GetAttrInt(context, UnionSparseGenContract::kNumGroups, "totalq_union_num", numGroups) != ge::GRAPH_SUCCESS ||
        GetAttrInt(context, UnionSparseGenContract::kMaxLogical, "max_logical_blocks", maxLogicalBlocks) !=
            ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateInputs(context, *blockX, *blockY, *unionSize, *maskType, capacity, numGroups, maxLogicalBlocks) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (coreNum <= 0 || ubSize == 0) {
        OP_LOGE(kOpName, "target AIV/UB resource is unavailable");
        return ge::GRAPH_FAILED;
    }
    const auto* sparseShape = context->GetInputShape(0);
    const auto* qShape = context->GetOptionalInputShape(2);
    const int64_t heads = sparseShape->GetStorageShape().GetDim(0);
    const int64_t totalQ = sparseShape->GetStorageShape().GetDim(1);
    const int64_t topK = sparseShape->GetStorageShape().GetDim(2);
    const int64_t batch = qShape ? qShape->GetStorageShape().GetDim(0) - 1 :
                                   context->GetOptionalInputShape(4)->GetStorageShape().GetDim(0);
    const int64_t totalWork = heads * numGroups;
    const int64_t usedCore = std::max<int64_t>(1, std::min(coreNum, std::max<int64_t>(1, totalWork)));
    const int64_t workPerCore = totalWork / usedCore;
    const int64_t workTail = totalWork % usedCore;
    auto* tiling = context->GetTilingData<UnionSparseGenTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK) {
        return ge::GRAPH_FAILED;
    }
    const auto* sortedAttr = attrs->GetAttrPointer<bool>(UnionSparseGenContract::kSorted);
    const auto* residualAttr = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kResidual);
    OP_CHECK_NULL_WITH_CONTEXT(context, sortedAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, residualAttr);
    tiling->isInputIdxSorted = *sortedAttr ? 1 : 0;
    tiling->residualBlockMode = *residualAttr;
    tiling->hasCuSqlenKv = context->GetOptionalInputDesc(3) != nullptr ? 1 : 0;
    tiling->batchSize = batch;
    tiling->headCount = heads;
    tiling->totalQ = totalQ;
    tiling->topK = topK;
    tiling->numGroups = numGroups;
    tiling->maxLogicalBlocks = maxLogicalBlocks;
    tiling->unionCapacity = capacity;
    tiling->unionSize = *unionSize;
    tiling->maskType = *maskType;
    tiling->blockY = *blockY;
    tiling->usedCoreNum = usedCore;
    tiling->workPerCore = workPerCore;
    tiling->workTail = workTail;
    tiling->useInt32 = 0;
    tiling->hasSeqUsedQ = context->GetOptionalInputDesc(4) != nullptr ? 1 : 0;
    tiling->hasSeqUsedKv = context->GetOptionalInputDesc(5) != nullptr ? 1 : 0;
    // Account for all TBufs, compiler/private state and two output tiles. Input
    // windows and output tiles shrink before any legal public shape is rejected.
#ifndef UNION_SPARSE_GEN_SIMD_INPUT_WINDOW
#define UNION_SPARSE_GEN_SIMD_INPUT_WINDOW 512
#endif
#ifndef UNION_SPARSE_GEN_SIMD_OUTPUT_KIB
#define UNION_SPARSE_GEN_SIMD_OUTPUT_KIB 16
#endif
#ifndef UNION_SPARSE_GEN_SIMD_ADAPTIVE_OUTPUT
#define UNION_SPARSE_GEN_SIMD_ADAPTIVE_OUTPUT 1
#endif
    // Select a compiled resource layout, not a shape-specific algorithm.
    // Batched vector preparation is enabled for the calibrated eight-row
    // merge topology once its input upper bound can fill a 512-entry batch.
    // Short bounded domains need no proposal scratch at that work scale.
    const int64_t inputBound = *unionSize * std::min<int64_t>(topK, 512);
    const bool boundedWork = maxLogicalBlocks <= 128 && inputBound <= 512;
    const bool extended = !*sortedAttr || *residualAttr != 0;
    const bool batchedVector = !extended && *unionSize == 8 && inputBound >= 512 && !boundedWork;
    uint64_t window = UNION_SPARSE_GEN_SIMD_INPUT_WINDOW;
    uint64_t outputBytes = UNION_SPARSE_GEN_SIMD_OUTPUT_KIB * 1024U;
    // A2 complete-output windows show that Y128 padding loses bandwidth with
    // 16KiB writes. Keep32KiB there; smaller-Y resident merging benefits from
    // the extra algorithm UB made available by16KiB output slots.
    if (UNION_SPARSE_GEN_SIMD_ADAPTIVE_OUTPUT) {
        // Wider groups need the saved input UB for complete resident proposal
        // buffers. This changes internal resource allocation, not legality.
        if (*unionSize > 8) {
            window = std::min<uint64_t>(window, 128U);
        } else if (*blockY != 8) {
            window = 256U;
        }
        if (*unionSize > 8 || *blockY == 128 || topK <= 128) {
            outputBytes = std::max<uint64_t>(outputBytes, 32U * 1024U);
        }
    }
    // Direct merging reserves all supported rows and uses no batched vector
    // scratch. Keep the input allocation identical on host and device.
    if (!batchedVector) {
        window = 128U;
        outputBytes = 32U * 1024U;
    }
    // New membership paths trade output tile size for domain table capacity.
    // This resource choice leaves the calibrated sorted mode0 plan unchanged.
    if (extended) {
        outputBytes = 16U * 1024U;
    }
    const uint64_t inputRows = batchedVector ? static_cast<uint64_t>(*unionSize) : 32U;
    constexpr uint64_t reserve = 16U * 1024U;
    const uint64_t metadataBytes = UnionSparseGenMetadataBudgetBytes(qShape != nullptr, tiling->hasSeqUsedQ != 0,
                                                                     tiling->hasSeqUsedKv != 0) +
                                   128U;
    auto fixedBytes = [&]() {
        return reserve + metadataBytes + inputRows * window * 4U + 2U * outputBytes +
               2U * (outputBytes / (*blockY * 4U)) * 8U + (*blockY == 4 ? outputBytes : 0U);
    };
    const uint64_t minOutputBytes = std::max<uint64_t>(1024U, *blockY * 8U * 4U);
    while (fixedBytes() > ubSize && outputBytes > minOutputBytes) {
        outputBytes /= 2U;
    }
    while (fixedBytes() > ubSize && window > 8U) {
        window /= 2U;
    }
    if (fixedBytes() > ubSize) {
        OP_LOGE(kOpName, "UB cannot fit the minimum SIMD dataflow");
        return ge::GRAPH_FAILED;
    }
    tiling->simdInputWindow = window;
    tiling->simdTileBlocks = outputBytes / (*blockY * 4U);
    tiling->simdAlgorithmBytes = ((ubSize - fixedBytes()) / 32U) * 32U;
    if (extended && tiling->simdAlgorithmBytes < 1280) {
        OP_LOGE(kOpName, "A2 membership algorithm UB=%ld bytes, minimum required=1280", tiling->simdAlgorithmBytes);
        return ge::GRAPH_FAILED;
    }
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    // No GM bitset or high-level API scratch is used by the SIMD backend.
    workspaces[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(usedCore));
    uint64_t key = !batchedVector ? UNION_SPARSE_GEN_A2_KEY_ORDERED_GENERAL :
                                    (*blockY == 8 ? UNION_SPARSE_GEN_A2_KEY_ORDERED_BATCH_512 :
                                                    UNION_SPARSE_GEN_A2_KEY_ORDERED_BATCH_256);
    const char* plan = !batchedVector ? "ORDERED_GENERAL" : (*blockY == 8 ? "ORDERED_BATCH_512" : "ORDERED_BATCH_256");
    if (extended) {
        const bool sortFits = UnionSparseGenA2Plan::MembershipSortFits(topK, *unionSize, *residualAttr,
                                                                       tiling->simdAlgorithmBytes);
        const bool tableOnly = !sortFits || maxLogicalBlocks <= UnionSparseGenA2Plan::kSmallMembershipDomainBlocks;
        key = tableOnly ? UNION_SPARSE_GEN_A2_KEY_MEMBERSHIP_TABLE : UNION_SPARSE_GEN_A2_KEY_MEMBERSHIP_ADAPTIVE;
        plan = tableOnly ? "MEMBERSHIP_TABLE" : "MEMBERSHIP_ADAPTIVE";
    }
    context->SetTilingKey(key);
    OP_LOGI(kOpName, "A2 plan=%s key=%lu inputWindow=%ld tileBlocks=%ld algorithmBytes=%ld", plan, key,
            tiling->simdInputWindow, tiling->simdTileBlocks, tiling->simdAlgorithmBytes);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareUnionSparseGen(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UnionSparseGen)
    .Tiling(TilingUnionSparseGen)
    .TilingParse<UnionSparseGenCompileInfo>(TilingPrepareUnionSparseGen);
} // namespace optiling
