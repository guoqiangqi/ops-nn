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
#include "../../op_kernel/arch35/union_sparse_gen_a5_tiling_data.h"
#include "../../op_kernel/arch35/union_sparse_gen_a5_tiling_key.h"
#include "tiling/sort/sort_tiling_intf.h"
#include <vector>
#include "../union_sparse_gen_contract.h"
#include "../union_sparse_gen_dfx.h"

namespace optiling {
namespace {
constexpr const char* kOpName = "UnionSparseGen";
constexpr int64_t kRequiredBlockX = 1;
constexpr uint64_t kReservedUbBytes = 64U * 1024U;
constexpr int64_t kDefaultThreadNum = 512;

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
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* blockShape = attrs->GetListInt(UnionSparseGenContract::kBlockShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockShape);
    if (!UnionSparseGenContract::SupportsBlockShape(blockShape->GetData(), blockShape->GetSize())) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "blockShape", "expected two elements [1,128]");
        return ge::GRAPH_FAILED;
    }
    const int64_t* blockXPtr = blockShape->GetData();
    const int64_t* blockYPtr = blockShape->GetData() + 1;
    const int64_t* unionSizePtr = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kUnionSize);
    const int64_t* maskTypePtr = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kMaskType);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockXPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockYPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, unionSizePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskTypePtr);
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
    if (ValidateInputs(context, *blockXPtr, *blockYPtr, *unionSizePtr, *maskTypePtr, capacity, numGroups,
                       maxLogicalBlocks) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    int64_t coreNum = platform.GetCoreNumAiv();
    if (coreNum <= 0) {
        OP_LOGE(kOpName, "AIV core count is zero");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0U) {
        OP_LOGE(kOpName, "UB size is zero");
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
    const int64_t usedCore = std::max<int64_t>(1, std::min(coreNum, totalWork));
    const int64_t workPerCore = totalWork / usedCore;
    const int64_t workTail = totalWork % usedCore;
    const bool useInt32 = ProductFitsInt32({heads, totalQ, topK}) &&
                          ProductFitsInt32({heads, numGroups, capacity, *blockYPtr}) &&
                          ProductFitsInt32({maxLogicalBlocks, *blockYPtr});
    const int64_t workspaceSize = platform.GetLibApiWorkSpaceSize();

    auto* payload = context->GetTilingData<UnionSparseGenA5TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, payload);
    auto* tiling = &payload->semantic;
    if (memset_s(payload, sizeof(*payload), 0, sizeof(*payload)) != EOK) {
        OP_LOGE(kOpName, "failed to clear tiling data");
        return ge::GRAPH_FAILED;
    }
    auto algorithm = UnionSparseGenA5Algorithm::WarpMerge;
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
    tiling->unionSize = *unionSizePtr;
    tiling->maskType = *maskTypePtr;
    tiling->blockY = *blockYPtr;
    tiling->usedCoreNum = usedCore;
    tiling->workPerCore = workPerCore;
    tiling->workTail = workTail;
    tiling->useInt32 = useInt32 ? 1 : 0;
    tiling->hasSeqUsedQ = context->GetOptionalInputDesc(4) != nullptr ? 1 : 0;
    tiling->hasSeqUsedKv = context->GetOptionalInputDesc(5) != nullptr ? 1 : 0;

    // Underfilled launches with large mask rows cannot amortize the serial
    // subgroup merge/writer. Use the existing block-cooperative table only
    // when its complete logical domain and compaction buffers fit in UB.
    const int64_t fullTableBlocks = (maxLogicalBlocks + 255) / 256 * 256;
    const int64_t fullCompact = (std::min<int64_t>(capacity, kDefaultThreadNum * 32) + 7) / 8 * 8;
    const int64_t cooperativeBytes = fullTableBlocks * (*unionSizePtr + 1) / 8 + fullCompact * 8 +
                                     kUnionSparseGenA5StateBytes + int64_t(kReservedUbBytes);
    const bool cooperativeOrdered = *sortedAttr && *residualAttr == 0 && totalWork > 0 && totalWork < coreNum &&
                                    capacity * *blockYPtr >= kDefaultThreadNum * kDefaultThreadNum &&
                                    uint64_t(cooperativeBytes) <= ubSize;
    const bool useMembership = !*sortedAttr || *residualAttr != 0 || cooperativeOrdered;

    if (useMembership) {
        const int64_t stateBytes = kUnionSparseGenA5StateBytes;
        if (ubSize <= kReservedUbBytes + stateBytes + 2048U) {
            OP_LOGE(kOpName, "A5 membership requires UB > %lu bytes, got %lu", kReservedUbBytes + stateBytes + 2048U,
                    ubSize);
            return ge::GRAPH_FAILED;
        }
        const int64_t available = int64_t(ubSize - kReservedUbBytes) - stateBytes;
        // One presence word per thread can emit at most32 selected blocks.
        int64_t compact = std::min<int64_t>(capacity, kDefaultThreadNum * 32);
        compact = (compact + 7) / 8 * 8;
        while (compact * 8 + 2048 > available && compact > 32) {
            compact = std::max<int64_t>(32, (compact / 2 + 7) / 8 * 8);
        }
        const int64_t tableBytes = available - compact * 8;
        const int64_t domainLimit = (tableBytes * 8 / (*unionSizePtr + 1) / 256) * 256;
        if (domainLimit < 256) {
            OP_LOGE(kOpName, "A5 membership domain limit=%ld must be >=256; available UB=%ld compact=%ld", domainLimit,
                    available, compact);
            return ge::GRAPH_FAILED;
        }
        payload->compactCapacity = compact;
        payload->tableBlockCapacity = std::min<int64_t>((maxLogicalBlocks + 255) / 256 * 256, domainLimit);
        payload->tableScratchBytes = payload->tableBlockCapacity * (*unionSizePtr + 1) / 8 + compact * 8;
        algorithm = UnionSparseGenA5Algorithm::PackedMembership;
        const int64_t records = *unionSizePtr * (topK + *residualAttr);
        // This lower bound avoids querying Sort for capacities that cannot fit.
        if (records <= available / 16) {
            const int64_t allocated = (records + 7) / 8 * 8;
            AscendC::SortConfig config{AscendC::SortType::RADIX_SORT, false, true, true};
            uint32_t maximum = 0, minimum = 0;
            AscendC::GetSortMaxMinTmpSize(ge::Shape(std::vector<int64_t>{records}), ge::DT_UINT32, ge::DT_UINT32, true,
                                          config, maximum, minimum);
            const int64_t temporary = (int64_t(maximum) + 31) / 32 * 32;
            if (allocated * 16 + temporary <= available) {
                payload->radixCapacity = allocated;
                payload->radixTmpBytes = temporary;
                payload->radixScratchBytes = allocated * 16 + temporary;
                // Prefer the measured packed backend when the whole domain is resident.
                // For fragmented domains, bounded RadixSort avoids repeated input scans.
                algorithm = maxLogicalBlocks <= payload->tableBlockCapacity ?
                                UnionSparseGenA5Algorithm::PackedMembership :
                                UnionSparseGenA5Algorithm::RadixMembership;
            }
        }
    }

    if (useMembership) {
        // TPipe offsets alone do not reserve SIMT shared memory at launch.
        // Reserve exactly the selected bounded buffers and retain the cache budget.
        const int64_t scratch = algorithm == UnionSparseGenA5Algorithm::RadixMembership ? payload->radixScratchBytes :
                                                                                          payload->tableScratchBytes;
        if (context->SetDynUBufSize(uint32_t(scratch + kUnionSparseGenA5StateBytes)) != ge::GRAPH_SUCCESS) {
            OP_LOGE(kOpName, "A5 dynamic UB reservation failed for %ld bytes", scratch + kUnionSparseGenA5StateBytes);
            return ge::GRAPH_FAILED;
        }
    }

    const char* planName = "ORDERED_SUBGROUP_8";
    uint64_t tilingKey = UNION_SPARSE_GEN_A5_KEY_ORDERED_SUBGROUP_8;
    if (algorithm == UnionSparseGenA5Algorithm::WarpMerge) {
        // Group width changes subgroup scheduling and the compiled SIMT state.
        if (*unionSizePtr == 16) {
            tilingKey = UNION_SPARSE_GEN_A5_KEY_ORDERED_SUBGROUP_16;
            planName = "ORDERED_SUBGROUP_16";
        } else if (*unionSizePtr == 32) {
            tilingKey = UNION_SPARSE_GEN_A5_KEY_ORDERED_SUBGROUP_32;
            planName = "ORDERED_SUBGROUP_32";
        }
    } else if (algorithm == UnionSparseGenA5Algorithm::PackedMembership) {
        planName = "PACKED_TABLE";
        tilingKey = UNION_SPARSE_GEN_A5_KEY_PACKED_TABLE;
    } else if (algorithm == UnionSparseGenA5Algorithm::RadixMembership) {
        planName = "RADIX_SORT";
        tilingKey = UNION_SPARSE_GEN_A5_KEY_RADIX_SORT;
    }
    context->SetTilingKey(tilingKey);
    OP_LOGI(kOpName,
            "A5 plan=%s key=%lu UB=%lu radixCapacity=%ld radixTmp=%ld radixBytes=%ld tableBlocks=%ld compact=%ld "
            "tableBytes=%ld stateBytes=%ld",
            planName, tilingKey, ubSize, payload->radixCapacity, payload->radixTmpBytes, payload->radixScratchBytes,
            payload->tableBlockCapacity, payload->compactCapacity, payload->tableScratchBytes,
            kUnionSparseGenA5StateBytes);

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    // Every supported backend uses UB plus the library system workspace.
    // No GM bitset or sorted GM intermediate is allocated.
    workspaces[0] = static_cast<size_t>(workspaceSize);
    context->SetBlockDim(static_cast<uint32_t>(usedCore));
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
