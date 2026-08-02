/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file sigmoid_grad_v2_tiling.cpp
 */
#include <algorithm>
#include <cstdint>

#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sigmoid_grad_v2_tiling_data.h"
#include "../op_kernel/sigmoid_grad_v2_tiling_key.h"

namespace optiling {
namespace {
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint32_t VECTOR_BYTES = 256;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t QUEUE_NUM = 3;
constexpr uint32_t BF16_FP32_BUFFER_NUM = 3;
constexpr uint32_t RESERVED_UB_BYTES = 256;
constexpr size_t WORKSPACE_BYTES = 0;

struct SigmoidGradV2CompileInfo {};

uint32_t AlignDown(uint32_t value, uint32_t align)
{
    return align == 0 ? value : value / align * align;
}

uint64_t GetTileDataNum(uint64_t ubSize, uint32_t typeBytes, bool isBf16)
{
    const uint64_t usableUb = ubSize > RESERVED_UB_BYTES ? ubSize - RESERVED_UB_BYTES : ubSize;
    uint32_t bytesPerElement = QUEUE_NUM * BUFFER_NUM * typeBytes;
    if (isBf16) {
        bytesPerElement += BF16_FP32_BUFFER_NUM * sizeof(float);
    }
    const uint32_t alignElements = VECTOR_BYTES / typeBytes;
    uint32_t tileDataNum = static_cast<uint32_t>(usableUb / bytesPerElement);
    tileDataNum = AlignDown(tileDataNum, alignElements);
    return std::max(tileDataNum, alignElements);
}

bool SameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}
}  // namespace

static ge::graphStatus SigmoidGradV2TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SigmoidGradV2", "tiling context is nullptr"),
        return ge::GRAPH_FAILED);
    const auto* yDesc = context->GetInputDesc(0);
    const auto* dyDesc = context->GetInputDesc(1);
    const auto* dxDesc = context->GetOutputDesc(0);
    const auto* yShape = context->GetInputShape(0);
    const auto* dyShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);

    const ge::DataType dtype = yDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
        OP_LOGE(context, "SigmoidGradV2 only supports FLOAT, FLOAT16 and BF16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(dyDesc->GetDataType() != dtype || dxDesc->GetDataType() != dtype,
        OP_LOGE(context, "y, dy and dx must have the same dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SameShape(yShape->GetStorageShape(), dyShape->GetStorageShape()),
        OP_LOGE(context, "y and dy must have the same shape"),
        return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = static_cast<uint32_t>(platform.GetCoreNumAiv());
    OP_CHECK_IF(ubSize == 0 || coreNum == 0,
        OP_LOGE(context, "invalid platform information: ubSize or coreNum is zero"),
        return ge::GRAPH_FAILED);

    uint32_t typeBytes = 0;
    ge::TypeUtils::GetDataTypeLength(dtype, typeBytes);
    OP_CHECK_IF(typeBytes == 0, OP_LOGE(context, "invalid dtype length"), return ge::GRAPH_FAILED);

    const int64_t shapeSize = yShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(shapeSize < 0, OP_LOGE(context, "invalid dynamic shape size"), return ge::GRAPH_FAILED);
    const uint64_t totalDataNum = static_cast<uint64_t>(shapeSize);
    const uint64_t blockElements = BLOCK_BYTES / typeBytes;
    const uint64_t totalBlocks = totalDataNum == 0 ? 0 :
        (totalDataNum + blockElements - 1) / blockElements;
    coreNum = totalBlocks == 0 ? 1 : static_cast<uint32_t>(std::min<uint64_t>(coreNum, totalBlocks));

    const uint64_t tileDataNum = GetTileDataNum(ubSize, typeBytes, dtype == ge::DT_BF16);
    const uint64_t tileBlockNum = tileDataNum / blockElements;
    const uint64_t blocksPerCore = totalBlocks / coreNum;
    const uint64_t tailBlockNum = totalBlocks % coreNum;

    const uint64_t smallCoreDataNum = blocksPerCore * blockElements;
    const uint64_t bigCoreDataNum = (blocksPerCore + (tailBlockNum == 0 ? 0 : 1)) * blockElements;
    const auto calcTileNum = [tileBlockNum](uint64_t blocks) {
        return blocks == 0 ? 0 : (blocks + tileBlockNum - 1) / tileBlockNum;
    };
    const uint64_t finalSmallTileNum = calcTileNum(blocksPerCore);
    const uint64_t finalBigTileNum = calcTileNum(blocksPerCore + (tailBlockNum == 0 ? 0 : 1));
    const auto calcTail = [tileDataNum](uint64_t coreDataNum, uint64_t tileNum) -> uint64_t {
        if (tileNum == 0) {
            return 0;
        }
        const uint64_t remainder = coreDataNum % tileDataNum;
        return remainder == 0 ? tileDataNum : remainder;
    };

    auto* tiling = context->GetTilingData<SigmoidGradV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SigmoidGradV2TilingData), 0, sizeof(SigmoidGradV2TilingData)) != EOK,
        OP_LOGE(context, "failed to initialize tiling data"), return ge::GRAPH_FAILED);
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = calcTail(smallCoreDataNum, finalSmallTileNum);
    tiling->bigTailDataNum = calcTail(bigCoreDataNum, finalBigTileNum);
    tiling->tailBlockNum = tailBlockNum;
    tiling->totalDataNum = totalDataNum;

    context->SetBlockDim(coreNum);
    if (dtype == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SIGMOID_GRAD_V2_TPL_FLOAT));
    } else if (dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SIGMOID_GRAD_V2_TPL_FLOAT16));
    } else if (dtype == ge::DT_BF16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SIGMOID_GRAD_V2_TPL_BF16));
    }

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WORKSPACE_BYTES;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSigmoidGradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SigmoidGradV2", "tiling parse context is nullptr"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidGradV2)
    .Tiling(SigmoidGradV2TilingFunc)
    .TilingParse<SigmoidGradV2CompileInfo>(TilingParseForSigmoidGradV2);
}  // namespace optiling
