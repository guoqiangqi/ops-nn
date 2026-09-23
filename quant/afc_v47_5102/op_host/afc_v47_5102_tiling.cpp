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
 * \file afc_v47_5102_tiling.cpp
 * \brief Tiling, shape inference and validation for AfcV47_5102.
 */

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "afc_v47_5102_tiling.h"
#include "op_common/log/log.h"
#include "platform/soc_spec.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace {
constexpr size_t ATTR_NCH = 0;
constexpr size_t ATTR_NTILE = 1;
constexpr size_t ATTR_NGRP = 2;
constexpr int64_t K_WEIGHT_BYTES_PER_TILE_CHUNK = 16384;
constexpr int64_t K_CHUNK = 1024;
constexpr int64_t K_BLOCKS_PER_CHUNK = 32;
constexpr int64_t K_OUTPUT_TILE = 64;
constexpr int64_t K_GROUP_CHUNKS = 4;
constexpr uint32_t K_DYNAMIC_UB_BYTES = 221184;
constexpr size_t K_DECODED_WEIGHT_BYTES_PER_GROUP = 8 * 32768;
constexpr size_t K_DOT_BYTES_PER_GROUP = 128 * 64 * sizeof(int32_t);

bool MatchShape(gert::TilingContext* context, size_t index, std::initializer_list<int64_t> expected)
{
    const auto* storageShape = context->GetInputShape(index);
    if (storageShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "AfcV47_5102 input %zu has no shape", index);
        return false;
    }
    const gert::Shape& shape = storageShape->GetStorageShape();
    if (shape.GetDimNum() != expected.size()) {
        OP_LOGE(context->GetNodeName(), "AfcV47_5102 input %zu rank is %zu, expected %zu", index,
                shape.GetDimNum(), expected.size());
        return false;
    }
    size_t dim = 0;
    for (const int64_t value : expected) {
        if (shape.GetDim(dim) != value) {
            OP_LOGE(context->GetNodeName(), "AfcV47_5102 input %zu dim %zu is %ld, expected %ld", index, dim,
                    static_cast<long>(shape.GetDim(dim)), static_cast<long>(value));
            return false;
        }
        ++dim;
    }
    return true;
}

bool ReadAttrs(const gert::RuntimeAttrs* attrs, int32_t& nch, int32_t& ntile, int32_t& ngrp)
{
    if (attrs == nullptr || attrs->GetAttrNum() < 3) {
        return false;
    }
    const int64_t* nchValue = attrs->GetInt(ATTR_NCH);
    const int64_t* ntileValue = attrs->GetInt(ATTR_NTILE);
    const int64_t* ngrpValue = attrs->GetInt(ATTR_NGRP);
    if (nchValue == nullptr || ntileValue == nullptr || ngrpValue == nullptr) {
        return false;
    }
    if (*nchValue <= 0 || *ntileValue <= 0 || *ngrpValue <= 0 ||
        *nchValue > std::numeric_limits<int32_t>::max() || *ntileValue > std::numeric_limits<int32_t>::max() ||
        *ngrpValue > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    nch = static_cast<int32_t>(*nchValue);
    ntile = static_cast<int32_t>(*ntileValue);
    ngrp = static_cast<int32_t>(*ngrpValue);
    return nch == ngrp * K_GROUP_CHUNKS;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfcV47_5102(gert::TilingContext* context)
{
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    if (platform.GetCurNpuArch() != NpuArch::DAV_5102) {
        OP_LOGE(context->GetNodeName(), "AfcV47_5102 only supports NpuArch 5102");
        return ge::GRAPH_FAILED;
    }

    int32_t nch = 0;
    int32_t ntile = 0;
    int32_t ngrp = 0;
    if (!ReadAttrs(context->GetAttrs(), nch, ntile, ngrp)) {
        OP_LOGE(context->GetNodeName(), "AfcV47_5102 requires nch=4*ngrp and positive nch/ntile/ngrp");
        return ge::GRAPH_FAILED;
    }

    const int64_t kBlockRows = static_cast<int64_t>(nch) * K_BLOCKS_PER_CHUNK;
    const int64_t outputColumns = static_cast<int64_t>(ntile) * K_OUTPUT_TILE;
    if (!MatchShape(context, 0, {static_cast<int64_t>(nch) * ntile, K_WEIGHT_BYTES_PER_TILE_CHUNK}) ||
        !MatchShape(context, 1, {kBlockRows, K_CHUNK}) ||
        !MatchShape(context, 2, {kBlockRows, outputColumns}) ||
        !MatchShape(context, 3, {kBlockRows, outputColumns}) || !MatchShape(context, 4, {kBlockRows, 8})) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t coreNum = platform.GetCoreNumAic();
    if (coreNum == 0) {
        OP_LOGE(context->GetNodeName(), "AfcV47_5102 found zero AIC cores");
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(std::min(coreNum, static_cast<uint32_t>(ntile)));
    context->SetDynUBufSize(K_DYNAMIC_UB_BYTES);
    context->SetTilingKey(0);

    AfcV47_5102TilingData tiling;
    tiling.set_nch(nch);
    tiling.set_ntile(ntile);
    tiling.set_ngrp(ngrp);
    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t groupCount = static_cast<size_t>(ntile) * static_cast<size_t>(ngrp);
    const size_t coupledHandoffBytes =
        groupCount * (K_DECODED_WEIGHT_BYTES_PER_GROUP + K_DOT_BYTES_PER_GROUP);
    workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + coupledHandoffBytes;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForAfcV47_5102(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfcV47_5102)
    .Tiling(TilingForAfcV47_5102)
    .TilingParse<int>(TilingPrepareForAfcV47_5102);
}  // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForAfcV47_5102(gert::InferShapeContext* context)
{
    int32_t nch = 0;
    int32_t ntile = 0;
    int32_t ngrp = 0;
    if (!ReadAttrs(context->GetAttrs(), nch, ntile, ngrp)) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* output = context->GetOutputShape(0);
    if (output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    output->SetDimNum(2);
    output->SetDim(0, 1);
    output->SetDim(1, static_cast<int64_t>(ntile) * K_OUTPUT_TILE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAfcV47_5102(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AfcV47_5102)
    .InferShape(InferShapeForAfcV47_5102)
    .InferDataType(InferDataTypeForAfcV47_5102);
}  // namespace ops
