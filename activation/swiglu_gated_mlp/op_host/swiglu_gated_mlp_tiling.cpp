/**
 * Copyright (c) 2026 联通（广东）产业互联网有限公司.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_gated_mlp_tiling.cpp
 * \brief
 */

#include "swiglu_gated_mlp_tiling.h"

#include <algorithm>
#include <cstdint>

#include "error_util.h"
#include "register/op_impl_registry.h"

namespace optiling {
namespace {
constexpr uint32_t UB_RESERVED_BUFF = 0;
constexpr uint32_t DEFAULT_BLOCK_DIM = 1;
constexpr uint32_t TILE_ALIGN = 16;
constexpr uint32_t MM_MAX_BASE_M = 128;
constexpr uint32_t MM_MAX_BASE_N = 256;
constexpr uint32_t MM_MAX_BASE_K = 128;
constexpr uint32_t SWI_MAX_BASE_COLS = 2048;
constexpr uint32_t SWI_BUFFER_NUM = 2;
constexpr uint64_t SYS_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL;
constexpr int64_t WG_MLP_STAGE_DTYPE_STRIDE = 1000;

constexpr size_t INPUT_X = 0;
constexpr size_t INPUT_GATE_UP_WEIGHT = 1;
constexpr size_t INPUT_DOWN_WEIGHT = 2;
constexpr size_t ATTR_CUBE_MATH_TYPE = 0;

template <typename T>
inline T AlignDown(T value, T align)
{
    if (align == 0 || value < align) {
        return 0;
    }
    return (value / align) * align;
}

template <typename T>
inline T DivCeil(T a, T b)
{
    return (b == 0) ? 0 : ((a + b - 1) / b);
}

template <typename T>
inline T AlignUp(T value, T align)
{
    if (align == 0) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

inline uint32_t GetDataTypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2U;
        case ge::DT_FLOAT:
            return 4U;
        default:
            return 0U;
    }
}

inline bool HasUnknownDim(const gert::Shape &shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

inline bool GetFlattenRowsAndHidden(const gert::Shape &shape, uint64_t &rows, uint64_t &hidden)
{
    if (shape.GetDimNum() < 2) {
        return false;
    }

    rows = 1;
    for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0) {
            return false;
        }
        rows *= static_cast<uint64_t>(dim);
    }

    const int64_t lastDim = shape.GetDim(shape.GetDimNum() - 1);
    if (lastDim <= 0) {
        return false;
    }
    hidden = static_cast<uint64_t>(lastDim);
    return true;
}

inline bool GetMatrixShape(const gert::Shape &shape, uint64_t &dim0, uint64_t &dim1)
{
    if (shape.GetDimNum() != 2) {
        return false;
    }
    const int64_t d0 = shape.GetDim(0);
    const int64_t d1 = shape.GetDim(1);
    if (d0 <= 0 || d1 <= 0) {
        return false;
    }
    dim0 = static_cast<uint64_t>(d0);
    dim1 = static_cast<uint64_t>(d1);
    return true;
}

inline uint32_t SelectTileSize(uint64_t dim, uint32_t limit, uint32_t align)
{
    if (dim == 0) {
        return 0;
    }

    uint64_t chosen = std::min<uint64_t>(dim, static_cast<uint64_t>(limit));
    if (align > 1) {
        uint64_t aligned = AlignDown<uint64_t>(chosen, static_cast<uint64_t>(align));
        if (aligned > 0) {
            chosen = aligned;
        }
    }
    return static_cast<uint32_t>(chosen);
}

inline uint64_t SelectTilingKey(ge::DataType dtype, int64_t stage, bool isDynamicShape)
{
    (void)isDynamicShape;

    switch (dtype) {
        case ge::DT_FLOAT16:
            if (stage == WG_MLP_STAGE_MM1) {
                return WG_MLP_KEY_FP16_MM1;
            }
            if (stage == WG_MLP_STAGE_SWIGLU) {
                return WG_MLP_KEY_FP16_SWIGLU;
            }
            return WG_MLP_KEY_FP16_MM2;
        case ge::DT_FLOAT:
            if (stage == WG_MLP_STAGE_MM1) {
                return WG_MLP_KEY_FP32_MM1;
            }
            if (stage == WG_MLP_STAGE_SWIGLU) {
                return WG_MLP_KEY_FP32_SWIGLU;
            }
            if (stage == WG_MLP_STAGE_FUSED) {
                return WG_MLP_KEY_FP32_FUSED;
            }
            return WG_MLP_KEY_FP32_MM2;
        case ge::DT_BF16:
            if (stage == WG_MLP_STAGE_MM1) {
                return WG_MLP_KEY_BF16_MM1;
            }
            if (stage == WG_MLP_STAGE_SWIGLU) {
                return WG_MLP_KEY_BF16_SWIGLU;
            }
            return WG_MLP_KEY_BF16_MM2;
        default:
            return 0;
    }
}

inline int64_t GetStage(const gert::TilingContext *context)
{
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return WG_MLP_STAGE_MM1;
    }
    const int64_t *stage = attrs->GetAttrPointer<int64_t>(ATTR_CUBE_MATH_TYPE);
    if (stage == nullptr) {
        return WG_MLP_STAGE_MM1;
    }
    int64_t normalizedStage = *stage;
    if (normalizedStage >= WG_MLP_STAGE_DTYPE_STRIDE) {
        normalizedStage %= WG_MLP_STAGE_DTYPE_STRIDE;
    }
    if (normalizedStage == WG_MLP_STAGE_MM1 ||
        normalizedStage == WG_MLP_STAGE_SWIGLU ||
        normalizedStage == WG_MLP_STAGE_MM2 ||
        normalizedStage == WG_MLP_STAGE_FUSED) {
        return normalizedStage;
    }
    return WG_MLP_STAGE_MM1;
}

inline ge::graphStatus FillMatmulTiling(SwigluGatedMlpTilingData &tilingData,
    const platform_ascendc::PlatformAscendC &ascendcPlatform, uint32_t coreNum, ge::DataType dtype,
    uint64_t m, uint64_t n, uint64_t k)
{
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto mmDataType = static_cast<matmul_tiling::DataType>(dtype);
    matmul_tiling::MultiCoreMatmulTiling mmTiling(ascendcPlatform);
    int32_t ret = mmTiling.SetDim(static_cast<int32_t>(std::max<uint32_t>(1U, coreNum)));
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    ret = mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    ret = mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    ret = mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    ret = mmTiling.SetBias(false);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    ret = mmTiling.SetOrgShape(static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k));
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    ret = mmTiling.SetShape(static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k));
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    mmTiling.SetBufferSpace(l1Size, l0cSize, ubSize);
    ret = mmTiling.GetTiling(tilingData.matmulTiling);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

inline void FillVectorTiling(SwigluGatedMlpTilingData &tilingData, uint64_t rows, uint64_t cols, uint32_t dtypeSize,
    uint64_t ubSize)
{
    const uint32_t alignElems = std::max<uint32_t>(1U, 32U / std::max<uint32_t>(1U, dtypeSize));
    const uint32_t calcBytesPerElem = (dtypeSize * 3U * SWI_BUFFER_NUM) + (sizeof(float) * 3U);
    const uint64_t maxTileElemsRaw = std::max<uint64_t>(alignElems, ubSize / std::max<uint32_t>(1U, calcBytesPerElem));
    const uint64_t maxTileElems = std::max<uint64_t>(
        static_cast<uint64_t>(alignElems),
        AlignDown<uint64_t>(maxTileElemsRaw, static_cast<uint64_t>(alignElems)));

    uint32_t baseCols = SelectTileSize(cols, SWI_MAX_BASE_COLS, alignElems);
    if (baseCols == 0) {
        baseCols = alignElems;
    }
    while (baseCols > alignElems && static_cast<uint64_t>(baseCols) > maxTileElems) {
        baseCols = AlignDown<uint32_t>(baseCols / 2U, alignElems);
    }
    baseCols = std::min<uint32_t>(baseCols, static_cast<uint32_t>(cols));

    const uint32_t alignedBaseCols = static_cast<uint32_t>(
        AlignUp<uint64_t>(static_cast<uint64_t>(baseCols), static_cast<uint64_t>(alignElems)));
    uint32_t baseRows = static_cast<uint32_t>(std::max<uint64_t>(1UL, maxTileElems / alignedBaseCols));
    baseRows = std::min<uint32_t>(baseRows, static_cast<uint32_t>(std::max<uint64_t>(1UL, rows)));
    baseRows = std::min<uint32_t>(baseRows, 4095U);

    tilingData.set_swiBaseRows(baseRows);
    tilingData.set_swiBaseCols(baseCols);
}

struct SwigluGatedMlpCompileInfo {
};

static ge::graphStatus TilingPrepareForSwigluGatedMlp(gert::TilingParseContext *context)
{
    OP_TILING_CHECK(context == nullptr,
        CUBE_INNER_ERR_REPORT("SwigluGatedMlp", "context is null"),
        return ge::GRAPH_FAILED);

    auto *platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr,
        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "platformInfo is null"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForSwigluGatedMlp(gert::TilingContext *context)
{
    OP_TILING_CHECK(context == nullptr,
        CUBE_INNER_ERR_REPORT("SwigluGatedMlp", "context is null"),
        return ge::GRAPH_FAILED);

    auto *xShape = context->GetInputShape(INPUT_X);
    auto *gateUpWeightShape = context->GetInputShape(INPUT_GATE_UP_WEIGHT);
    auto *downWeightShape = context->GetInputShape(INPUT_DOWN_WEIGHT);
    auto *xDesc = context->GetInputDesc(INPUT_X);

    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, gateUpWeightShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, downWeightShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xDesc);

    fe::PlatFormInfos *platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr,
        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "platformInfo is null"),
        return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aicCoreNum = ascendcPlatform.GetCoreNumAic();
    uint32_t aivCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    OP_TILING_CHECK((aicCoreNum == 0) || (aivCoreNum == 0) || (ubSize <= UB_RESERVED_BUFF),
        OP_LOGE(context->GetNodeName(), "Invalid platform resource, aicCoreNum:%u aivCoreNum:%u ubSize:%lu",
            aicCoreNum, aivCoreNum, ubSize),
        return ge::GRAPH_FAILED);

    ubSize -= UB_RESERVED_BUFF;

    const gert::Shape &xStorageShape = xShape->GetStorageShape();
    const gert::Shape &gateUpStorageShape = gateUpWeightShape->GetStorageShape();
    const int64_t stage = GetStage(context);

    bool isDynamicShape = HasUnknownDim(xShape->GetOriginShape()) ||
                          HasUnknownDim(gateUpWeightShape->GetOriginShape()) ||
                          HasUnknownDim(downWeightShape->GetOriginShape());

    uint64_t totalRows = 0;
    uint64_t hiddenSize = 0;
    uint64_t weightIn = 0;
    uint64_t weightOut = 0;
    uint64_t gateUpSize = 0;
    uint64_t intermediateSize = 0;
    uint64_t outSize = 0;

    OP_TILING_CHECK(!GetFlattenRowsAndHidden(xStorageShape, totalRows, hiddenSize),
        OP_LOGE(context->GetNodeName(), "Invalid x shape."),
        return ge::GRAPH_FAILED);

    ge::DataType dtype = xDesc->GetDataType();
    const uint32_t dtypeSize = GetDataTypeSize(dtype);
    OP_TILING_CHECK(dtypeSize == 0,
        OP_LOGE(context->GetNodeName(), "Unsupported dtype:%d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);

    SwigluGatedMlpTilingData tilingData;
    tilingData.set_dtypeTag(static_cast<uint32_t>(SelectTilingKey(dtype, stage, isDynamicShape)));
    tilingData.set_stage(static_cast<uint32_t>(stage));
    tilingData.set_isDynamicShape(isDynamicShape ? 1U : 0U);
    tilingData.set_dtypeSize(dtypeSize);
    tilingData.set_isDoubleBuffer((ubSize >= (256UL * 1024UL)) ? 1U : 0U);

    if (stage == WG_MLP_STAGE_SWIGLU) {
        OP_TILING_CHECK(hiddenSize == 0 || (hiddenSize % 2 != 0),
            OP_LOGE(context->GetNodeName(), "stage swiglu input last dim must be even, got %lu", hiddenSize),
            return ge::GRAPH_FAILED);
        gateUpSize = hiddenSize;
        intermediateSize = hiddenSize / 2U;
        outSize = intermediateSize;
        FillVectorTiling(tilingData, totalRows, intermediateSize, dtypeSize, ubSize);
    } else if (stage == WG_MLP_STAGE_FUSED) {
        uint64_t gateUpIn = 0;
        uint64_t gateUpOut = 0;
        uint64_t downIn = 0;
        const gert::Shape &downWeightStorageShape = downWeightShape->GetStorageShape();
        OP_TILING_CHECK(!GetMatrixShape(gateUpStorageShape, gateUpIn, gateUpOut),
            OP_LOGE(context->GetNodeName(), "Invalid fused gate_up_weight shape."),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(!GetMatrixShape(downWeightStorageShape, downIn, outSize),
            OP_LOGE(context->GetNodeName(), "Invalid fused down_weight shape."),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(gateUpIn != hiddenSize,
            OP_LOGE(context->GetNodeName(), "fused hidden mismatch, x:%lu gate_up_weight:%lu", hiddenSize, gateUpIn),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(gateUpOut == 0 || (gateUpOut % 2 != 0),
            OP_LOGE(context->GetNodeName(), "fused gate_up_weight output dim must be even, got %lu", gateUpOut),
            return ge::GRAPH_FAILED);
        gateUpSize = gateUpOut;
        intermediateSize = gateUpOut / 2U;
        OP_TILING_CHECK(downIn != intermediateSize,
            OP_LOGE(context->GetNodeName(), "fused down_weight input mismatch, down:%lu intermediate:%lu",
                downIn, intermediateSize),
            return ge::GRAPH_FAILED);
    } else {
        const gert::Shape &weightShape = (stage == WG_MLP_STAGE_MM2) ? gateUpStorageShape : gateUpStorageShape;
        OP_TILING_CHECK(!GetMatrixShape(weightShape, weightIn, weightOut),
            OP_LOGE(context->GetNodeName(), "Invalid matmul weight shape."),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(weightIn != hiddenSize,
            OP_LOGE(context->GetNodeName(), "matmul hidden mismatch, x:%lu weight:%lu", hiddenSize, weightIn),
            return ge::GRAPH_FAILED);
        outSize = weightOut;
        gateUpSize = (stage == WG_MLP_STAGE_MM1) ? weightOut : 0U;
        intermediateSize = (stage == WG_MLP_STAGE_MM1) ? (weightOut / 2U) : hiddenSize;
        OP_TILING_CHECK(stage == WG_MLP_STAGE_MM1 && (weightOut == 0 || (weightOut % 2 != 0)),
            OP_LOGE(context->GetNodeName(), "stage mm1 output dim must be even, got %lu", weightOut),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(FillMatmulTiling(tilingData, ascendcPlatform, aicCoreNum, dtype,
                             totalRows, outSize, hiddenSize) != ge::GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "Fill matmul tiling failed."),
            return ge::GRAPH_FAILED);
    }

    tilingData.set_is32BAligned(
        ((hiddenSize * dtypeSize) % 32U == 0U &&
         (std::max<uint64_t>(1UL, gateUpSize) * dtypeSize) % 32U == 0U &&
         (std::max<uint64_t>(1UL, intermediateSize) * dtypeSize) % 32U == 0U &&
         (std::max<uint64_t>(1UL, outSize) * dtypeSize) % 32U == 0U) ? 1U : 0U);

    uint32_t usedCoreNum = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>(1UL, totalRows), static_cast<uint64_t>(aicCoreNum)));
    if (stage == WG_MLP_STAGE_SWIGLU) {
        usedCoreNum = std::min<uint32_t>(aivCoreNum,
            static_cast<uint32_t>(std::max<uint64_t>(1UL, totalRows * std::max<uint64_t>(1UL, intermediateSize))));
    } else if (stage == WG_MLP_STAGE_MM1 || stage == WG_MLP_STAGE_MM2) {
        usedCoreNum = std::max<uint32_t>(DEFAULT_BLOCK_DIM, tilingData.matmulTiling.get_usedCoreNum());
    }
    if (totalRows == 0) {
        usedCoreNum = DEFAULT_BLOCK_DIM;
    }

    const uint32_t baseRowsPerCore =
        static_cast<uint32_t>(totalRows / static_cast<uint64_t>(usedCoreNum));
    const uint32_t tailRows =
        static_cast<uint32_t>(totalRows % static_cast<uint64_t>(usedCoreNum));
    const uint32_t tileRows =
        std::max<uint32_t>(1U, baseRowsPerCore + ((tailRows > 0U) ? 1U : 0U));

    tilingData.set_usedCoreNum(usedCoreNum);
    tilingData.set_totalRows(totalRows);
    tilingData.set_hiddenSize(hiddenSize);
    tilingData.set_gateUpSize(gateUpSize);
    tilingData.set_intermediateSize(intermediateSize);
    tilingData.set_outSize(outSize);

    tilingData.set_baseRowsPerCore(baseRowsPerCore);
    tilingData.set_tailRows(tailRows);
    tilingData.set_tileRows(tileRows);

    tilingData.set_mm1BaseM(SelectTileSize(tileRows, MM_MAX_BASE_M, 1));
    tilingData.set_mm1BaseN(SelectTileSize(gateUpSize, MM_MAX_BASE_N, TILE_ALIGN));
    tilingData.set_mm1BaseK(SelectTileSize(hiddenSize, MM_MAX_BASE_K, TILE_ALIGN));

    if (stage != WG_MLP_STAGE_SWIGLU) {
        tilingData.set_swiBaseRows(SelectTileSize(tileRows, MM_MAX_BASE_M, 1));
        tilingData.set_swiBaseCols(SelectTileSize(intermediateSize, SWI_MAX_BASE_COLS, TILE_ALIGN));
    }

    tilingData.set_mm2BaseM(SelectTileSize(tileRows, MM_MAX_BASE_M, 1));
    tilingData.set_mm2BaseN(SelectTileSize(outSize, MM_MAX_BASE_N, TILE_ALIGN));
    tilingData.set_mm2BaseK(SelectTileSize(intermediateSize, MM_MAX_BASE_K, TILE_ALIGN));

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(tilingData.get_dtypeTag());

    size_t *userWorkspaceSize = context->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, userWorkspaceSize);
    if (stage == WG_MLP_STAGE_SWIGLU) {
        userWorkspaceSize[0] = 0UL;
    } else if (stage == WG_MLP_STAGE_FUSED) {
        userWorkspaceSize[0] = static_cast<size_t>(
            SYS_WORKSPACE_SIZE +
            std::max<uint64_t>(1UL, static_cast<uint64_t>(usedCoreNum)) * intermediateSize * dtypeSize);
    } else {
        userWorkspaceSize[0] = static_cast<size_t>(SYS_WORKSPACE_SIZE);
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(SwigluGatedMlp)
    .Tiling(TilingForSwigluGatedMlp)
    .TilingParse<SwigluGatedMlpCompileInfo>(TilingPrepareForSwigluGatedMlp);

}  // namespace optiling
