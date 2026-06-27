/* -------------------------------------------------------------------------
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ------------------------------------------------------------------------- */

#include "aclnn_fused_patch_mlp_tiling.h"
#include "register/op_def_registry.h"

using namespace std;

// ★ 修复: 添加除零保护
static uint32_t RoundUp(uint32_t val, uint32_t align)
{
    if (align == 0) {
        return val;
    }
    return (val + align - 1) / align * align;
}

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* biasShape = context->GetInputShape(2);

    int64_t N = xShape->GetStorageShape().GetDim(0);
    int64_t inFeatures = xShape->GetStorageShape().GetDim(1);
    int64_t totalBias = biasShape->GetStorageShape().GetDim(0);

    // ★ 修复: 添加空指针检查，与 InferShape 保持一致
    int64_t numLayers = 3;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pNumLayers = attrs->GetInt(0);
        if (pNumLayers != nullptr) {
            numLayers = *pNumLayers;
        }
    }

    // ★ 修复: 防止除零，与 InferShape 保持一致
    int64_t hiddenSize = (numLayers > 0) ? (totalBias / numLayers) : totalBias;

    FusedPatchMlpTilingData tiling;
    tiling.set_totalN(static_cast<uint32_t>(N));
    tiling.set_inFeatures(static_cast<uint32_t>(inFeatures));
    tiling.set_hiddenSize(static_cast<uint32_t>(hiddenSize));
    tiling.set_numLayers(static_cast<uint32_t>(numLayers));
    tiling.set_firstInDim(static_cast<uint32_t>(inFeatures));

    constexpr uint32_t kUBBytes = 448 * 1024u;
    constexpr uint32_t kBlockDim = 8;
    constexpr uint32_t kMinM = 16, kMaxM = 128;
    constexpr uint32_t kMinK = 16, kMaxK = 256;

    uint32_t h = static_cast<uint32_t>(hiddenSize);
    uint32_t maxIn = static_cast<uint32_t>(inFeatures) > h ? static_cast<uint32_t>(inFeatures) : h;

    uint32_t tileK = static_cast<uint32_t>(inFeatures);
    if (tileK > kMaxK)
        tileK = kMaxK;
    if (tileK < kMinK)
        tileK = kMinK;
    tileK = RoundUp(tileK, 16);

    uint32_t tileN = RoundUp(h, 16);

    uint32_t fixedBytes = (tileK * h + h + h) * 2u;
    uint32_t bytesPerRow = (maxIn + h) * 2u;
    uint32_t tileM = (fixedBytes < kUBBytes) ? (kUBBytes - fixedBytes) / bytesPerRow : kMinM;
    if (tileM < kMinM)
        tileM = kMinM;
    if (tileM > kMaxM)
        tileM = kMaxM;
    tileM = RoundUp(tileM, 16);

    tiling.set_tileM(tileM);
    tiling.set_tileN(tileN);
    tiling.set_tileK(tileK);

    context->SetBlockDim(kBlockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* biasShape = context->GetInputShape(2);

    int64_t N = xShape->GetDim(0);
    int64_t totalBias = biasShape->GetDim(0);

    int64_t numLayers = 3;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pNum = attrs->GetInt(0);
        if (pNum != nullptr)
            numLayers = *pNum;
    }

    int64_t hiddenSize = (numLayers > 0) ? (totalBias / numLayers) : totalBias;

    gert::Shape* yShape = context->GetOutputShape(0);
    yShape->SetDim(0, N);
    yShape->SetDim(1, hiddenSize);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class FusedPatchMlp : public OpDef {
public:
    explicit FusedPatchMlp(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("biases")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("num_layers").Int();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(FusedPatchMlp);

} // namespace ops
