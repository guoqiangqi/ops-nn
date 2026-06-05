/**
 * @file softmax_cross_entropy_with_logits.cpp
 * @brief Host side implementation: OpDef, InferShape, TilingFunc
 * @copyright Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
 /**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "softmax_cross_entropy_with_logits_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "graph/utils/type_utils.h"

namespace optiling {

constexpr int64_t MAX_SUPPORT_DIMS_NUMS = 8;
constexpr int64_t UB_SAFE_SIZE = 224 * 1024;

class SoftmaxCrossEntropyWithLogits : public OpDef {
public:
    SoftmaxCrossEntropyWithLogits(const char* name) : OpDef(name) {
        this->Input("input_features")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("input_labels")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("loss")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetTiling(optiling::TilingFunc);
        this->InferShape(ge::InferShape);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(SoftmaxCrossEntropyWithLogits);

static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const auto* featuresShape = context->GetInputShape(0);
    const auto* labelsShape = context->GetInputShape(1);
    auto* lossShape = context->GetOutputShape(0);

    if (featuresShape == nullptr || labelsShape == nullptr || lossShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto featuresDims = featuresShape->GetStorageShape().GetDims();

    if (featuresShape->GetStorageShape().GetShapeSize() == 0) {
        *lossShape = *featuresShape;
        return ge::GRAPH_SUCCESS;
    }

    if (featuresDims.size() < 1 || featuresDims.size() > MAX_SUPPORT_DIMS_NUMS) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType featuresDtype = context->GetInputDesc(0)->GetDataType();
    const ge::DataType labelsDtype = context->GetInputDesc(1)->GetDataType();
    if (featuresDtype != labelsDtype) {
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> lossDims = featuresDims;
    lossDims.back() = 1;
    lossShape->GetStorageShape().SetDimNum(lossDims.size());
    for (size_t i = 0; i < lossDims.size(); ++i) {
        lossShape->GetStorageShape().SetDim(i, lossDims[i]);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    auto* tiling = context->GetTilingData<SoftmaxCrossEntropyWithLogitsTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto* featuresShape = context->GetInputShape(0);
    if (featuresShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto featuresDims = featuresShape->GetStorageShape().GetDims();
    const int64_t numClasses = featuresDims.back();
    const int64_t featuresSize = featuresShape->GetStorageShape().GetShapeSize();
    const int64_t batchSize = featuresSize / numClasses;

    const ge::DataType featuresDtype = context->GetInputDesc(0)->GetDataType();
    uint32_t dtypeSize = 0;
    if (featuresDtype == ge::DT_FLOAT16) {
        dtypeSize = 2;
    } else if (featuresDtype == ge::DT_FLOAT) {
        dtypeSize = 4;
    } else {
        return ge::GRAPH_FAILED;
    }

    uint32_t isNCHW = (featuresDims.size() == 4) ? 1 : 0;

    const auto* platformInfo = context->GetPlatformInfo();
    uint32_t coreNum = 1;
    if (platformInfo != nullptr) {
        coreNum = platformInfo->GetCoreNum();
    }

    uint32_t blockBatchLen = (batchSize + coreNum - 1) / coreNum;

    uint32_t needTile = 0;
    uint32_t tileLen = static_cast<uint32_t>(numClasses);
    const uint64_t singleSampleBytes = static_cast<uint64_t>(numClasses) * dtypeSize * 2;
    const uint64_t reservedBytes = singleSampleBytes + 2048;
    if (reservedBytes > UB_SAFE_SIZE) {
        needTile = 1;
        tileLen = static_cast<uint32_t>((UB_SAFE_SIZE - 2048) / (dtypeSize * 2));
        tileLen = (tileLen / 16) * 16;
        if (tileLen < 16) tileLen = 16;
    }

    tiling->set_batchSize(static_cast<uint32_t>(batchSize));
    tiling->set_numClasses(static_cast<uint32_t>(numClasses));
    tiling->set_blockBatchLen(blockBatchLen);
    tiling->set_dtypeSize(dtypeSize);
    tiling->set_tileLen(tileLen);
    tiling->set_needTile(needTile);
    tiling->set_isNCHW(isNCHW);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
