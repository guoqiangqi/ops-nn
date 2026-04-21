/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! 
 * \file smoothl1lossv2_infershape.cpp
 * \brief SmoothL1LossV2 infer shape
 */
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_PREDICT = 0;
static constexpr int64_t IDX_LABEL   = 1;
static constexpr int64_t IDX_OUTPUT  = 0;

static std::string GetReductionAttr(gert::InferShapeContext* context)
{
        std::string reduction;
    if (context == nullptr) {
        return reduction;
    }
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        // Attr order in op_def: sigma(0), reduction(1)
        auto attr = attrs->GetStr(1);
                if (attr == nullptr) {
                        // UT may provide only reduction as the sole attr at index 0
                        attr = attrs->GetStr(0);
                }
        if (attr != nullptr) {
            reduction = *attr;
        }
    }
    std::transform(reduction.begin(), reduction.end(), reduction.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return reduction;
}

static int32_t GetReductionType(const std::string& reduction)
{
        if (reduction == "none" || reduction == "n") {
                return 0;
        }
        if (reduction == "sum" || reduction == "s") {
                return 1;
        }
        if (reduction == "mean" || reduction == "m") {
                return 2;
        }
        return -1;
}

static int32_t GetReductionType(gert::InferShapeContext* context)
{
        if (context == nullptr) {
                return 2;
        }
        auto attrs = context->GetAttrs();
        if (attrs == nullptr) {
                return 2;
        }

        // Eager/op_api path passes reduction as string attr (index 1). Prefer string only when present.
        std::string reductionStr = GetReductionAttr(context);
        if (!reductionStr.empty()) {
                int32_t reductionFromStr = GetReductionType(reductionStr);
                if (reductionFromStr >= 0) {
                        return reductionFromStr;
                }
        }

        // Compatibility for int-based reduction attrs from aclnn/case flow (0:none, 1:mean, 2:sum).
        // Only check index 1 (reduction slot). Index 0 is sigma(float) and
        // can be permissively converted to int by some runtimes.
        auto pickReductionFromIndex = [&](int idx, bool &ok) -> int32_t {
                ok = false;
                auto iv = attrs->GetInt(idx);
                if (iv == nullptr) {
                        return -1;
                }
                int32_t v = static_cast<int32_t>(*iv);
                if (v < 0 || v > 2) {
                        return -1;
                }
                auto fv = attrs->GetFloat(idx);
                if (fv != nullptr) {
                        float f = *fv;
                        if (std::fabs(f - static_cast<float>(v)) > 1e-6f) {
                                return -1;
                        }
                }
                ok = true;
                return v;
        };

        bool ok1 = false;
        int32_t raw1 = pickReductionFromIndex(1, ok1);
        bool ok0 = false;
        int32_t raw0 = pickReductionFromIndex(0, ok0);

        int32_t rawReduction = -1;
        // Prefer op_def slot reduction(1), fall back to index 0 for legacy case order.
        if (ok1) {
                rawReduction = raw1;
        } else if (ok0) {
                rawReduction = raw0;
        }

        if (rawReduction >= 0) {
                return rawReduction;
        }

        return -1;
}

static ge::graphStatus InferShapeSmoothL1LossV2(gert::InferShapeContext* context)
{
        OP_CHECK_IF(context == nullptr,
                                OP_LOGE(context, "context is nullptr"),
                                return ge::GRAPH_FAILED);

        OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSmoothL1LossV2");

        // get input shapes
        const gert::Shape* predictShape = context->GetInputShape(IDX_PREDICT);
        const gert::Shape* labelShape   = context->GetInputShape(IDX_LABEL);
        OP_CHECK_NULL_WITH_CONTEXT(context, predictShape);
        OP_CHECK_NULL_WITH_CONTEXT(context, labelShape);

        // check rank
        OP_CHECK_IF(predictShape->GetDimNum() != labelShape->GetDimNum(),
            OP_LOGE(context,
                    "Predict and label rank mismatch: %zu vs %zu",
                    predictShape->GetDimNum(),
                    labelShape->GetDimNum()),
            return ge::GRAPH_FAILED);

        // check each dimension
        for (size_t i = 0; i < predictShape->GetDimNum(); ++i) {
                OP_CHECK_IF(predictShape->GetDim(i) != labelShape->GetDim(i),
                                        OP_LOGE(context,
                                                        "Shape mismatch at dim %zu: %ld vs %ld",
                                                        i,
                                                        predictShape->GetDim(i),
                                                        labelShape->GetDim(i)),
                                        return ge::GRAPH_FAILED);
        }

        // get output shape
        gert::Shape* outShape = context->GetOutputShape(IDX_OUTPUT);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

        int32_t reductionType = GetReductionType(context);
        if (reductionType == 0) {
                *outShape = *predictShape;
        } else if (reductionType == 1 || reductionType == 2) {
                // Reduction output is scalar for sum/mean.
                outShape->SetDimNum(0);
        } else {
                OP_LOGE(context, "Invalid reduction attr");
                return ge::GRAPH_FAILED;
        }

        OP_LOGD(context->GetNodeName(), "End to do InferShapeSmoothL1LossV2");
        return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SmoothL1LossV2).InferShape(InferShapeSmoothL1LossV2);

} // namespace ops
