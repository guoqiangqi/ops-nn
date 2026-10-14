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
 * \file softmax_focal_loss_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include <algorithm>
#include "platform/platform_info.h"
#include <string>
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

namespace {
constexpr uint64_t INPUT_PRED_IDX = 0;
constexpr uint64_t INPUT_TARGET_IDX = 1;
constexpr uint64_t OUTPUT_Y_IDX = 0;
constexpr size_t ATTR_REDUCTION_IDX = 2; // gamma(0), alpha(1), reduction(2) —— 与 def.cpp 声明序一致
} // namespace

namespace ops {
static graphStatus InferShape4SoftmaxFocalLoss(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4SoftmaxFocalLoss.");
    const gert::Shape* predShape = context->GetInputShape(INPUT_PRED_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, predShape);
    const gert::Shape* targetShape = context->GetInputShape(INPUT_TARGET_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    if (!Ops::Base::IsUnknownRank(*predShape) && !Ops::Base::IsUnknownRank(*targetShape)) {
        OP_CHECK_IF(
            predShape->GetDimNum() != targetShape->GetDimNum(),
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                context->GetNodeName(), "target", std::to_string(targetShape->GetDimNum()), "must equal pred.dimNum"),
            return ge::GRAPH_FAILED);
    }

    // ── 输出形状由 reduction 决定(接口的正确语义), 当前实现只覆盖 "none" ──────────────
    // 声明面按通用 loss 契约给出三值(none/mean/sum, 默认 mean), 与 A2 原型一致;
    // 实现面当前只做 "none"(对标 A2: canndev softmax_focal_loss.py:211 同样只放行 none),
    // 其余取值在此**显式报错**而不是静默按 none 推导 —— 这样既朝正确方向演进(将来补齐
    // mean/sum 时只需把下面的分支换成 SetDimNum(0)), 又不会给出一个自己不实现的语义。
    //   · reduction == "none" : y 与 pred 同形(逐行 loss 广播回整行, 对齐 A2 计算侧)
    //   · reduction == mean/sum: 数学上是标量(应 SetDimNum(0)), **当前未实现 ⇒ 报错**
    // ⚠ 本文件对**所有 soc** 生效, 故按 soc 门控: 只有 A5(Ascend950/arch35) 走下面的
    // "读 reduction 并对未实现取值显式拒收"; 拿不到 platform 或非 Ascend950 一律保持原行为
    // (y 与 pred 同形、不读属性), 确保 A2/A3/310P 的既有行为**一字不变**。
    // 门控写法照姊妹算子 multi_add_rms_norm_dynamic_quant_infershape.cpp:113-118。
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    const bool isAscend950 = (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
                                  platformInfo, optionalInfo) == ge::GRAPH_SUCCESS) &&
                             (platformInfo.str_info.short_soc_version == "Ascend950");
    if (isAscend950) {
        const auto* attrs = context->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
        const char* reduction = (attrs->GetAttrNum() > ATTR_REDUCTION_IDX) ?
                                    attrs->GetAttrPointer<char>(ATTR_REDUCTION_IDX) :
                                    nullptr;
        // 属性缺省时框架按原型物化为 "mean"; 取不到指针时按**声明默认值**处理, 不得回落成 "none"
        std::string red = (reduction == nullptr) ? std::string("mean") : std::string(reduction);
        std::transform(red.begin(), red.end(), red.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        OP_CHECK_IF(red != "none",
                    OP_LOGE(context->GetNodeName(),
                            "attr reduction only supports \"none\" currently (mean/sum would reduce y to a scalar "
                            "and are not implemented yet), got %s.",
                            red.c_str()),
                    return ge::GRAPH_FAILED);
    }
    *yShape = *predShape;
    OP_LOGD(context, "InferShape4SoftmaxFocalLoss End.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4SoftmaxFocalLoss(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "InferDataType4SoftmaxFocalLoss Begin.");
    context->SetOutputDataType(OUTPUT_Y_IDX, context->GetInputDataType(INPUT_PRED_IDX));
    OP_LOGD(context, "InferDataType4SoftmaxFocalLoss End.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftmaxFocalLoss)
    .InferShape(InferShape4SoftmaxFocalLoss)
    .InferDataType(InferDataType4SoftmaxFocalLoss);
} // namespace ops
