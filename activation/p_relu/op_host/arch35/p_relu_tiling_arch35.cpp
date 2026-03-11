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
 * \file p_relu_tiling_arch35.cpp
 * \brief
 */
#include "p_relu_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/p_relu_struct.h"
#include "../../op_kernel/arch35/p_relu_dag.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"

using namespace AscendC;
using namespace ge;
using namespace PreluOp;
using namespace Ops::NN::OpTiling;

namespace optiling {
static constexpr uint64_t PRELU_COMMON_TILING_PRIORITY = 0;
const int64_t ASCEND_WORKSPACE = 16777216; // 16M
static const int64_t DIM_NUM_NHWC = 4;
static const int64_t DIM_NUM_NC1HWC0 = 5;
static const int64_t NC1HWC0_DIM_INDEX_C0 = 4;
static const int64_t DIM_NUM_NDC1HWC0 = 6;
static const int64_t NDC1HWC0_DIM_INDEX_C0 = 5;
static const int64_t NDC1HWC0_DIM_INDEX_C1 = 2;

ge::graphStatus PreluTiling::GetShapeAttrsInfo()
{
    return ge::GRAPH_SUCCESS;
}

bool PreluTiling::IsCapable()
{
    return true;
}

ge::graphStatus PreluTiling::DoOpTiling()
{
    // OP_LOGD(context_->GetNodeName(), "PreluTiling RunTiling enter.");
    // auto xInputDesc = context_->GetInputDesc(0);
    // OP_CHECK_NULL_WITH_CONTEXT(context_, xInputDesc);
    // ge::DataType xInputDtype = xInputDesc->GetDataType();
    // OPS_ERR_IF(
    //     xInputDtype != ge::DT_FLOAT16 && xInputDtype != ge::DT_BF16 && xInputDtype != ge::DT_FLOAT,
    //     VECTOR_INNER_ERR_REPORT_TILIING(
    //         context_->GetNodeName(), "input x dtype %s not supported, only support [float16, bfloat16, float32].",
    //         ge::TypeUtils::DataTypeToSerialString(xInputDtype).c_str()),
    //     return ge::GRAPH_FAILED);

    // auto weightInputDesc = context_->GetInputDesc(1);
    // OP_CHECK_NULL_WITH_CONTEXT(context_, weightInputDesc);
    // ge::DataType weightInputDtype = weightInputDesc->GetDataType();
    // OPS_ERR_IF(
    //     xInputDtype != weightInputDtype,
    //     VECTOR_INNER_ERR_REPORT_TILIING(
    //         context_->GetNodeName(), "input weight dtype %s not equal input x dtype %s.",
    //         ge::TypeUtils::DataTypeToSerialString(weightInputDtype).c_str(),
    //         ge::TypeUtils::DataTypeToSerialString(xInputDtype).c_str()),
    //     return ge::GRAPH_FAILED);

    // auto outputDesc = context_->GetOutputDesc(0);
    // OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    // ge::DataType outputDtype = outputDesc->GetDataType();
    // OPS_ERR_IF(
    //     outputDtype != xInputDtype,
    //     VECTOR_INNER_ERR_REPORT_TILIING(
    //         context_->GetNodeName(), "output y dtype %s not same as input x %s.",
    //         ge::TypeUtils::DataTypeToSerialString(outputDtype).c_str(),
    //         ge::TypeUtils::DataTypeToSerialString(xInputDtype).c_str()),
    //     return ge::GRAPH_FAILED);

    // ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    // if (xInputDtype == ge::DT_FLOAT16) {
    //     BroadcastBaseTiling<PreluDAG<half>::OpDag> brcBaseTiling(context_);
    //     baseTilingResult = brcBaseTiling.DoTiling();
    //     OPS_ERR_IF(
    //         baseTilingResult == ge::GRAPH_FAILED,
    //         OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "BroadcastBaseTiling<PreluDAG<half>::OpDag> failed"),
    //         return ge::GRAPH_FAILED);
    //     tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    // } else if (xInputDtype == ge::DT_BF16) {
    //     BroadcastBaseTiling<PreluDAG<bfloat16_t>::OpDag> brcBaseTiling(context_);
    //     baseTilingResult = brcBaseTiling.DoTiling();
    //     OPS_ERR_IF(
    //         baseTilingResult == ge::GRAPH_FAILED,
    //         OPS_REPORT_VECTOR_INNER_ERR(
    //             context_->GetNodeName(), "BroadcastBaseTiling<PreluDAG<bfloat16_t>::OpDag> failed"),
    //         return ge::GRAPH_FAILED);
    //     tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    // } else if (xInputDtype == ge::DT_FLOAT) {
    //     BroadcastBaseTiling<PreluDAG<float>::OpDag> brcBaseTiling(context_);
    //     baseTilingResult = brcBaseTiling.DoTiling();
    //     OPS_ERR_IF(
    //         baseTilingResult == ge::GRAPH_FAILED,
    //         OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "BroadcastBaseTiling<PreluDAG<float>::OpDag> failed"),
    //         return ge::GRAPH_FAILED);
    //     tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    // } else {
    //     VECTOR_INNER_ERR_REPORT_TILIING(
    //         context_->GetNodeName(), "input dtype %s not supported, only support [float16, bfloat16, float32].",
    //         ge::TypeUtils::DataTypeToSerialString(xInputDtype).c_str());
    //     return ge::GRAPH_FAILED;
    // }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PreluTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t PreluTiling::GetTilingKey() const
{
    return tilingKey;
}

ge::graphStatus PreluTiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PreluTiling::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PreluTiling::GetPlatformInfo()
{
    return ge::GRAPH_SUCCESS;
}

static void InitBroadCastShape(gert::Shape& broadcast_weight_shape, size_t dim_size)
{
    // broadcast_weight_shape.SetDimNum(0);
    // for (size_t i = 0; i < dim_size; i++) {
    //     broadcast_weight_shape.AppendDim(1);
    // }
}
static void ExpandBroadCastShape(const gert::Shape& shape_w, gert::Shape& broadcast_weight_shape, size_t dim_size)
{
    // broadcast_weight_shape.SetDimNum(0);
    // broadcast_weight_shape.AppendDim(1);
    // for (size_t i = 0; i < dim_size; i++) {
    //     broadcast_weight_shape.AppendDim(shape_w.GetDim(i));
    // }
}

static bool CheckBroadCastShape(
    const gert::TilingContext* context, const gert::Shape& shape_x, const gert::Shape& shape_w)
{
    // gert::Shape input_shape_x;
    // gert::Shape input_shape_w;

    // for (size_t i = 0; i < shape_x.GetDimNum(); i++) {
    //     input_shape_x.AppendDim(shape_x.GetDim(i));
    // }
    // for (size_t i = 0; i < shape_w.GetDimNum(); i++) {
    //     input_shape_w.AppendDim(shape_w.GetDim(i));
    // }

    // // exchange them
    // if (input_shape_x.GetDimNum() < input_shape_w.GetDimNum()) {
    //     gert::Shape& shape_tmp = input_shape_x;
    //     input_shape_x = input_shape_w;
    //     input_shape_w = shape_tmp;
    // }

    // size_t begin = input_shape_x.GetDimNum() - input_shape_w.GetDimNum();
    // for (size_t i = begin; i < input_shape_x.GetDimNum(); i++) {
    //     if ((input_shape_x[i] != input_shape_w[i - begin]) && (input_shape_x[i] != 1) &&
    //         (input_shape_w[i - begin] != 1)) {
    //         VECTOR_INNER_ERR_REPORT_TILIING(
    //             context->GetNodeName(), "The %s's dimensions does not match the broadcast rule(%lu %lu).",
    //             context->GetNodeName(), input_shape_x[i], input_shape_w[i - begin]);
    //         return false;
    //     }
    // }
    return true;
}

static bool GetWeightShapeForUnknownRank(
    gert::TilingContext* context, const gert::Shape& shape_x, const ge::Format format_x, const gert::Shape& shape_w,
    gert::Shape& broadcast_weight_shape)
{
    // const size_t input_x_rank_num = shape_x.GetDimNum();
    // const size_t input_w_rank_num = shape_w.GetDimNum();

    // if (format_x == FORMAT_NC1HWC0) {
    //     if (input_w_rank_num != DIM_NUM_NC1HWC0) {
    //         if (input_w_rank_num == 1) {
    //             InitBroadCastShape(broadcast_weight_shape, DIM_NUM_NC1HWC0);
    //         } else {
    //             OP_TILING_CHECK(
    //                 !CheckBroadCastShape(context, shape_x, shape_w),
    //                 OP_LOGW(context->GetNodeName(), "Input x and weight shape can't broadcast!"), return false);
    //         }
    //     } else {
    //         InitBroadCastShape(broadcast_weight_shape, DIM_NUM_NC1HWC0);
    //         broadcast_weight_shape[1] = shape_x.GetDim(1);
    //         broadcast_weight_shape[NC1HWC0_DIM_INDEX_C0] = shape_x.GetDim(NC1HWC0_DIM_INDEX_C0);
    //     }
    // } else if (format_x == FORMAT_NDC1HWC0) {
    //     if (input_w_rank_num != DIM_NUM_NDC1HWC0) {
    //         if (input_w_rank_num == 1) {
    //             InitBroadCastShape(broadcast_weight_shape, DIM_NUM_NDC1HWC0);
    //         } else {
    //             OP_TILING_CHECK(
    //                 !CheckBroadCastShape(context, shape_x, shape_w),
    //                 OP_LOGW(context->GetNodeName(), "Input x and weight shape can't broadcast!"), return false);
    //         }
    //     } else {
    //         InitBroadCastShape(broadcast_weight_shape, DIM_NUM_NDC1HWC0);
    //         broadcast_weight_shape[NDC1HWC0_DIM_INDEX_C1] = shape_x.GetDim(NDC1HWC0_DIM_INDEX_C1);
    //         broadcast_weight_shape[NDC1HWC0_DIM_INDEX_C0] = shape_x.GetDim(NDC1HWC0_DIM_INDEX_C0);
    //     }
    // } else if (format_x == FORMAT_FRACTAL_NZ) {
    //     if (input_w_rank_num == 1 and shape_w.GetDim(0) == 1) {
    //         InitBroadCastShape(broadcast_weight_shape, input_x_rank_num);
    //     } else if (input_w_rank_num == 1) {
    //         InitBroadCastShape(broadcast_weight_shape, input_x_rank_num);
    //         broadcast_weight_shape[0] = shape_x.GetDim(0);
    //         broadcast_weight_shape[input_x_rank_num - 1] = shape_x.GetDim(input_x_rank_num - 1);
    //     } else {
    //         OP_TILING_CHECK(
    //             !CheckBroadCastShape(context, shape_x, shape_w),
    //             OP_LOGW(context->GetNodeName(), "Input x and weight shape can't broadcast!"), return false);
    //     }
    // } else if (format_x == FORMAT_NHWC and input_x_rank_num == DIM_NUM_NHWC) {
    //     if ((input_w_rank_num == 1 and shape_w.GetDim(0) != shape_x.GetDim(input_x_rank_num - 1) and
    //          shape_w.GetDim(0) != 1) or
    //         (input_w_rank_num != 1 and input_w_rank_num != input_x_rank_num - 1)) {
    //         OP_TILING_CHECK(
    //             !CheckBroadCastShape(context, shape_x, shape_w),
    //             OP_LOGW(context->GetNodeName(), "Input x and weight shape can't broadcast!"), return false);
    //     } else if (input_w_rank_num == 1) {
    //         InitBroadCastShape(broadcast_weight_shape, input_x_rank_num);
    //         broadcast_weight_shape[input_x_rank_num - 1] = shape_x.GetDim(input_x_rank_num - 1);
    //     } else {
    //         ExpandBroadCastShape(shape_w, broadcast_weight_shape, input_w_rank_num);
    //     }
    // } else if (input_x_rank_num == 1) {
    //     if (shape_w.GetDim(0) != 1 or input_w_rank_num != 1) {
    //         OP_TILING_CHECK(
    //             !CheckBroadCastShape(context, shape_x, shape_w),
    //             OP_LOGW(context->GetNodeName(), "Input x and weight shape can't broadcast!"), return false);
    //     } else {
    //         broadcast_weight_shape.SetDimNum(0);
    //         broadcast_weight_shape.AppendDim(1);
    //     }
    // } else {
    //     if ((shape_w.GetDim(0) != shape_x.GetDim(1) and shape_w.GetDim(0) != 1) or
    //         (input_w_rank_num != 1 and input_w_rank_num != input_x_rank_num - 1) or format_x == FORMAT_NDHWC) {
    //         OP_TILING_CHECK(
    //             !CheckBroadCastShape(context, shape_x, shape_w),
    //             OP_LOGW(context->GetNodeName(), "Input x and weight shape can't broadcast!"), return false);
    //     } else if (input_w_rank_num == 1) {
    //         InitBroadCastShape(broadcast_weight_shape, input_x_rank_num);
    //         broadcast_weight_shape[1] = shape_w.GetDim(0);
    //     } else {
    //         ExpandBroadCastShape(shape_w, broadcast_weight_shape, input_w_rank_num);
    //     }
    // }
    // OP_LOGD(context->GetNodeName(), "the weight shape is %s.", ops::ToString(broadcast_weight_shape).c_str());
    return true;
}

static ge::graphStatus Tiling4PReluNotRegbaseSoc(gert::TilingContext* context)
{
    // auto input_desc = context->GetInputShape(0);
    // OP_CHECK_NULL_WITH_CONTEXT(context, input_desc);
    // auto& input_shape_x = ops::EnsureNotScalar(input_desc->GetStorageShape());
    // const size_t input_shape_x_rank = input_shape_x.GetDimNum();
    // OP_LOGD(context->GetNodeName(), "input x shape = %s.", ops::ToString(input_shape_x).c_str());

    // // get and check input format and shape
    // auto src_td = context->GetInputDesc(0);
    // OP_CHECK_NULL_WITH_CONTEXT(context, src_td);
    // ge::DataType type = src_td->GetDataType();

    // auto input_desc_w = context->GetInputShape(1);
    // OP_CHECK_NULL_WITH_CONTEXT(context, input_desc_w);
    // auto& input_shape_weight = ops::EnsureNotScalar(input_desc_w->GetStorageShape());
    // const size_t input_shape_weight_rank = input_shape_weight.GetDimNum();
    // OP_LOGD(context->GetNodeName(), "weight shape = %s.", ops::ToString(input_shape_weight).c_str());

    // auto compile_info = reinterpret_cast<const PReluCompileInfo*>(context->GetCompileInfo());
    // OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    // OP_CHECK_NULL_WITH_CONTEXT(context, compile_info->dsl_compile_info);
    // OP_LOGD(context->GetNodeName(), "is_unknown_rank : [%d]", compile_info->is_unknown_rank);

    // vector<gert::Shape> input_shapes;
    // gert::Shape broadcast_weight_shape;

    // if (compile_info->is_unknown_rank) {
    //     broadcast_weight_shape = input_shape_weight;
    //     OP_TILING_CHECK(
    //         !GetWeightShapeForUnknownRank(
    //             context, input_shape_x, static_cast<ge::Format>(ge::GetPrimaryFormat(src_td->GetStorageFormat())),
    //             input_shape_weight, broadcast_weight_shape),
    //         VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "do GetWeightShapeForUnknownRank failed."),
    //         return GRAPH_FAILED);
    //     input_shapes = {input_shape_x, broadcast_weight_shape};
    // } else if (input_shape_weight_rank == input_shape_x_rank) {
    //     // when shape rank is equal, no need to fix the shape
    //     // like [15, 16, 15, 16] [1, 16, 1, 1]
    //     input_shapes = {input_shape_x, input_shape_weight};
    // } else {
    //     const vector<int64_t>& shape = compile_info->broadcast_weight_shape;

    //     OP_TILING_CHECK(
    //         input_shape_x.GetDimNum() < shape.size(),
    //         VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "shape of weight is lager than shape of x"),
    //         return GRAPH_FAILED);

    //     for (size_t i = 0; i < shape.size(); i++) {
    //         broadcast_weight_shape.AppendDim(shape[i] == -1 ? input_shape_x[i] : shape[i]);
    //     }
    //     input_shapes = {input_shape_x, broadcast_weight_shape};
    // }

    // OpInfo eletwise_info(compile_info->dsl_compile_info.get());
    // eletwise_info.SetInputShape(&input_shapes);
    // eletwise_info.SetInputType(&type);
    // OP_TILING_CHECK(
    //     !DoAutoTiling(context, &eletwise_info),
    //     VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "call DoTiling failed"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4PRelu(gert::TilingContext* context)
{
    if (IsRegbaseSocVersion(context)) {
        PreluTiling tiling(context);
        return tiling.DoTiling();
    }
    return Tiling4PReluNotRegbaseSoc(context);
}

ge::graphStatus TilingPrepare4PRelu(gert::TilingParseContext* context)
{
    // OP_LOGD(context->GetNodeName(), "begin to do TilingPrepare4PRelu.");
    // auto compile_info = GetCompileInfoPtr<PReluCompileInfo>(context);
    // OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    // std::unique_ptr<nlohmann::json> parsed_object_cinfo = GetCompileInfoJson(context);
    // OP_CHECK_NULL_WITH_CONTEXT(context, parsed_object_cinfo);
    // if (IsRegbaseSocVersion(context)) {
    //     OP_LOGD("ElewiseTiling", "Current is regbase soc version.");
    //     fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    //     OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    //     auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    //     compile_info->coreNum = ascendcPlatform.GetCoreNumAiv();
    //     ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compile_info->ubSize);
    //     return ge::GRAPH_SUCCESS;
    // }
    // compile_info->dsl_compile_info = ParseAutoTiling(context, *parsed_object_cinfo);
    // OP_CHECK_NULL_WITH_CONTEXT(context, compile_info->dsl_compile_info);
    // // get parsed_info.is_unknown_rank value
    // ReadCompileItem(*parsed_object_cinfo, "is_unknown_rank", compile_info->is_unknown_rank, false);
    // if (!compile_info->is_unknown_rank) {
    //     OP_TILING_CHECK(
    //         !ReadCompileItem(*parsed_object_cinfo, "broadcast_weight_shape", compile_info->broadcast_weight_shape),
    //         VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "ParseForPRelu get broadcast_weight_shape error"),
    //         return GRAPH_FAILED);
    // }

    // OP_LOGD(context->GetNodeName(), "end to do TilingPrepare4PRelu.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PRelu).Tiling(Tiling4PRelu).TilingParse<BroadcastCompileInfo>(TilingPrepare4PRelu);
REGISTER_OPS_TILING_TEMPLATE(PRelu, PreluTiling, PRELU_COMMON_TILING_PRIORITY);
} // namespace optiling