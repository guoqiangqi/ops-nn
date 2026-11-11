/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "platform/platform_info.h"
#include "op_common/op_host/util/op_const_def.h"
#include "acl/acl_platform.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include <algorithm>
#include <cstdlib>
#include <list>
#include <set>
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;
namespace ops {
// NpuArch 3510/9201 覆盖 Ascend950/Ascend350/Ascend960dt(不支持NC1HWC0, mask随x), 运行时API获取arch
const std::set<int32_t> kSupportedNpuArchs = {static_cast<int32_t>(Ops::Base::DAV_3510),
                                              static_cast<int32_t>(Ops::Base::DAV_9201)};
// mask 为 uint1 的 NpuArch 集合:
// 2201(Ascend910B/910_93)/3510(Ascend950/350)/9201(Ascend960DT)/3505(Ascend031)/3002(Ascend310B)
const std::set<int32_t> kUint1MaskNpuArchs = {
    static_cast<int32_t>(Ops::Base::DAV_2201), static_cast<int32_t>(Ops::Base::DAV_3510),
    static_cast<int32_t>(Ops::Base::DAV_9201), static_cast<int32_t>(Ops::Base::DAV_3505),
    static_cast<int32_t>(Ops::Base::DAV_3002)};
// AS31XM1 无 NpuArch 映射，保留 soc 名兼容
constexpr char kUint1MaskSocFallback[] = "AS31XM1";
constexpr size_t SHAPE_4D_SIZE = 4;
constexpr int64_t LAST_DIM_EIGHT = 8;
constexpr int64_t NUM_ZERO = 0;
constexpr int64_t NUM_ONE = 1;
constexpr int64_t NUM_TWO = 2;
constexpr int64_t NUM_THREE = 3;

using InferShapeMaskFunc = void (*)(const gert::Shape*, bool, gert::Shape*);

static const std::vector<std::pair<int64_t, int64_t>> kBlockDimMap = {
    {32, 32},
    {16, 16},
};

static void InferShapeMaskNHWC(const gert::Shape* in_shape, bool bint8, gert::Shape* out_shape)
{
    constexpr size_t c_dim = 3;
    for (size_t i = 0; i < SHAPE_4D_SIZE - 1; i++) {
        if (1 == i) {
            out_shape->AppendDim(bint8 ?
                                     ((in_shape->GetDim(c_dim) + kBlockDimMap[0].first - 1) / kBlockDimMap[0].first) :
                                     ((in_shape->GetDim(c_dim) + kBlockDimMap[1].first - 1) / kBlockDimMap[1].first));
        }
        out_shape->AppendDim(in_shape->GetDim(i));
    }
    out_shape->AppendDim(bint8 ? kBlockDimMap[0].second : kBlockDimMap[1].second);
}

static void InferShapeMaskNCHW(const gert::Shape* in_shape, bool bint8, gert::Shape* out_shape)
{
    constexpr size_t c_dim = 1;
    for (size_t i = 0; i < SHAPE_4D_SIZE; i++) {
        if (c_dim == i) {
            out_shape->AppendDim(bint8 ?
                                     ((in_shape->GetDim(c_dim) + kBlockDimMap[0].first - 1) / kBlockDimMap[0].first) :
                                     ((in_shape->GetDim(c_dim) + kBlockDimMap[1].first - 1) / kBlockDimMap[1].first));
        } else {
            out_shape->AppendDim(in_shape->GetDim(i));
        }
    }
    out_shape->AppendDim(bint8 ? kBlockDimMap[0].second : kBlockDimMap[1].second);
}

static void InferShapeMaskHWCN(const gert::Shape* in_shape, bool bint8, gert::Shape* out_shape)
{
    constexpr size_t h_dim = 0;
    constexpr size_t w_dim = 1;
    constexpr size_t c_dim = 2;
    constexpr size_t n_dim = 3;
    for (size_t i = 0; i < SHAPE_4D_SIZE; i++) {
        if (NUM_ZERO == i) {
            out_shape->AppendDim(in_shape->GetDim(n_dim));
        } else if (NUM_ONE == i) {
            out_shape->AppendDim(bint8 ?
                                     ((in_shape->GetDim(c_dim) + kBlockDimMap[0].first - 1) / kBlockDimMap[0].first) :
                                     ((in_shape->GetDim(c_dim) + kBlockDimMap[1].first - 1) / kBlockDimMap[1].first));
        } else if (NUM_TWO == i) {
            out_shape->AppendDim(in_shape->GetDim(h_dim));
        } else if (NUM_THREE == i) {
            out_shape->AppendDim(in_shape->GetDim(w_dim));
        }
    }
    out_shape->AppendDim(bint8 ? kBlockDimMap[0].second : kBlockDimMap[1].second);
}

static const std::vector<std::pair<ge::Format, InferShapeMaskFunc>> kFuncMap = {
    {ge::FORMAT_NHWC, InferShapeMaskNHWC},
    {ge::FORMAT_NCHW, InferShapeMaskNCHW},
    {ge::FORMAT_HWCN, InferShapeMaskHWCN},
};

static ge::graphStatus CheckShape(const gert::InferShapeContext* context, const gert::Shape* origin_shape)
{
    auto dimNum = origin_shape->GetDimNum();
    if (dimNum >= 1) {
        if (origin_shape->GetDim(dimNum - 1) % LAST_DIM_EIGHT != 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(*origin_shape),
                                                  "Shape[dimNum-1] of this parameter must be exactly divided by 8");
            return ge::GRAPH_FAILED;
        }
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(dimNum),
                                                 "The shape dim of x must be > 0");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

template <typename T>
static std::string ConcatString(const T& arg)
{
    std::ostringstream oss;
    oss << arg;
    return oss.str();
}

template <typename T, typename... Ts>
static std::string ConcatString(const T& arg, const Ts&... arg_left)
{
    std::ostringstream oss;
    oss << arg;
    oss << ConcatString(arg_left...);
    return oss.str();
}

static ge::graphStatus InferShape4ReluV2(gert::InferShapeContext* context)
{
    auto src_td = context->GetInputDesc(0);
    OP_CHECK_IF(
        src_td == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "relu_v2" : (context)->GetNodeName()), "x"),
        return ge::GRAPH_FAILED);
    auto origin_format = src_td->GetOriginFormat();
    auto dtype = src_td->GetDataType();
    bool bint8 = (dtype == ge::DT_UINT8 || dtype == ge::DT_INT8);
    auto origin_shape = context->GetOptionalInputShape(0);
    OP_CHECK_IF(
        origin_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() == nullptr ? "relu_v2" : context->GetNodeName()), "x"),
        return ge::GRAPH_FAILED);
    auto x_shape = context->GetInputShape(0);
    OP_CHECK_IF(
        x_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "relu_v2" : (context)->GetNodeName()), "x"),
        return ge::GRAPH_FAILED);
    auto y_shape = context->GetOutputShape(0);
    if (y_shape == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "relu_v2" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object y_shape is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object y_shape is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    OP_CHECK_IF(CheckShape(context, origin_shape) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Check shape failed!"), return ge::GRAPH_FAILED;);
    *y_shape = *x_shape;
    auto mask_shape = context->GetOutputShape(1);
    if (mask_shape == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "relu_v2" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object mask_shape is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object mask_shape is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        const std::string msgOpName = (context == nullptr || context->GetNodeName() == nullptr ?
                                           "relu_v2" :
                                           context->GetNodeName());
        const std::string msgReason = (std::string(__func__) + ": " + "Cannot get platform info!");
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
        return ge::GRAPH_FAILED;
    }
    // arch 获取走 aclplatformGetDeviceInfo 运行时 API(上游 #13819 同款): soc_info.arch_type 真机不可靠
    // AS31XM1 soc 名兜底仍用 short_soc_version 字符串(该字段真机可用)
    char archBuf[64] = {0};
    aclError archRet = aclplatformGetDeviceInfo(ACL_PLATFORM_NPU_ARCH, archBuf, sizeof(archBuf));
    OP_CHECK_IF(archRet != ACL_SUCCESS, OP_LOGE(context->GetNodeName(), "Failed to get npu arch."),
                return ge::GRAPH_FAILED);
    if (kSupportedNpuArchs.count(std::atoi(archBuf)) != 0) {
        // 950/350/960dt不支持NC1HWC0
        *mask_shape = *x_shape;
        return GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        origin_shape->GetDimNum() != SHAPE_4D_SIZE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(origin_shape->GetDimNum()),
                                                 "The shape dim of x must be 4"),
        return GRAPH_FAILED);
    mask_shape->SetDimNum(0);
    auto it = std::find_if(kFuncMap.begin(), kFuncMap.end(),
                           [&origin_format](const std::pair<ge::Format, InferShapeMaskFunc>& item) -> bool {
                               return item.first == origin_format;
                           });
    OP_CHECK_IF(
        it == kFuncMap.end(),
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "x", Ops::Base::ToString(origin_format), "NHWC, NCHW, HWCN"),
        return GRAPH_FAILED);
    it->second(origin_shape, bint8, mask_shape);

    return ge::GRAPH_SUCCESS;
}

static bool IsUint1MaskArch(const fe::PlatformInfo& platformInfo)
{
    // arch 获取走 aclplatformGetDeviceInfo 运行时 API(上游 #13819 同款): soc_info.arch_type 真机不可靠
    // AS31XM1 soc 名兜底仍用 short_soc_version 字符串(该字段真机可用)
    char archBuf[64] = {0};
    if (aclplatformGetDeviceInfo(ACL_PLATFORM_NPU_ARCH, archBuf, sizeof(archBuf)) != ACL_SUCCESS) {
        return false;
    }
    return kUint1MaskNpuArchs.count(std::atoi(archBuf)) != 0 ||
           platformInfo.str_info.short_soc_version == kUint1MaskSocFallback;
}

static ge::graphStatus InferDataType4ReluV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "ReluV2InferDataType begin");
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        const std::string msgOpName = (context == nullptr || context->GetNodeName() == nullptr ?
                                           "relu_v2" :
                                           context->GetNodeName());
        const std::string msgReason = (std::string(__func__) + ": " + "Cannot get platform info!");
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
        return ge::GRAPH_FAILED;
    }
    auto inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    if (IsUint1MaskArch(platformInfo)) {
        OP_LOGD(context->GetNodeName(), "set mask dtype uint1");
        context->SetOutputDataType(1, ge::DT_UINT1);
    } else {
        context->SetOutputDataType(1, ge::DT_UINT8);
    }
    OP_LOGD(context->GetNodeName(), "ReluV2InferDataType end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReluV2).InferShape(InferShape4ReluV2).InferDataType(InferDataType4ReluV2);
} // namespace ops
