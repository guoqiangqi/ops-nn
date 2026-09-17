/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_infershape.cpp
 * \brief Conv3D 算子 RT2.0 InferShape / InferShapeRange 实现（自 canndev RT1.0 Conv3DInfer 迁移）
 */

#include <algorithm>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "error_util.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

#define OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, ptr)                                               \
    if ((ptr) == nullptr) {                                                                          \
        const char* name = ((context)->GetNodeName() == nullptr) ? "nil" : (context)->GetNodeName(); \
        OP_LOGE(name, "%s is nullptr!", #ptr);                                                       \
        REPORT_INNER_ERR_MSG("EZ9999", "op[%s], %s is nullptr!", name, #ptr);                        \
        return false;                                                                                \
    }

#define CONV3D_OP_CHECK(cond, log_func, return_expr) \
    do {                                             \
        if (cond) {                                  \
            log_func;                                \
            return_expr;                             \
        }                                            \
    } while (0)

namespace ops {
namespace {
// ---------------- Conv3D 原型输入/输出/属性索引（与 conv3d_def.cpp 中注册顺序一致） ----------------
constexpr size_t kConv3DXIdx = 0;
constexpr size_t kConv3DFilterIdx = 1;
constexpr size_t kConv3DYIdx = 0;

constexpr size_t kConv3DStridesIdx = 0;
constexpr size_t kConv3DPadsIdx = 1;
constexpr size_t kConv3DDilationsIdx = 2;
constexpr size_t kConv3DGroupsIdx = 3;
constexpr size_t kConv3DDataFormatIdx = 4;
// 私有属性 padding 由 IMPL_OP_INFERSHAPE 注册，排在第 6 位
constexpr size_t kConv3DPaddingIdx = 6;

constexpr size_t kConv3DDimSizeLimit = 5;
constexpr size_t kConv3DPadsSizeLimit = 6;
// 兼容老 RT2.0（canndev cube_util GetConv3DPads）的 pads 长度 1/3 广播语义
constexpr size_t kConv3DPadsBroadcastSize3 = 3;
constexpr size_t kConv3DPadsBroadcastSize1 = 1;

// NDHWC 各维度下标
constexpr size_t kNDimNDHWCIdx = 0;
constexpr size_t kDDimNDHWCIdx = 1;
constexpr size_t kHDimNDHWCIdx = 2;
constexpr size_t kWDimNDHWCIdx = 3;
constexpr size_t kCDimNDHWCIdx = 4;
// NCDHW 各维度下标
constexpr size_t kNDimNCDHWIdx = 0;
constexpr size_t kCDimNCDHWIdx = 1;
constexpr size_t kDDimNCDHWIdx = 2;
constexpr size_t kHDimNCDHWIdx = 3;
constexpr size_t kWDimNCDHWIdx = 4;
// DHWCN 各维度下标
constexpr size_t kDDimDHWCNIdx = 0;
constexpr size_t kHDimDHWCNIdx = 1;
constexpr size_t kWDimDHWCNIdx = 2;
constexpr size_t kCDimDHWCNIdx = 3;
constexpr size_t kNDimDHWCNIdx = 4;

// N C D H W 在格式映射表中的下标
constexpr size_t kIdxListNIdx = 0;
constexpr size_t kIdxListCIdx = 1;
constexpr size_t kIdxListDIdx = 2;
constexpr size_t kIdxListHIdx = 3;
constexpr size_t kIdxListWIdx = 4;

constexpr int64_t kUnknownDim = -1;
// 对齐 RT1.0 nn_calculation_ops.cc 中 kDynamicRangeLowerBound / kDynamicRangeUpperBound
// （RT1.0 Conv3D 的 range 下界恒为 1，无零 Tensor 下界 0 特判；kZeroTensorDynamicRangeLowerBound
// 在 RT1.0 中仅 DepthwiseConv2D 等 2D 算子使用，不属于 Conv3D 语义，不迁移）
constexpr int64_t kDynamicRangeLowerBound = 1;
constexpr int64_t kDynamicRangeUpperBound = 4096;

struct Conv3DInputShapes {
    int64_t in = 0;
    int64_t ic = 0;
    int64_t id = 0;
    int64_t ih = 0;
    int64_t iw = 0;

    int64_t kn = 0;
    int64_t kc = 0;
    int64_t kd = 0;
    int64_t kh = 0;
    int64_t kw = 0;

    bool unknownRankX = false;
    bool unknownShapeX = false;
    bool unknownShapeW = false;
    bool isInputZeroTensor = false;
};

struct Conv3DAttrs {
    int64_t strd = 1;
    int64_t strh = 1;
    int64_t strw = 1;

    int64_t dild = 1;
    int64_t dilh = 1;
    int64_t dilw = 1;

    // padHead, padTail, padTop, padBottom, padLeft, padRight
    int64_t padh = -1;
    int64_t padt = -1;
    int64_t padu = -1;
    int64_t padd = -1;
    int64_t padl = -1;
    int64_t padr = -1;

    int64_t groups = 1;
    const char* padding = "";
};

inline std::string VectorToString(const std::vector<int64_t>& vec)
{
    std::string result = "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        result += std::to_string(vec[i]);
        if (i < vec.size() - 1) {
            result += ",";
        }
    }
    result += "]";
    return result;
}

// ---------------- 输入 shape 解析（对应 RT1.0 NormalizeConv3dShape） ----------------
// 输入X的format解析，根据NCDHW和NDHWC
static bool GetConv3DXShape(gert::InferShapeContext* context, ge::Format xFormat, Conv3DInputShapes& shapes)
{
    const gert::Shape* xShape = context->GetInputShape(kConv3DXIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, xShape);

    shapes.unknownShapeX = Ops::Base::IsUnknownShape(*xShape);
    shapes.unknownRankX = Ops::Base::IsUnknownRank(*xShape);
    OP_LOGD(context->GetNodeName(), "Conv3D unknownShapeX: %d, unknownRankX: %d.",
            static_cast<int32_t>(shapes.unknownShapeX), static_cast<int32_t>(shapes.unknownRankX));

    if (shapes.unknownRankX) {
        // 对齐 RT1.0：x 为 -2 时各维度按 -1 处理，输出除 C 维（来自 filter）外均为 -1
        shapes.in = kUnknownDim;
        shapes.ic = kUnknownDim;
        shapes.id = kUnknownDim;
        shapes.ih = kUnknownDim;
        shapes.iw = kUnknownDim;
        return true;
    }
    // x必须为5维shape或者shape为unknownrank(-2)
    if (xShape->GetDimNum() != kConv3DDimSizeLimit) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(xShape->GetDimNum()).c_str(),
                                     std::to_string(kConv3DDimSizeLimit).c_str());
        return false;
    }

    if (xFormat == ge::Format::FORMAT_NCDHW) {
        shapes.in = xShape->GetDim(kNDimNCDHWIdx);
        shapes.ic = xShape->GetDim(kCDimNCDHWIdx);
        shapes.id = xShape->GetDim(kDDimNCDHWIdx);
        shapes.ih = xShape->GetDim(kHDimNCDHWIdx);
        shapes.iw = xShape->GetDim(kWDimNCDHWIdx);
    } else if (xFormat == ge::Format::FORMAT_NDHWC) {
        shapes.in = xShape->GetDim(kNDimNDHWCIdx);
        shapes.id = xShape->GetDim(kDDimNDHWCIdx);
        shapes.ih = xShape->GetDim(kHDimNDHWCIdx);
        shapes.iw = xShape->GetDim(kWDimNDHWCIdx);
        shapes.ic = xShape->GetDim(kCDimNDHWCIdx);
    } else {
        // x format 拦截校验
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "x",
                                   ge::TypeUtils::FormatToAscendString(xFormat).GetString(), "NCDHW or NDHWC");
        return false;
    }
    return true;
}
// 输入filter的format解析，根据NCDHW和NDHWC和DHWCN
static bool GetConv3DFilterShape(gert::InferShapeContext* context, Conv3DInputShapes& shapes)
{
    const gert::Shape* wShape = context->GetInputShape(kConv3DFilterIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, wShape);
    shapes.unknownShapeW = Ops::Base::IsUnknownShape(*wShape);

    // 对齐 RT1.0：filter 必须为 5 维（不支持 -2）
    if (wShape->GetDimNum() != kConv3DDimSizeLimit) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "filter", std::to_string(wShape->GetDimNum()).c_str(),
                                     std::to_string(kConv3DDimSizeLimit).c_str());
        return false;
    }

    const gert::CompileTimeTensorDesc* wDesc = context->GetInputDesc(kConv3DFilterIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, wDesc);
    const ge::Format wFormat = wDesc->GetOriginFormat();
    if (wFormat == ge::Format::FORMAT_NCDHW) {
        shapes.kn = wShape->GetDim(kNDimNCDHWIdx);
        shapes.kc = wShape->GetDim(kCDimNCDHWIdx);
        shapes.kd = wShape->GetDim(kDDimNCDHWIdx);
        shapes.kh = wShape->GetDim(kHDimNCDHWIdx);
        shapes.kw = wShape->GetDim(kWDimNCDHWIdx);
    } else if (wFormat == ge::Format::FORMAT_NDHWC) {
        shapes.kn = wShape->GetDim(kNDimNDHWCIdx);
        shapes.kd = wShape->GetDim(kDDimNDHWCIdx);
        shapes.kh = wShape->GetDim(kHDimNDHWCIdx);
        shapes.kw = wShape->GetDim(kWDimNDHWCIdx);
        shapes.kc = wShape->GetDim(kCDimNDHWCIdx);
    } else if (wFormat == ge::Format::FORMAT_DHWCN) {
        shapes.kd = wShape->GetDim(kDDimDHWCNIdx);
        shapes.kh = wShape->GetDim(kHDimDHWCNIdx);
        shapes.kw = wShape->GetDim(kWDimDHWCNIdx);
        shapes.kc = wShape->GetDim(kCDimDHWCNIdx);
        shapes.kn = wShape->GetDim(kNDimDHWCNIdx);
    } else {
        // format 非法拦截
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "filter",
                                   ge::TypeUtils::FormatToAscendString(wFormat).GetString(), "NCDHW or NDHWC or DHWCN");
        return false;
    }

    // 对齐 Conv3DV2：filter 的 D/H/W 维不支持 0。属于空tensor校验的分支
    if (shapes.kd == 0 || shapes.kh == 0 || shapes.kw == 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context->GetNodeName(), "filter", Ops::Base::ToString(*wShape).c_str(),
            "Shape of kd, kh and kw of this parameter must be greater than or equal to 1");
        return false;
    }
    return true;
}

// ---------------- 属性解析（对应 RT1.0 VerifyConv3DDataFormat / VerifyConv3dStrides /
// VerifyConv3dDilations / GetPadConv3D 属性读取部分；InferShape 与 InferShapeRange 共用，
// 模板化双 context 对齐 conv_forward_infershape.cpp 惯例） ----------------
template <typename T>
static bool ParseConv3DAttrs(const T* context, ge::Format xFormat, Conv3DAttrs& attrs)
{
    const gert::RuntimeAttrs* attrsPtr = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, attrsPtr);

    // data_format 校验（对齐 RT1.0 VerifyConv3DDataFormat L7860）
    const char* dataFormat = attrsPtr->GetAttrPointer<char>(kConv3DDataFormatIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, dataFormat);
    if (strcmp(dataFormat, "NDHWC") != 0 && strcmp(dataFormat, "NCDHW") != 0) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "data_format", dataFormat, "NDHWC or NCDHW");
        return false;
    }

    // stride 长度必须为 5（对齐 RT1.0 VerifyConv3dStrides L7828）
    const gert::ContinuousVector* stridesList = attrsPtr->GetAttrPointer<gert::ContinuousVector>(kConv3DStridesIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, stridesList);
    if (stridesList->GetSize() != kConv3DDimSizeLimit) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "strides", std::to_string(stridesList->GetSize()).c_str(),
                                     std::to_string(kConv3DDimSizeLimit).c_str());
        return false;
    }

    // dilation 长度必须为 5。缺省值 [1,1,1,1,1] 由 conv3d_def.cpp 默认值承接
    // （RT1.0 提供缺省 setAttr，对齐 VerifyConv3dDilations L7800）
    const gert::ContinuousVector* dilationsList = attrsPtr->GetAttrPointer<gert::ContinuousVector>(kConv3DDilationsIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, dilationsList);
    if (dilationsList->GetSize() != kConv3DDimSizeLimit) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "dilations",
                                     std::to_string(dilationsList->GetSize()).c_str(),
                                     std::to_string(kConv3DDimSizeLimit).c_str());
        return false;
    }

    // pads 长度支持 1/3/6（兼容老 RT2.0 cube_util GetConv3DPads 语义，保证运行期兼容：
    // 非 950 平台图运行走本代码，原 pads=1/3 的用例不受影响）。RT1.0 仅支持 6，950 编译链路下
    // pads 非 6 会被下游 Conv3DV2 infershape/tiling 的 6 维约束拦截，报错阶段后移但拦截效果一致
    const gert::ContinuousVector* padsList = attrsPtr->GetAttrPointer<gert::ContinuousVector>(kConv3DPadsIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, padsList);
    const size_t padsSize = padsList->GetSize();
    if (padsSize != kConv3DPadsSizeLimit && padsSize != kConv3DPadsBroadcastSize3 &&
        padsSize != kConv3DPadsBroadcastSize1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "pads", std::to_string(padsSize).c_str(),
                                     std::to_string(kConv3DPadsSizeLimit).c_str());
        return false;
    }

    // 私有属性 padding（TF 前端场景由框架写入）：仅允许未设置（空）/SAME/VALID
    // （对齐 RT1.0 SetPadListConv3dForPadding L7892-7896 的非法值拦截，此前未迁移，补齐）
    const char* padding = attrsPtr->GetAttrPointer<char>(kConv3DPaddingIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, padding);
    if (padding[0] != '\0' && strcmp(padding, "SAME") != 0 && strcmp(padding, "VALID") != 0) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "padding", padding, "SAME or VALID");
        return false;
    }
    attrs.padding = padding;

    const int64_t* strides = reinterpret_cast<const int64_t*>(stridesList->GetData());
    const int64_t* dilations = reinterpret_cast<const int64_t*>(dilationsList->GetData());
    const int64_t* pads = reinterpret_cast<const int64_t*>(padsList->GetData());
    if (xFormat == ge::Format::FORMAT_NCDHW) {
        attrs.strd = strides[kDDimNCDHWIdx];
        attrs.strh = strides[kHDimNCDHWIdx];
        attrs.strw = strides[kWDimNCDHWIdx];
        attrs.dild = dilations[kDDimNCDHWIdx];
        attrs.dilh = dilations[kHDimNCDHWIdx];
        attrs.dilw = dilations[kWDimNCDHWIdx];
    } else {
        // NDHWC，x format 已在 GetConv3DXShape 校验
        attrs.strd = strides[kDDimNDHWCIdx];
        attrs.strh = strides[kHDimNDHWCIdx];
        attrs.strw = strides[kWDimNDHWCIdx];
        attrs.dild = dilations[kDDimNDHWCIdx];
        attrs.dilh = dilations[kHDimNDHWCIdx];
        attrs.dilw = dilations[kWDimNDHWCIdx];
    }
    // pads 广播（对齐老 RT2.0 cube_util GetConv3DPads）：长度 1 全维同值；长度 3 按 [padD, padH, padW]
    // 广播到各维前后；长度 6 显式逐维
    if (padsSize == kConv3DPadsBroadcastSize1) {
        attrs.padh = pads[0];
        attrs.padt = pads[0];
        attrs.padu = pads[0];
        attrs.padd = pads[0];
        attrs.padl = pads[0];
        attrs.padr = pads[0];
    } else if (padsSize == kConv3DPadsBroadcastSize3) {
        attrs.padh = pads[0];
        attrs.padt = pads[0];
        attrs.padu = pads[1];
        attrs.padd = pads[1];
        attrs.padl = pads[2];
        attrs.padr = pads[2];
    } else {
        attrs.padh = pads[0];
        attrs.padt = pads[1];
        attrs.padu = pads[2];
        attrs.padd = pads[3];
        attrs.padl = pads[4];
        attrs.padr = pads[5];
    }

    // strides 必须为正数（对齐 RT1.0 GetAttrsConv3D L8023，canndev 老 RT2.0 仅拦截 0，此处恢复；
    // conv3dv2 tiling ParseStrideLegal 拦截 [1, MAX]，该收紧合理）
    if (attrs.strd <= 0 || attrs.strh <= 0 || attrs.strw <= 0) {
        std::string reason = "All dimensions of this parameter must be greater than or equal to 1";
        std::vector<int64_t> stridesVec(strides, strides + kConv3DDimSizeLimit);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "strides", VectorToString(stridesVec).c_str(),
                                              reason.c_str());
        return false;
    }
    return true;
}

// 对齐 RT1.0 SetPadListConv3dForPadding 中 padding=SAME 的 pad 计算逻辑（动态维记为 -1）
static void CalcSamePaddingForDim(int64_t inputSize, int64_t kernel, int64_t stride, int64_t dilation,
                                  int64_t& padBefore, int64_t& padAfter)
{
    if (inputSize < 0 || kernel < 0) {
        // 动态 shape 场景无法计算具体 pad，对齐 RT1.0 SetConv3dDynamicPads 记为 -1
        padBefore = kUnknownDim;
        padAfter = kUnknownDim;
        return;
    }
    const int64_t tails = inputSize % stride;
    const int64_t dilateKernel = dilation * (kernel - 1) + 1;
    const int64_t padNeeded = std::max((tails > 0 ? dilateKernel - tails : dilateKernel - stride),
                                       static_cast<int64_t>(0));
    padBefore = padNeeded / 2;
    padAfter = padNeeded - padBefore;
}

static bool CalcConv3DPads(gert::InferShapeContext* context, const Conv3DInputShapes& shapes, Conv3DAttrs& attrs)
{
    // 私有属性 padding（TF 前端场景由框架写入），对齐 RT1.0 SetPadListConv3dForPadding：
    // SAME 按输入/卷积核动态计算，VALID 置 0（canndev 老 RT2.0 未处理 VALID，此处补齐）
    if (strcmp(attrs.padding, "SAME") == 0) {
        CalcSamePaddingForDim(shapes.id, shapes.kd, attrs.strd, attrs.dild, attrs.padh, attrs.padt);
        CalcSamePaddingForDim(shapes.ih, shapes.kh, attrs.strh, attrs.dilh, attrs.padu, attrs.padd);
        CalcSamePaddingForDim(shapes.iw, shapes.kw, attrs.strw, attrs.dilw, attrs.padl, attrs.padr);
    } else if (strcmp(attrs.padding, "VALID") == 0) {
        attrs.padh = 0;
        attrs.padt = 0;
        attrs.padu = 0;
        attrs.padd = 0;
        attrs.padl = 0;
        attrs.padr = 0;
    }

    // 对齐 RT1.0 GetPadConv3D L7985-7991：静态 x 下 pads 不允许为负（动态 shape 放行）；
    // SAME 的 pads 为推导值（动态输入/卷积核维记 -1，对齐 RT1.0 SetConv3dDynamicPads 语义），同样放行
    const bool isStaticX = !shapes.unknownShapeX && !shapes.unknownRankX;
    const bool isSamePadding = strcmp(attrs.padding, "SAME") == 0;
    if (isStaticX && !isSamePadding &&
        (attrs.padh < 0 || attrs.padt < 0 || attrs.padu < 0 || attrs.padd < 0 || attrs.padl < 0 || attrs.padr < 0)) {
        std::string reason = "All dimensions of this parameter must be greater than or equal to 0";
        std::vector<int64_t> padsVec = {attrs.padh, attrs.padt, attrs.padu, attrs.padd, attrs.padl, attrs.padr};
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "pads", VectorToString(padsVec).c_str(),
                                              reason.c_str());
        return false;
    }

    // RT1.0 中基于 auto_pad 属性推导 pads 的功能点（SetPadListConv3dForAutoPad）未迁移：
    // onnx 5D 路径非 NOTSET/VALID 的 auto_pad 由前端插件（conv_onnx_plugin.cpp）直接拦截，
    // onnx 插件会将 VALID 场景转换为全 0 pads 透传；conv3d_proto.h 亦未注册 auto_pad 属性
    return true;
}

// ---------------- 校验逻辑（对应 RT1.0 CheckInputZeroTensor / SetGroupsConv /
// CheckZeroTensorLegal / CheckConv3DInputWithPad） ----------------
static bool CheckConv3DGroups(gert::InferShapeContext* context, const Conv3DInputShapes& shapes, Conv3DAttrs& attrs)
{
    // 对齐 RT1.0：unknown rank 或 ic/kc 未知（动态或 0）时跳过 groups 校验
    if (shapes.unknownRankX || shapes.ic <= 0 || shapes.kc <= 0) {
        return true;
    }

    const gert::RuntimeAttrs* attrsPtr = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, attrsPtr);
    const int64_t* groupsPtr = attrsPtr->GetAttrPointer<int64_t>(kConv3DGroupsIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, groupsPtr);
    attrs.groups = *groupsPtr;

    if (shapes.ic % shapes.kc != 0) {
        std::vector<const gert::Shape*> xwShapes = {context->GetInputShape(kConv3DXIdx),
                                                    context->GetInputShape(kConv3DFilterIdx)};
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context->GetNodeName(), "x, filter", Ops::Base::ToString(xwShapes).c_str(),
            "Shape of x must be exactly divisible by shape of filter on channel dim");
        return false;
    }
    // 对齐 RT1.0 SetGroupsConv：groups 未显式设置（为 1）时按 ic / kc 隐式生效；
    // RT2.0 无法 SetAttr，隐式 groups 由 conv3dv2 tiling 中同等逻辑承接
    const int64_t implicitGroups = shapes.ic / shapes.kc;
    if (attrs.groups != 1 && attrs.groups != implicitGroups) {
        std::vector<const gert::Shape*> xwShapes = {context->GetInputShape(kConv3DXIdx),
                                                    context->GetInputShape(kConv3DFilterIdx)};
        std::string reason = "Shape of x must be equal to shape of filter multiplied by groups " +
                             std::to_string(attrs.groups);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x, filter",
                                               Ops::Base::ToString(xwShapes).c_str(), reason.c_str());
        return false;
    }
    // attrs.groups == 1 && attrs.groups != implicitGroups场景设计的groups推导已下沉到tiling
    return true;
}

static bool CheckConv3DZeroTensor(const Conv3DInputShapes& shapes, int64_t od, int64_t oh, int64_t ow)
{
    if (!shapes.isInputZeroTensor) {
        return true;
    }
    // 对齐 RT1.0 CheckZeroTensorLegal：零 Tensor 输入时输出不允许出现负数
    // 安全性校验，有点冗余
    if (shapes.in < 0 || shapes.kn < 0 || od < 0 || oh < 0 || ow < 0) {
        return false;
    }
    // 零 Tensor 输入必须推导出零 Tensor 输出
    if (shapes.in != 0 && shapes.kn != 0 && od != 0 && oh != 0 && ow != 0) {
        return false;
    }
    return true;
}

static bool CheckConv3DInputWithPad(gert::InferShapeContext* context, const Conv3DInputShapes& shapes,
                                    const Conv3DAttrs& attrs)
{
    if (shapes.isInputZeroTensor) {
        return true;
    }
    // 对齐 RT1.0 CheckConv3DInputWithPad：padding 后的输入尺寸必须大于等于卷积核尺寸
    if (shapes.id > 0 && shapes.kd > 0 && shapes.ih > 0 && shapes.kh > 0 && shapes.iw > 0 && shapes.kw > 0) {
        const int64_t idPad = shapes.id + attrs.padh + attrs.padt - attrs.dild * (shapes.kd - 1) - 1;
        const int64_t ihPad = shapes.ih + attrs.padu + attrs.padd - attrs.dilh * (shapes.kh - 1) - 1;
        const int64_t iwPad = shapes.iw + attrs.padl + attrs.padr - attrs.dilw * (shapes.kw - 1) - 1;
        if (idPad < 0 || ihPad < 0 || iwPad < 0) {
            std::vector<const gert::Shape*> xwShapes = {context->GetInputShape(kConv3DXIdx),
                                                        context->GetInputShape(kConv3DFilterIdx)};
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "x, filter", Ops::Base::ToString(xwShapes).c_str(),
                "image size after padding should be greater than or equal to filter size");
            return false;
        }
    }
    return true;
}

// ---------------- 输出 shape 推导（对应 RT1.0 Conv3DInfer 主流程） ----------------
static ge::graphStatus InferShapeForConv3D(gert::InferShapeContext* context)
{
    CONV3D_OP_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("Conv3D", "context is null"), return ge::GRAPH_FAILED);
    const auto opName = context->GetNodeName();
    OP_LOGD(opName, "Enter Conv3D InferShape.");

    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(kConv3DXIdx);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::Format xFormat = xDesc->GetOriginFormat();
    OP_LOGE_IF(xFormat == ge::Format::FORMAT_RESERVED, ge::GRAPH_FAILED, opName, "Get x format failed: %d.", xFormat);

    const gert::CompileTimeTensorDesc* yDesc = context->GetOutputDesc(kConv3DYIdx);
    OPS_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    const ge::Format yFormat = yDesc->GetOriginFormat();
    OP_LOGE_IF(yFormat == ge::Format::FORMAT_RESERVED, ge::GRAPH_FAILED, opName, "Get y format failed: %d.", yFormat);

    Conv3DInputShapes shapes;
    Conv3DAttrs attrs;
    // 1. 解析输入 shape / format
    if (!GetConv3DXShape(context, xFormat, shapes) || !GetConv3DFilterShape(context, shapes)) {
        CUBE_INNER_ERR_REPORT(opName, "failed to get input shape for Conv3D.");
        return ge::GRAPH_FAILED;
    }
    // 2. 解析属性（data_format/strides/dilations/pads/padding）与 pads 展开
    if (!ParseConv3DAttrs(context, xFormat, attrs) || !CalcConv3DPads(context, shapes, attrs)) {
        CUBE_INNER_ERR_REPORT(opName, "failed to get attrs for Conv3D.");
        return ge::GRAPH_FAILED;
    }
    // 3. groups 校验（ic、kc 均已知时生效）
    if (!CheckConv3DGroups(context, shapes, attrs)) {
        return ge::GRAPH_FAILED;
    }

    // 4. 零 Tensor 识别（对齐 RT1.0：动态 shape 与 unknown rank 场景跳过）
    const bool isDynamic = shapes.unknownShapeX && !shapes.unknownRankX;
    if (!isDynamic) {
        // 空入校验：x任意维=0 || filter的N/C维=0  -> 识别为空进
        if (shapes.in == 0 || shapes.ic == 0 || shapes.id == 0 || shapes.ih == 0 || shapes.iw == 0 || shapes.kn == 0 ||
            shapes.kc == 0) {
            shapes.isInputZeroTensor = true;
            OP_LOGD(opName, "Input is zero tensor.");
        }
    }

    // 5. 计算 od / oh / ow，动态维度（-1）传播（对齐 Conv3DV2 rt2.0实现方式）
    int64_t od = kUnknownDim; // 对应 RT1.0：unknownRankX时默认为-1
    int64_t oh = kUnknownDim;
    int64_t ow = kUnknownDim;
    if (!shapes.unknownRankX) {
        od = (shapes.id == kUnknownDim || shapes.kd == kUnknownDim) ?
                 kUnknownDim :
                 (shapes.id + attrs.padh + attrs.padt - attrs.dild * (shapes.kd - 1) - 1) / attrs.strd + 1;
        oh = (shapes.ih == kUnknownDim || shapes.kh == kUnknownDim) ?
                 kUnknownDim :
                 (shapes.ih + attrs.padu + attrs.padd - attrs.dilh * (shapes.kh - 1) - 1) / attrs.strh + 1;
        ow = (shapes.iw == kUnknownDim || shapes.kw == kUnknownDim) ?
                 kUnknownDim :
                 (shapes.iw + attrs.padl + attrs.padr - attrs.dilw * (shapes.kw - 1) - 1) / attrs.strw + 1;
    }

    // 6. 零 Tensor 输出合法性 + padding 后输入尺寸校验（静态 shape 场景）
    if (!isDynamic) {
        // 空出校验
        if (!CheckConv3DZeroTensor(shapes, od, oh, ow)) {
            std::vector<int64_t> yInferred = {shapes.in, shapes.kn, od, oh, ow};
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "x, y(inferred)",
                (Ops::Base::ToString(*context->GetInputShape(kConv3DXIdx)) + VectorToString(yInferred)).c_str(),
                "zero tensor input can not infer non-zero tensor output");
            return ge::GRAPH_FAILED;
        }
        if (!CheckConv3DInputWithPad(context, shapes, attrs)) {
            return ge::GRAPH_FAILED;
        }
    }

    // 7. 按 y format 设置输出 shape
    gert::Shape* yShape = context->GetOutputShape(kConv3DYIdx);
    OPS_CHECK_NULL_WITH_CONTEXT(context, yShape);
    yShape->SetDimNum(0);
    if (yFormat == ge::Format::FORMAT_NCDHW) {
        yShape->AppendDim(shapes.in);
        yShape->AppendDim(shapes.kn);
        yShape->AppendDim(od);
        yShape->AppendDim(oh);
        yShape->AppendDim(ow);
    } else if (yFormat == ge::Format::FORMAT_NDHWC) {
        yShape->AppendDim(shapes.in);
        yShape->AppendDim(od);
        yShape->AppendDim(oh);
        yShape->AppendDim(ow);
        yShape->AppendDim(shapes.kn);
    } else {
        // output format非法拦截
        OP_LOGE_FOR_INVALID_FORMAT(opName, "y", ge::TypeUtils::FormatToAscendString(yFormat).GetString(),
                                   "NCDHW or NDHWC");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(opName, "Conv3D y shape: %s", Ops::Base::ToString(*yShape).c_str());
    return ge::GRAPH_SUCCESS;
}

// ---------------- InferShapeRange（对应 RT1.0 SetConv3dOutShapeRange） ----------------
static bool CheckConv3DInputRangeDim(const gert::InferShapeRangeContext* context, size_t fmDimNum, size_t wDimNum)
{
    // 输入fm_range和filter_range都必须为5维
    if (fmDimNum != kConv3DDimSizeLimit || wDimNum != kConv3DDimSizeLimit) {
        std::string incorrectDims = std::to_string(fmDimNum) + ", " + std::to_string(wDimNum);
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x_range_max, filter_range_max",
                                                  incorrectDims.c_str(),
                                                  "The dims of shape_range of x and filter must be 5");
        return false;
    }
    return true;
}

static void SetConv3DOutRangeForDim(int64_t padSum, int64_t stride, int64_t dilation,
                                    const std::pair<int64_t, int64_t>& kernel,
                                    const std::pair<int64_t, int64_t>& inRange, std::pair<int64_t, int64_t>& outRange)
{
    if (stride <= 0) {
        return;
    }
    const int64_t low = inRange.first;
    const int64_t high = inRange.second;
    // 对齐 RT1.0 SetConv3dOutShapeDimRange L8074-8075：通用公式（RT1.0 无 kernel 为 0 的
    // 零 Tensor 特判分支，kernel 为 0 的场景已在 InferShape 零 Tensor 校验拦截）
    outRange.first = (low + padSum - dilation * (kernel.first - 1) - 1) / stride + 1;
    outRange.second = (high + padSum - dilation * (kernel.second - 1) - 1) / stride + 1;
    if (high == kUnknownDim) {
        outRange.second = high;
    }
}
// 新增RT1.0功能：动态shape场景根据x_shape_range推导output的shape range
static ge::graphStatus InferShapeRangeForConv3D(gert::InferShapeRangeContext* context)
{
    CONV3D_OP_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("Conv3D", "context is null"), return ge::GRAPH_FAILED);
    const auto opName = context->GetNodeName();
    OP_LOGD(opName, "Enter Conv3D InferShapeRange.");

    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(kConv3DXIdx);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::Format xFormat = xDesc->GetOriginFormat();
    OP_LOGE_IF(xFormat == ge::Format::FORMAT_RESERVED, ge::GRAPH_FAILED, opName, "Get x format failed: %d.", xFormat);

    auto fmShapeRange = context->GetInputShapeRange(kConv3DXIdx);
    auto wShapeRange = context->GetInputShapeRange(kConv3DFilterIdx);
    auto outShapeRange = context->GetOutputShapeRange(kConv3DYIdx);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, fmShapeRange);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, wShapeRange);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, outShapeRange);
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, fmShapeRange->GetMin());
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, fmShapeRange->GetMax());
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, wShapeRange->GetMin());
    OPS_CHECK_NULL_WITH_CONTEXT_BOOL(context, wShapeRange->GetMax());

    const size_t fmDimNum = fmShapeRange->GetMax()->GetDimNum();
    const size_t wDimNum = wShapeRange->GetMax()->GetDimNum();
    if (!CheckConv3DInputRangeDim(context, fmDimNum, wDimNum)) {
        return ge::GRAPH_FAILED;
    }

    // 解析属性（与 InferShape 共用同一模板解析与校验，属性在两个 context 中只读一致）
    Conv3DAttrs attrs;
    if (!ParseConv3DAttrs(context, xFormat, attrs)) {
        CUBE_INNER_ERR_REPORT(opName, "failed to get attrs for Conv3D.");
        return ge::GRAPH_FAILED;
    }

    // 收集 x / filter 的 shape range
    std::vector<std::pair<int64_t, int64_t>> fmRange(fmDimNum);
    for (size_t i = 0; i < fmDimNum; ++i) {
        fmRange[i].first = fmShapeRange->GetMin()->GetDim(i);
        fmRange[i].second = fmShapeRange->GetMax()->GetDim(i);
    }
    std::vector<std::pair<int64_t, int64_t>> wRange(wDimNum);
    for (size_t i = 0; i < wDimNum; ++i) {
        wRange[i].first = wShapeRange->GetMin()->GetDim(i);
        wRange[i].second = wShapeRange->GetMax()->GetDim(i);
    }

    // x / filter 各维（N C D H W）下标映射
    std::vector<size_t> xIdx = {kNDimNDHWCIdx, kCDimNDHWCIdx, kDDimNDHWCIdx, kHDimNDHWCIdx, kWDimNDHWCIdx};
    std::vector<size_t> wIdx = {kNDimNDHWCIdx, kCDimNDHWCIdx, kDDimNDHWCIdx, kHDimNDHWCIdx, kWDimNDHWCIdx};
    if (xFormat == ge::Format::FORMAT_NCDHW) {
        xIdx = {kNDimNCDHWIdx, kCDimNCDHWIdx, kDDimNCDHWIdx, kHDimNCDHWIdx, kWDimNCDHWIdx};
    }
    const gert::CompileTimeTensorDesc* wDesc = context->GetInputDesc(kConv3DFilterIdx);
    OPS_CHECK_NULL_WITH_CONTEXT(context, wDesc);
    const ge::Format wFormat = wDesc->GetOriginFormat();
    if (wFormat == ge::Format::FORMAT_NCDHW) {
        wIdx = {kNDimNCDHWIdx, kCDimNCDHWIdx, kDDimNCDHWIdx, kHDimNCDHWIdx, kWDimNCDHWIdx};
    } else if (wFormat == ge::Format::FORMAT_DHWCN) {
        wIdx = {kNDimDHWCNIdx, kCDimDHWCNIdx, kDDimDHWCNIdx, kHDimDHWCNIdx, kWDimDHWCNIdx};
    }

    std::vector<std::pair<int64_t, int64_t>> outRange(fmDimNum, std::make_pair(kUnknownDim, kUnknownDim));
    // N 维：直接继承 x 的 N 维 range（对齐 RT1.0：原样继承，不做上下界 clamp）
    outRange[xIdx[kIdxListNIdx]] = fmRange[xIdx[kIdxListNIdx]];
    // C 维：对齐 Conv3DV2，继承 filter 的 N 维 range（kn 静态时即 (kn, kn)，动态时保留区间）；
    // 下界为 -1（无 range 信息）时对齐 RT1.0 退化为 (1, -1)；对齐 RT1.0 不做 4096 封顶
    outRange[xIdx[kIdxListCIdx]] = wRange[wIdx[kIdxListNIdx]];
    if (outRange[xIdx[kIdxListCIdx]].first < 0) {
        outRange[xIdx[kIdxListCIdx]].first = kDynamicRangeLowerBound;
    }
    // D / H / W 维：按公式推导。SAME 场景输出为 ceil(in / stride)（padding 属性域仅 ""/SAME/VALID，
    // 对齐 RT1.0 SetConv3dOutShapeDimRange 的 SAME 分支语义）；否则为
    // (in + padSum - dilation * (kernel - 1) - 1) / stride + 1（对齐 RT1.0 L8074-8075 通用公式）
    if (strcmp(attrs.padding, "SAME") == 0) {
        outRange[xIdx[kIdxListDIdx]].first = (fmRange[xIdx[kIdxListDIdx]].first + attrs.strd - 1) / attrs.strd;
        outRange[xIdx[kIdxListDIdx]].second = (fmRange[xIdx[kIdxListDIdx]].second == kUnknownDim) ?
                                                  kUnknownDim :
                                                  (fmRange[xIdx[kIdxListDIdx]].second + attrs.strd - 1) / attrs.strd;
        outRange[xIdx[kIdxListHIdx]].first = (fmRange[xIdx[kIdxListHIdx]].first + attrs.strh - 1) / attrs.strh;
        outRange[xIdx[kIdxListHIdx]].second = (fmRange[xIdx[kIdxListHIdx]].second == kUnknownDim) ?
                                                  kUnknownDim :
                                                  (fmRange[xIdx[kIdxListHIdx]].second + attrs.strh - 1) / attrs.strh;
        outRange[xIdx[kIdxListWIdx]].first = (fmRange[xIdx[kIdxListWIdx]].first + attrs.strw - 1) / attrs.strw;
        outRange[xIdx[kIdxListWIdx]].second = (fmRange[xIdx[kIdxListWIdx]].second == kUnknownDim) ?
                                                  kUnknownDim :
                                                  (fmRange[xIdx[kIdxListWIdx]].second + attrs.strw - 1) / attrs.strw;
    } else {
        SetConv3DOutRangeForDim(attrs.padh + attrs.padt, attrs.strd, attrs.dild, wRange[wIdx[kIdxListDIdx]],
                                fmRange[xIdx[kIdxListDIdx]], outRange[xIdx[kIdxListDIdx]]);
        SetConv3DOutRangeForDim(attrs.padu + attrs.padd, attrs.strh, attrs.dilh, wRange[wIdx[kIdxListHIdx]],
                                fmRange[xIdx[kIdxListHIdx]], outRange[xIdx[kIdxListHIdx]]);
        SetConv3DOutRangeForDim(attrs.padl + attrs.padr, attrs.strw, attrs.dilw, wRange[wIdx[kIdxListWIdx]],
                                fmRange[xIdx[kIdxListWIdx]], outRange[xIdx[kIdxListWIdx]]);
    }
    // 对齐 RT1.0 SetConv3dOutShapeDimRange L8078-8083：上下界收敛仅对 D/H/W 维生效
    // （N 维原样继承、C 维继承 filter N 维 range，均不参与），下界不小于 1（RT1.0 无零 Tensor
    // 下界 0 特判，恒为 1），上界 -1 透传、否则封顶 4096
    const size_t dhwIdxList[] = {xIdx[kIdxListDIdx], xIdx[kIdxListHIdx], xIdx[kIdxListWIdx]};
    for (size_t idx : dhwIdxList) {
        outRange[idx].first = std::max(outRange[idx].first, kDynamicRangeLowerBound);
        if (outRange[idx].second != kUnknownDim) {
            outRange[idx].second = std::min(outRange[idx].second, kDynamicRangeUpperBound);
        }
    }

    outShapeRange->GetMin()->SetDimNum(fmDimNum);
    outShapeRange->GetMax()->SetDimNum(fmDimNum);
    for (size_t i = 0; i < fmDimNum; ++i) {
        outShapeRange->GetMin()->SetDim(i, outRange[i].first);
        outShapeRange->GetMax()->SetDim(i, outRange[i].second);
    }
    OP_LOGD(opName, "Conv3D out range min: %s, max: %s", Ops::Base::ToString(*outShapeRange->GetMin()).c_str(),
            Ops::Base::ToString(*outShapeRange->GetMax()).c_str());
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(Conv3D)
    .InferShape(InferShapeForConv3D)
    .InferShapeRange(InferShapeRangeForConv3D)
    .PrivateAttr("padding", "")
    .PrivateAttr("_op_impl_mode_enum", static_cast<int64_t>(0));
} // namespace ops
