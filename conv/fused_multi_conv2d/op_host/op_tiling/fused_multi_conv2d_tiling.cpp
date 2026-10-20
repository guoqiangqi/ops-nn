/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <vector>
#include <limits>
#include "../fused_multi_conv2d_attrs.h"
#include "../fused_multi_conv2d_tiling.h"

#include "../../op_kernel/fused_multi_conv2d_shape.h"

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "platform/soc_spec.h"

namespace {
namespace S = FusedMultiConv2dShape;

using namespace FusedMultiConv2dAttrs;

constexpr int64_t RELU_NO = 0;
constexpr int64_t RELU_NORMAL = 1;
constexpr int64_t RELU_SCALAR = 2;
constexpr int64_t RELU_VECTOR = 3;

constexpr size_t IR_X = 0;
constexpr size_t IR_FILTERS = 1;
constexpr size_t IR_BIAS = 2;
constexpr size_t IR_SCALE = 3;
constexpr size_t IR_RELU_WEIGHT = 4;

constexpr size_t NUM_CONVS = 2;

// 检查输入列表是否包含两个卷积实例。
inline bool ExpectedInstanceNum(const char* name, size_t got, const char* nodeName)
{
    if (got == NUM_CONVS) {
        return true;
    }
    OP_LOGE(nodeName,
            "fused_multi_conv2d: %s 这个 DYNAMIC list 必须正好 %zu 个实例（每层一个），实际 %zu。"
            "实例数不能随「有几个是真的」变 —— DYNAMIC 输入的实例数不允许为 0"
            "（atc 报 EZ3002 the quantity of dynamic input should be larger than zero），"
            "所以恒长，哪些是真的由 bias_mask 属性和 dtype 组合决定",
            name, NUM_CONVS, got);
    return false;
}

// 读取整型属性，缺省时使用 dflt。
inline int64_t ReadIntAttr(const gert::RuntimeAttrs* attrs, size_t idx, int64_t dflt)
{
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return dflt;
    }
    const int64_t* p = attrs->GetInt(idx);
    return (p == nullptr) ? dflt : *p;
}

enum class ReqKind { kInt, kListInt, kListBool };
// 检查必填属性是否存在。
inline bool RequiredAttrsPresent(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    struct Req {
        size_t idx;
        const char* name;
        ReqKind kind;
    };
    static const Req kReq[] = {

        {ATTR_BIAS_MASK, "bias_mask", ReqKind::kListBool},
    };
    for (const Req& r : kReq) {
        bool missing = (attrs == nullptr) || (attrs->GetAttrNum() <= r.idx);
        if (!missing) {
            switch (r.kind) {
                case ReqKind::kInt:
                    missing = (attrs->GetInt(r.idx) == nullptr);
                    break;
                case ReqKind::kListInt:
                    missing = (attrs->GetListInt(r.idx) == nullptr);
                    break;
                case ReqKind::kListBool:
                    missing = (attrs->GetAttrPointer<gert::ContinuousVector>(r.idx) == nullptr);
                    break;
                default:
                    missing = true;
                    break;
            }
        }
        if (missing) {
            OP_LOGE(nodeName,
                    "fused_multi_conv2d: 属性 %s 是必填的，节点上没有。"
                    "它没有可用的缺省值 —— 回落到缺省会静默编出一个几何或通路全错的 om，"
                    "只在板上表现为数值不对（属性总数 %zu，它的下标是 %zu）",
                    r.name, attrs == nullptr ? static_cast<size_t>(0) : attrs->GetAttrNum(), r.idx);
            return false;
        }
    }
    return true;
}

// 检查公开属性、SDK 保留槽和私有定标属性的布局。
inline bool CheckPrivateAttrsLayout(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    const size_t count = attrs == nullptr ? 0 : attrs->GetAttrNum();

    if (count >= RUNTIME_ATTR_COUNT) {
        return true;
    }
    OP_LOGE(nodeName,
            "fused_multi_conv2d: invalid RuntimeAttrs layout (%zu attrs): expected %zu public + "
            "1 compiler-injected ascendc_op_para_size + 1 private fixed_shift_value (at least %zu total)",
            count, static_cast<size_t>(PUBLIC_ATTR_COUNT), static_cast<size_t>(RUNTIME_ATTR_COUNT));
    return false;
}

// 读取每层一个的整型列表，缺省时使用给定默认值。
inline bool ReadPerConvInts(const gert::RuntimeAttrs* attrs, size_t idx, const char* name, int64_t dflt,
                            const char* nodeName, int64_t out[NUM_CONVS])
{
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = dflt;
    }
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return true;
    }

    const auto* v = attrs->GetListInt(idx);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName,
                "fused_multi_conv2d: 属性 %s 给了就必须正好 %zu 个（每层一个），实际 %zu 个。"
                "短列表**不会**被补成缺省 —— 那样你给的值会被悄悄丢掉，而这个属性"
                "写错不报任何错，只表现为数值不对",
                name, NUM_CONVS, static_cast<size_t>(v->GetSize()));
        return false;
    }
    const int64_t* p = v->GetData();
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = p[c];
    }
    return true;
}

// 读取每层一个的布尔列表，缺省时使用给定默认值。
inline bool ReadPerConvBools(const gert::RuntimeAttrs* attrs, size_t idx, const char* name, const char* nodeName,
                             bool out[NUM_CONVS])
{
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = false;
    }
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        OP_LOGE(nodeName, "fused_multi_conv2d: 属性 %s 是必填的，节点上没有", name);
        return false;
    }
    const auto* v = attrs->GetAttrPointer<gert::ContinuousVector>(idx);
    if (v == nullptr) {
        OP_LOGE(nodeName, "fused_multi_conv2d: 属性 %s 必须是 ListBool（每层一个布尔）", name);
        return false;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName,
                "fused_multi_conv2d: 属性 %s 必须正好 %zu 个（每层一个），实际 %zu 个。"
                "短列表**不会**被补成缺省 —— 那样你给的值会被悄悄丢掉，而这个属性"
                "写错不报任何错，只表现为数值不对",
                name, NUM_CONVS, static_cast<size_t>(v->GetSize()));
        return false;
    }
    const auto* p = static_cast<const bool*>(v->GetData());
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = p[c];
    }
    return true;
}

// 检查当前仅支持默认值的卷积属性。
inline bool CheckReservedAttrs(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    if (attrs == nullptr) {
        return true;
    }
    struct ListReq {
        size_t idx;
        const char* name;
        size_t count;
        int64_t value;
    };
    static const ListReq kLists[] = {
        {ATTR_DILATIONS, "dilations", 8, 1},           {ATTR_GROUPS, "groups", NUM_CONVS, 1},
        {ATTR_OFFSET_X, "offset_x", NUM_CONVS, 0},     {ATTR_DATA_FORMAT, "data_format", NUM_CONVS, 0},
        {ATTR_ROUND_MODE, "round_mode", NUM_CONVS, 0}, {ATTR_PAD_MODE, "pad_mode", NUM_CONVS, 0},
    };
    for (const auto& req : kLists) {
        if (attrs->GetAttrNum() <= req.idx) {
            continue;
        }
        const auto* values = attrs->GetListInt(req.idx);
        if (values == nullptr) {
            continue;
        }
        if (values->GetSize() != req.count) {
            OP_LOGE(nodeName, "fused_multi_conv2d: %s requires %zu entries", req.name, req.count);
            return false;
        }
        for (size_t i = 0; i < req.count; ++i) {
            if (values->GetData()[i] != req.value) {
                if (MappedEnumAttrIndex(req.name) != PUBLIC_ATTR_COUNT) {
                    const char* mapped = MappedEnumValueName(req.idx, values->GetData()[i]);
                    OP_LOGE(nodeName, "fused_multi_conv2d: %s[%zu]=%ld (%s) is %s; only 0 (%s) is supported", req.name,
                            i, values->GetData()[i], mapped == nullptr ? "unknown" : mapped,
                            mapped == nullptr ? "an invalid enum code" : "not implemented",
                            MappedEnumValueName(req.idx, 0));
                } else {
                    OP_LOGE(nodeName, "fused_multi_conv2d: %s[%zu] must be %ld", req.name, i, req.value);
                }
                return false;
            }
        }
    }
    if (attrs->GetAttrNum() > ATTR_ENABLE_HF32) {
        const auto* v = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_ENABLE_HF32);
        if (v != nullptr) {
            if (v->GetSize() != NUM_CONVS) {
                OP_LOGE(nodeName, "fused_multi_conv2d: enable_hf32 requires two entries");
                return false;
            }
            const bool* values = static_cast<const bool*>(v->GetData());
            if (values[0] || values[1]) {
                OP_LOGE(nodeName, "fused_multi_conv2d: enable_hf32 only supports [false,false]");
                return false;
            }
        }
    }
    return true;
}

int64_t DimOr(const gert::StorageShape* s, size_t i)
{
    return i < s->GetStorageShape().GetDimNum() ? s->GetStorageShape().GetDim(i) : -1;
}
size_t NDims(const gert::StorageShape* s) { return s->GetStorageShape().GetDimNum(); }

// 将每层 [上,下,左,右] 的 padding 转为对称高、宽补边。
bool ReadPads(const gert::RuntimeAttrs* attrs, const char* nodeName, int& ph1, int& pw1, int& ph2, int& pw2)
{
    ph1 = pw1 = ph2 = pw2 = 0;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_PADS) {
        return true;
    }
    const auto* v = attrs->GetListInt(ATTR_PADS);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != 8) {
        OP_LOGE(nodeName, "fused_multi_conv2d: pads requires eight entries [T1,B1,L1,R1,T2,B2,L2,R2]");
        return false;
    }
    const int64_t* q = v->GetData();
    for (size_t i = 0; i < 8; ++i) {
        if (q[i] < 0 || q[i] > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_multi_conv2d: pads[%zu] must be a nonnegative int", i);
            return false;
        }
    }
    for (size_t i = 0; i < 8; i += 2) {
        if (q[i] != q[i + 1]) {
            OP_LOGE(nodeName, "fused_multi_conv2d: pads must be symmetric: entries %zu and %zu differ", i, i + 1);
            return false;
        }
    }
    ph1 = static_cast<int>(q[0]);
    pw1 = static_cast<int>(q[2]);
    ph2 = static_cast<int>(q[4]);
    pw2 = static_cast<int>(q[6]);
    return true;
}

struct LogicalFilter {
    int64_t cout = 0;
    int64_t ci = 0;
    int64_t kh = 0;
    int64_t kw = 0;
};

// 按 filter 原始格式读取输出通道、输入通道和卷积核高宽。
bool ReadLogicalFilter(const gert::Shape* shape, const gert::CompileTimeTensorDesc* desc, const char* nodeName,
                       size_t layer, LogicalFilter& out)
{
    if (shape == nullptr || desc == nullptr || shape->GetDimNum() != 4) {
        OP_LOGE(nodeName, "fused_multi_conv2d: filter%zu requires a four-dimensional logical origin shape", layer);
        return false;
    }
    size_t n = 0, c = 1, h = 2, w = 3;
    switch (static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetOriginFormat()))) {
        case ge::FORMAT_NCHW:
            break;
        case ge::FORMAT_NHWC:
            c = 3;
            h = 1;
            w = 2;
            break;
        case ge::FORMAT_HWCN:
            n = 3;
            c = 2;
            h = 0;
            w = 1;
            break;
        default:
            OP_LOGE(nodeName, "fused_multi_conv2d: filter%zu origin format must be NCHW, NHWC or HWCN, got %d", layer,
                    static_cast<int>(desc->GetOriginFormat()));
            return false;
    }
    out = {shape->GetDim(n), shape->GetDim(c), shape->GetDim(h), shape->GetDim(w)};
    for (int64_t d : {out.cout, out.ci, out.kh, out.kw}) {
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_multi_conv2d: filter%zu requires positive static logical dimensions in int range",
                    layer);
            return false;
        }
    }
    return true;
}

// 读取 [H1,W1,H2,W2]，返回每层相等的高宽步长。
bool ReadStrides(const gert::RuntimeAttrs* attrs, const char* nodeName, int& o0, int& o1)
{
    o0 = o1 = 1;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_STRIDES) {
        return true;
    }
    const auto* v = attrs->GetListInt(ATTR_STRIDES);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != 4) {
        OP_LOGE(nodeName, "fused_multi_conv2d: strides requires four entries [H1,W1,H2,W2]");
        return false;
    }
    const int64_t* p = v->GetData();
    for (size_t i = 0; i < 4; ++i) {
        if (p[i] <= 0 || p[i] > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_multi_conv2d: strides[%zu] must be a positive int", i);
            return false;
        }
    }
    if (p[0] != p[1] || p[2] != p[3]) {
        OP_LOGE(nodeName, "fused_multi_conv2d: each convolution requires equal height and width strides");
        return false;
    }
    o0 = static_cast<int>(p[0]);
    o1 = static_cast<int>(p[2]);
    return true;
}

// 计算单轴卷积输出长度，并检查尺寸范围。
bool CheckedConvExtent(int64_t input, int kernel, int stride, int pad, const char* nodeName, int64_t& output)
{
    const int64_t padded = input + 2LL * pad;
    if (input <= 0 || kernel <= 0 || stride <= 0 || pad < 0 || padded < kernel ||
        padded > std::numeric_limits<int>::max()) {
        OP_LOGE(nodeName, "fused_multi_conv2d: padded convolution extent must contain its kernel and fit int");
        return false;
    }
    output = (padded - kernel) / stride + 1;
    return output > 0 && output <= std::numeric_limits<int>::max();
}

} // namespace

namespace optiling {

// 校验输入和属性，选择分块并序列化 kernel 所需参数。
static ge::graphStatus TilingForFusedMultiConv2d(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    if (platform.GetCurNpuArch() != NpuArch::DAV_5102) {
        return ge::GRAPH_FAILED;
    }

    uint32_t aicNum = platform.GetCoreNumAic();
    if (aicNum == 0) {
        return ge::GRAPH_FAILED;
    }

    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    if (filtersInfo == nullptr || filtersInfo->GetInstanceNum() != NUM_CONVS) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: filters 这个 DYNAMIC list 必须正好 2 个实例（conv1/conv2），实际 %zu",
                filtersInfo == nullptr ? static_cast<size_t>(0) : filtersInfo->GetInstanceNum());
        return ge::GRAPH_FAILED;
    }
    const auto* xDesc = context->GetRequiredInputDesc(IR_X);
    const auto* f1Desc = context->GetDynamicInputDesc(IR_FILTERS, 0);
    const auto* f2Desc = context->GetDynamicInputDesc(IR_FILTERS, 1);
    if (xDesc == nullptr || f1Desc == nullptr || f2Desc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType f1Dtype = f1Desc->GetDataType();
    const ge::DataType f2Dtype = f2Desc->GetDataType();
    if (xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }
    const int elemBytes = (xDtype == ge::DT_FLOAT16) ? 2 : 1;

    const auto* yDesc = context->GetOutputDesc(0);
    if (yDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType yDtype = yDesc->GetDataType();

    const gert::StorageShape* xShape = context->GetRequiredInputShape(IR_X);
    const gert::StorageShape* f1Shape = context->GetDynamicInputShape(IR_FILTERS, 0);
    const gert::StorageShape* f2Shape = context->GetDynamicInputShape(IR_FILTERS, 1);

    const auto* biasInfo = context->GetIrInputInstanceInfo(IR_BIAS);
    const auto* scaleInfo = context->GetIrInputInstanceInfo(IR_SCALE);
    const auto* reluWeightInfo = context->GetIrInputInstanceInfo(IR_RELU_WEIGHT);
    const size_t biasNum = (biasInfo == nullptr) ? 0U : biasInfo->GetInstanceNum();
    const size_t scaleNum = (scaleInfo == nullptr) ? 0U : scaleInfo->GetInstanceNum();
    const size_t reluWeightNum = (reluWeightInfo == nullptr) ? 0U : reluWeightInfo->GetInstanceNum();
    if (!ExpectedInstanceNum("bias", biasNum, context->GetNodeName()) ||
        !ExpectedInstanceNum("scale", scaleNum, context->GetNodeName()) ||
        !ExpectedInstanceNum("relu_weight", reluWeightNum, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    const bool allFp16 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_FLOAT16 && f2Dtype == ge::DT_FLOAT16 &&
                         yDtype == ge::DT_FLOAT16;
    const bool allInt8 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 && f2Dtype == ge::DT_INT8 &&
                         yDtype == ge::DT_INT8;
    const bool s8f16 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 && f2Dtype == ge::DT_INT8 &&
                       yDtype == ge::DT_FLOAT16;
    const bool a16w8 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_INT8 && f2Dtype == ge::DT_INT8 &&
                       yDtype == ge::DT_FLOAT16;
    if (!allFp16 && !allInt8 && !s8f16 && !a16w8) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: unsupported dtype combination x=%d filter1=%d filter2=%d y=%d。"
                "合法的四条是 fp16/fp16->fp16、int8/int8->int8、int8/int8->fp16、fp16/int8->fp16"
                "（y 的 dtype 由 dtype 属性决定）",
                static_cast<int>(xDtype), static_cast<int>(f1Dtype), static_cast<int>(f2Dtype),
                static_cast<int>(yDtype));
        return ge::GRAPH_FAILED;
    }

    const bool hasQuantScale1 = !allFp16;
    const bool hasQuantScale2 = allInt8;
    const bool hasDeqScale2 = s8f16 || a16w8;

    const auto* biasAttrsEarly = context->GetAttrs();
    bool biasFlags[NUM_CONVS];
    if (!ReadPerConvBools(biasAttrsEarly, ATTR_BIAS_MASK, "bias_mask", context->GetNodeName(), biasFlags)) {
        return ge::GRAPH_FAILED;
    }
    const bool hasBias1 = biasFlags[0];
    const bool hasBias2 = biasFlags[1];

    const gert::StorageShape* b1Shape = hasBias1 ? context->GetDynamicInputShape(IR_BIAS, 0) : nullptr;
    const gert::StorageShape* b2Shape = hasBias2 ? context->GetDynamicInputShape(IR_BIAS, 1) : nullptr;

    const gert::StorageShape* q1Shape = hasQuantScale1 ? context->GetDynamicInputShape(IR_SCALE, 0) : nullptr;
    const gert::StorageShape* q2Shape = hasQuantScale2 ? context->GetDynamicInputShape(IR_SCALE, 1) : nullptr;
    const gert::StorageShape* dq2Shape = hasDeqScale2 ? context->GetDynamicInputShape(IR_SCALE, 1) : nullptr;
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType wantBias = allFp16 ? ge::DT_FLOAT16 : ge::DT_INT32;
    const auto* b1Desc = hasBias1 ? context->GetDynamicInputDesc(IR_BIAS, 0) : nullptr;
    const auto* b2Desc = hasBias2 ? context->GetDynamicInputDesc(IR_BIAS, 1) : nullptr;
    if ((b1Desc != nullptr && b1Desc->GetDataType() != wantBias) ||
        (b2Desc != nullptr && b2Desc->GetDataType() != wantBias)) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: bias dtype must be %d for this path",
                static_cast<int>(wantBias));
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();

    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!RequiredAttrsPresent(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    if (!CheckReservedAttrs(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckPrivateAttrsLayout(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    int64_t fixedShift[NUM_CONVS];
    if (!ReadPerConvInts(attrs, ATTR_FIXED_SHIFT, FIXED_SHIFT_ATTR, DEFAULT_FIXED_SHIFT, context->GetNodeName(),
                         fixedShift)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t fs1v = fixedShift[0];
    const int64_t fs2v = fixedShift[1];
    const int64_t useFs1 = fs1v;
    const int64_t fs1Limit = a16w8 ? 29 : S::FIX_SHIFT_LEN_A16W16;
    if (useFs1 < 0 || useFs1 > fs1Limit || fs2v < 0 || fs2v > S::FIX_SHIFT_LEN_A16W16) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: fixed_shift_value requires first entry in [0,%ld], second in [0,58]", fs1Limit);
        return ge::GRAPH_FAILED;
    }

    int64_t reluModes[NUM_CONVS];
    if (!ReadPerConvInts(attrs, ATTR_ENABLE_RELU, "enable_relu", RELU_NORMAL, context->GetNodeName(), reluModes)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        if (reluModes[c] == RELU_SCALAR || reluModes[c] == RELU_VECTOR) {
            OP_LOGE(context->GetNodeName(),
                    "fused_multi_conv2d: relu[%zu] = %ld（%s）目前不支持。斜率表 relu_weight 这个"
                    "输入已经在原型里声明了，但 kernel 侧还没落地 —— 硬件是支持的"
                    "（dav_m510 的 preReluMode，而且全仓只有 MC62 支持），落地时还要处理"
                    "reluEn 必须同时置 false、以及 VECTOR_RELU 会强制 fixpipe 的 n 方向"
                    "切分这两件事。合法值目前是 0（关）和 1（普通 relu）",
                    c, static_cast<long>(reluModes[c]), reluModes[c] == RELU_SCALAR ? "SCALAR_RELU" : "VECTOR_RELU");
            return ge::GRAPH_FAILED;
        }
        if (reluModes[c] != RELU_NO && reluModes[c] != RELU_NORMAL) {
            OP_LOGE(context->GetNodeName(),
                    "fused_multi_conv2d: relu[%zu] = %ld 不是合法的 ReluMode。合法值是 "
                    "0=NO_RELU 1=NORMAL_RELU 2=SCALAR_RELU 3=VECTOR_RELU，其中 2/3 "
                    "目前还不支持",
                    c, static_cast<long>(reluModes[c]));
            return ge::GRAPH_FAILED;
        }
    }

    const bool relu1 = reluModes[0] != RELU_NO;
    const bool relu2 = reluModes[1] != RELU_NO;

    LogicalFilter filter1, filter2;
    if (!ReadLogicalFilter(&f1Shape->GetOriginShape(), f1Desc, context->GetNodeName(), 1, filter1) ||
        !ReadLogicalFilter(&f2Shape->GetOriginShape(), f2Desc, context->GetNodeName(), 2, filter2)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GetPrimaryFormat(xDesc->GetStorageFormat()) != ge::FORMAT_NCHW ||
        ge::GetPrimaryFormat(yDesc->GetStorageFormat()) != ge::FORMAT_NCHW ||
        ge::GetPrimaryFormat(f1Desc->GetStorageFormat()) != ge::FORMAT_FRACTAL_Z ||
        ge::GetPrimaryFormat(f2Desc->GetStorageFormat()) != ge::FORMAT_FRACTAL_Z) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: storage formats must be NCHW/FRACTAL_Z/FRACTAL_Z/NCHW");
        return ge::GRAPH_FAILED;
    }
    int kh1 = static_cast<int>(filter1.kh), kw1 = static_cast<int>(filter1.kw);
    int kh2 = static_cast<int>(filter2.kh), kw2 = static_cast<int>(filter2.kw);
    int stride1 = 0, stride2 = 0;
    int padH1 = 0, padW1 = 0, padH2 = 0, padW2 = 0;
    if (!ReadStrides(attrs, context->GetNodeName(), stride1, stride2) ||
        !ReadPads(attrs, context->GetNodeName(), padH1, padW1, padH2, padW2)) {
        return ge::GRAPH_FAILED;
    }

    if (NDims(xShape) != 4 || NDims(f1Shape) != 4 || NDims(f2Shape) != 4 || NDims(yShape) != 4) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: x / filter1 / filter2 / y 都必须是 4 维");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        const int64_t d = DimOr(xShape, i);
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: x requires positive static dimensions in int range");
            return ge::GRAPH_FAILED;
        }
    }
    const int weightElemBytes = (f1Dtype == ge::DT_FLOAT16) ? 2 : 1;
    const int64_t c0 = 32 / weightElemBytes;
    const int64_t cout1 = filter1.cout;
    const int64_t cout2 = filter2.cout;
    if (filter1.ci != DimOr(xShape, 1) || filter2.ci != cout1) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: filter logical Cin must match x channels and preceding Cout");
        return ge::GRAPH_FAILED;
    }

    S::Params p;
    p.hasDeqScale2 = hasDeqScale2 ? 1 : 0;
    p.n = static_cast<int>(DimOr(xShape, 0));
    p.ci = static_cast<int>(DimOr(xShape, 1));
    p.hi = static_cast<int>(DimOr(xShape, 2));
    p.wi = static_cast<int>(DimOr(xShape, 3));
    p.cout1 = static_cast<int>(cout1);
    p.cout2 = static_cast<int>(cout2);
    p.kh1 = kh1;
    p.kw1 = kw1;
    p.kh2 = kh2;
    p.kw2 = kw2;
    p.stride1 = stride1;
    p.stride2 = stride2;
    p.padH1 = padH1;
    p.padW1 = padW1;
    p.padH2 = padH2;
    p.padW2 = padW2;
    p.elemBytes = elemBytes;
    p.weightElemBytes = weightElemBytes;
    p.midElemBytes = allFp16 ? 2 : 1;
    p.biasElemBytes = allFp16 ? 2 : 4;
    p.hasQuantScale1 = hasQuantScale1 ? 1 : 0;
    p.hasQuantScale2 = hasQuantScale2 ? 1 : 0;

    uint64_t l1Size = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    const int l1Budget = (l1Size == 0) ? (1024 * 1024) : static_cast<int>(l1Size);

    int64_t ho1 = 0, wo1 = 0, ho2 = 0, wo2 = 0;
    if (!CheckedConvExtent(p.hi, p.kh1, p.stride1, p.padH1, context->GetNodeName(), ho1) ||
        !CheckedConvExtent(p.wi, p.kw1, p.stride1, p.padW1, context->GetNodeName(), wo1) ||
        !CheckedConvExtent(ho1, p.kh2, p.stride2, p.padH2, context->GetNodeName(), ho2) ||
        !CheckedConvExtent(wo1, p.kw2, p.stride2, p.padW2, context->GetNodeName(), wo2)) {
        return ge::GRAPH_FAILED;
    }

    S::Geometry g;
    const int rc = S::PickHb(p, static_cast<int>(aicNum), l1Budget, g);
    if (rc != S::RJ_OK) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d[%s]: 这个形状服务不了 —— %s。"
                "x=[%d,%d,%d,%d] cout1=%d cout2=%d k=%dx%d/%dx%d stride=%d/%d pad=%d,%d/%d,%d elemBytes=%d，"
                "L1 预算 %d 字节。"
                "这个算子要求 conv1 的一个 band 连同两套权重全部装进 L1（中间结果不落 GM）。",
                FC2D_GEOM_REV, S::RejectText(rc), p.n, p.ci, p.hi, p.wi, p.cout1, p.cout2, p.kh1, p.kw1, S::Kh2(p),
                S::Kw2(p), p.stride1, p.stride2, p.padH1, p.padW1, p.padH2, p.padW2, p.elemBytes, l1Budget);
        return ge::GRAPH_FAILED;
    }

    const bool ok = p.n >= 1 && p.ci >= 1 && p.hi >= 1 && p.wi >= 1 && DimOr(f1Shape, 0) == g.fz1K &&
                    DimOr(f1Shape, 1) == g.fz1N && DimOr(f1Shape, 2) == 16 && DimOr(f1Shape, 3) == c0 && cout2 >= 1 &&
                    DimOr(f2Shape, 0) == g.fz2K && DimOr(f2Shape, 1) == g.fz2N && DimOr(f2Shape, 2) == 16 &&
                    DimOr(f2Shape, 3) == c0 && (!hasBias1 || DimOr(b1Shape, 0) == p.cout1) &&
                    (!hasBias2 || DimOr(b2Shape, 0) == p.cout2) && (!hasDeqScale2 || DimOr(dq2Shape, 0) == p.cout2) &&
                    (!hasQuantScale1 || DimOr(q1Shape, 0) == p.cout1) &&
                    (!hasQuantScale2 || DimOr(q2Shape, 0) == p.cout2) && DimOr(yShape, 0) == p.n &&
                    DimOr(yShape, 1) == p.cout2 && DimOr(yShape, 2) == g.ho2 && DimOr(yShape, 3) == g.wo2;
    if (!ok) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: shape 对不上。期望 filter1=[%d,%d,16,%ld] filter2=[%d,%d,16,%ld] "
                "bias1=[%d] bias2=[%d] y=[%d,%d,%d,%d]；实际 filter1=[%ld,%ld,%ld,%ld] filter2=[%ld,%ld,%ld,%ld] "
                "y=[%ld,%ld,%ld,%ld]",
                g.fz1K, g.fz1N, static_cast<long>(c0), g.fz2K, g.fz2N, static_cast<long>(c0), p.cout1, p.cout2, p.n,
                p.cout2, g.ho2, g.wo2, static_cast<long>(DimOr(f1Shape, 0)), static_cast<long>(DimOr(f1Shape, 1)),
                static_cast<long>(DimOr(f1Shape, 2)), static_cast<long>(DimOr(f1Shape, 3)),
                static_cast<long>(DimOr(f2Shape, 0)), static_cast<long>(DimOr(f2Shape, 1)),
                static_cast<long>(DimOr(f2Shape, 2)), static_cast<long>(DimOr(f2Shape, 3)),
                static_cast<long>(DimOr(yShape, 0)), static_cast<long>(DimOr(yShape, 1)),
                static_cast<long>(DimOr(yShape, 2)), static_cast<long>(DimOr(yShape, 3)));
        return ge::GRAPH_FAILED;
    }

    const uint32_t total = static_cast<uint32_t>(g.chunkTotal);
    uint32_t blockDim = aicNum < total ? aicNum : total;
    uint32_t chunksPerCore = (total + blockDim - 1) / blockDim;

    blockDim = (total + chunksPerCore - 1) / chunksPerCore;

    S::FlatGeom flat;
    S::Flatten(g, static_cast<int>(chunksPerCore), flat);

    FusedMultiConv2dTilingData tilingData;

#define FC2D_SET_FIELD(member, name) tilingData.set_##name(static_cast<uint32_t>(flat.member));
    FC2D_FLAT_FIELDS(FC2D_SET_FIELD)
#undef FC2D_SET_FIELD

    tilingData.set_blockDim(blockDim);
    tilingData.set_fixedShift1(static_cast<uint32_t>(useFs1));
    tilingData.set_fixedShift2(static_cast<uint32_t>(fs2v));
    tilingData.set_hasBias1(hasBias1 ? 1U : 0U);
    tilingData.set_hasBias2(hasBias2 ? 1U : 0U);
    tilingData.set_relu1(relu1 ? 1U : 0U);
    tilingData.set_relu2(relu2 ? 1U : 0U);
    OP_LOGI(context->GetNodeName(),
            "fused_multi_conv2d tiling[%s]: hb=%d nchunk=%d wseg=%d nwseg=%d chunkTotal=%u blockDim=%u/%u | "
            "mid %d 行 x %d 列, staging %d 行 x %d 列 | tileK %d/%d, M 子块上限 %d/%d 个位置, "
            "L0B 折 %d/%d 段, 权重摆法 %d/%d | L0C 槽跨距 %d | L1 %d/%d 字节",
            FC2D_GEOM_REV, g.hb, g.nchunk, g.wseg, g.nwseg, total, blockDim, aicNum, g.midRows, g.wSubMax, g.xRows,
            g.wInMax, g.tileK1, g.tileK2, g.mMax1, g.mMax2, g.l0bChunks1, g.l0bChunks2, g.w1Stage, g.w2Stage,
            g.l0cStride, g.l1Used, l1Budget);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(16 * 1024 * 1024);

    return ge::GRAPH_SUCCESS;
}

// 准备算子编译期信息。
static ge::graphStatus TilingPrepareForFusedMultiConv2d(gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(FusedMultiConv2d).Tiling(TilingForFusedMultiConv2d).TilingParse<int>(TilingPrepareForFusedMultiConv2d);
} // namespace optiling

namespace ops {
// 根据两张 filter 的逻辑形状和卷积属性推导输出形状。
static ge::graphStatus InferShapeForFusedMultiConv2d(gert::InferShapeContext* context)
{
    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    const size_t filtersNum = (filtersInfo == nullptr) ? 0U : filtersInfo->GetInstanceNum();
    const gert::Shape* xShape = context->GetRequiredInputShape(IR_X);
    const gert::Shape* f1Shape = context->GetDynamicInputShape(IR_FILTERS, 0);
    const gert::Shape* f2Shape = context->GetDynamicInputShape(IR_FILTERS, 1);
    gert::Shape* yShape = context->GetOutputShape(0);

    if (filtersNum != 2U) {
        OP_LOGE(context->GetNodeName(),
                "infershape: filters 这个 DYNAMIC list 必须正好 2 个实例（conv1/conv2），实际 %zu", filtersNum);
        return ge::GRAPH_FAILED;
    }
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "infershape: 取形状失败 x=%d filters0=%d filters1=%d y=%d（1=拿到了）",
                xShape != nullptr, f1Shape != nullptr, f2Shape != nullptr, yShape != nullptr);
        return ge::GRAPH_FAILED;
    }
    const auto* xDesc = context->GetRequiredInputDesc(IR_X);
    const auto* f1Desc = context->GetDynamicInputDesc(IR_FILTERS, 0);
    const auto* f2Desc = context->GetDynamicInputDesc(IR_FILTERS, 1);
    LogicalFilter filter1, filter2;
    if (xDesc == nullptr || ge::GetPrimaryFormat(xDesc->GetOriginFormat()) != ge::FORMAT_NCHW ||
        xShape->GetDimNum() != 4 || !ReadLogicalFilter(f1Shape, f1Desc, context->GetNodeName(), 1, filter1) ||
        !ReadLogicalFilter(f2Shape, f2Desc, context->GetNodeName(), 2, filter2)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        const int64_t d = xShape->GetDim(i);
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(context->GetNodeName(), "infershape: x requires positive static dimensions in int range");
            return ge::GRAPH_FAILED;
        }
    }
    if (filter1.ci != xShape->GetDim(1) || filter2.ci != filter1.cout) {
        OP_LOGE(context->GetNodeName(), "infershape: logical filter Cin does not match preceding tensor channels");
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    int kh1 = static_cast<int>(filter1.kh), kw1 = static_cast<int>(filter1.kw);
    int kh2 = static_cast<int>(filter2.kh), kw2 = static_cast<int>(filter2.kw);
    int stride1 = 0, stride2 = 0;
    int padH1 = 0, padW1 = 0, padH2 = 0, padW2 = 0;
    if (!ReadStrides(attrs, context->GetNodeName(), stride1, stride2) ||
        !ReadPads(attrs, context->GetNodeName(), padH1, padW1, padH2, padW2)) {
        return ge::GRAPH_FAILED;
    }
    if (kh1 <= 0 || kw1 <= 0 || kh2 <= 0 || kw2 <= 0 || stride1 <= 0 || stride2 <= 0 || padH1 < 0 || padW1 < 0 ||
        padH2 < 0 || padW2 < 0) {
        OP_LOGE(context->GetNodeName(),
                "infershape: 属性非法 k1=%dx%d k2=%dx%d strides=%d/%d pads=%d,%d/%d,%d"
                "（全 0 一般是属性没读到，不是真传了 0；attrs=%d）",
                kh1, kw1, kh2, kw2, stride1, stride2, padH1, padW1, padH2, padW2, attrs != nullptr);
        return ge::GRAPH_FAILED;
    }

    const int64_t n = xShape->GetDim(0);
    const int64_t hi = xShape->GetDim(2);
    const int64_t wi = xShape->GetDim(3);
    const int64_t cout2 = filter2.cout;
    int64_t ho1 = 0, wo1 = 0, ho2 = 0, wo2 = 0;
    if (!CheckedConvExtent(hi, kh1, stride1, padH1, context->GetNodeName(), ho1) ||
        !CheckedConvExtent(wi, kw1, stride1, padW1, context->GetNodeName(), wo1) ||
        !CheckedConvExtent(ho1, kh2, stride2, padH2, context->GetNodeName(), ho2) ||
        !CheckedConvExtent(wo1, kw2, stride2, padW2, context->GetNodeName(), wo2)) {
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(4);
    yShape->SetDim(0, n);
    yShape->SetDim(1, cout2);
    yShape->SetDim(2, ho2);
    yShape->SetDim(3, wo2);
    OP_LOGD(context->GetNodeName(), "infershape: y = [%ld, %ld, %ld, %ld]（filters 实例数 %zu）", n, cout2, ho2, wo2,
            filtersNum);
    return ge::GRAPH_SUCCESS;
}

// 根据 dtype 属性或输入类型确定输出数据类型。
static ge::graphStatus InferDataTypeForFusedMultiConv2d(gert::InferDataTypeContext* context)
{
    const auto* attrs = context->GetAttrs();
    int64_t outDt = ReadIntAttr(attrs, ATTR_DTYPE, -1);
    if (outDt == -1) {
        outDt = static_cast<int64_t>(context->GetInputDataType(0));
    }
    if (outDt != static_cast<int64_t>(ge::DT_FLOAT16) && outDt != static_cast<int64_t>(ge::DT_INT8)) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: dtype 只支持 DT_FLOAT16(%d) 和 DT_INT8(%d)，实际 %lld",
                static_cast<int>(ge::DT_FLOAT16), static_cast<int>(ge::DT_INT8), static_cast<long long>(outDt));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, static_cast<ge::DataType>(outDt));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedMultiConv2d)
    .InferShape(InferShapeForFusedMultiConv2d)
    .InferDataType(InferDataTypeForFusedMultiConv2d)

    .PrivateAttr(FusedMultiConv2dAttrs::FIXED_SHIFT_ATTR,
                 std::vector<int64_t>{FusedMultiConv2dAttrs::DEFAULT_FIXED_SHIFT,
                                      FusedMultiConv2dAttrs::DEFAULT_FIXED_SHIFT});
} // namespace ops
