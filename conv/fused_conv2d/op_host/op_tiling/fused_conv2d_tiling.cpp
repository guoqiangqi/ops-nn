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
 * \file fused_conv2d_tiling.cpp
 * \brief tiling + shape inference for the fused conv1+conv2 operator
 *
 * tiling 在这个算子里只做**一个**决定：band 高度 hb。别的一切（L1 地址表、两张 M
 * 分块表、K 切分、L0B 折几段）都由共用头的 DeriveWithHb() 从 hb 推出来，**在这里
 * 推完、逐字段下发**，kernel 直接读，一次除法都不做。所以这里绝不再写第二份几何 ——
 * 上一次各写一份的结果是 host 说 8 个 chunk、kernel 按 24 个分带，输出只写了 1/3，
 * 上板才发现。
 *
 * 为什么把几何全算在这边：上一版只发 Params + hb，kernel 自己再跑一遍
 * DeriveWithHb()。功能上等价（两边同一个函数），但那一趟有两轮 PickTileK（各几十次
 * 试探、每次四五个整数除法）、两轮 PickL0bChunks、一遍逐 band 校验，还有按值返回的
 * 129 个 int 的分块表 —— 上板 scalar 时间从 3.8us 涨到 18.9us。逐 band 那点窗口
 * 算术（四个 pad、行数、conv1 的分块）留在 kernel 里现算，它随 chunk 变，本来就不是
 * 一个常量。
 *
 * 支持的形状范围就是 DeriveWithHb() 能返回 RJ_OK 的那些，核心是「conv1 的一个
 * band 连同两套权重全部装得进 L1」—— 中间结果不落 GM 是这个融合的全部意义。
 * 装不下就在 tiling 阶段拒掉并打出原因，而不是上板报一条什么都不说明的 MTE 异常。
 */

#include <cstring>
#include <vector>
#include <limits>
#include "../fused_conv2d_attrs.h"
#include "../fused_conv2d_tiling.h"

// **和 kernel 共用同一份几何。**这里绝不再推一份。
// 先例：conv3d_transpose_v2 的 tiling.cpp 也是这样 include op_kernel 下的头的。
#include "../../op_kernel/fused_conv2d_shape.h"
// OP_LOGE 在这里（log.h:1077）。tiling 失败时把原因打出来，
// 否则调用方只看到 GRAPH_FAILED。
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
// platform_ascendc.h only forward-declares NpuArch; soc_spec.h is where the
// enumerators live. Same include ops-nn's other arch-gated tilings use.
#include "platform/soc_spec.h"

namespace {
namespace S = FusedConv2dShape;

// Static compilation inserts an SDK-only slot between public and private attrs.
// The shared enum follows the same convention as ExtendConv2d.
using namespace FusedConv2dAttrs;

// relu 属性的取值 = 硬件的 ReluMode 枚举
//   cann-9.2.0/.../utils/kernel_utils_mode.h:54
//   enum class ReluMode { NO_RELU = 0, NORMAL_RELU = 1, SCALAR_RELU = 2,
//                         VECTOR_RELU = 3 };
// 斜率（relu_weight）还没在 kernel 里落地，所以 2/3 今天一律拒。
constexpr int64_t RELU_NO = 0;
constexpr int64_t RELU_NORMAL = 1;
constexpr int64_t RELU_SCALAR = 2;
constexpr int64_t RELU_VECTOR = 3;

// IR 序号。**提到文件作用域是刻意的**：原来 TilingForFusedConv2d 和
// InferShapeForFusedConv2d 各自声明了一份，两份要靠人盯着才不漂。
//   0 x            REQUIRED
//   1 filters      DYNAMIC  每层一张核
//   2 bias         DYNAMIC  每层一个；哪些是真的由 bias_mask 说
//   3 scale        DYNAMIC  每层一张出口定标表；读不读由 dtype 组合说
//   4 relu_weight  DYNAMIC  每层一张 ReLU 斜率表；读不读由 relu 模式说（今天恒不读）
constexpr size_t IR_X = 0;
constexpr size_t IR_FILTERS = 1;
constexpr size_t IR_BIAS = 2;
constexpr size_t IR_SCALE = 3;
constexpr size_t IR_RELU_WEIGHT = 4;
// 本算子固定融两层。
constexpr size_t NUM_CONVS = 2;

// 四个 DYNAMIC list 的实例数**恒为 NUM_CONVS**，instance i 属于 conv_{i+1}。
//
// 为什么不让长度随「有几个」变 —— 比如 bias_mask=0 时长度 0：**一个 DYNAMIC
// 输入的实例数不能是 0**。实测 atc 报
//     Unsupported_Operator(EZ3002): ... the quantity of dynamic input[bias]
//     should be larger than zero
// 所以「完全不带 bias」和「全 fp16 通路一张定标表都没有」这两种情况，用长度
// 表达不了，只能恒长 + 另有东西说哪些实例是真的：
//     bias         -> bias_mask 属性的第 i 个 entry（ListBool）
//     scale        -> dtype 组合（见下面 allFp16/allInt8/s8f16/a16w8）
//     relu_weight  -> relu 属性的模式（今天只放过 0/1，所以这张表恒不被读）
// 没被选中的实例在图里仍然存在（调用方得给个张量），但 kernel 一次都不读它。
inline bool ExpectedInstanceNum(const char* name, size_t got, const char* nodeName)
{
    if (got == NUM_CONVS) {
        return true;
    }
    OP_LOGE(nodeName,
            "fused_conv2d: %s 这个 DYNAMIC list 必须正好 %zu 个实例（每层一个），实际 %zu。"
            "实例数不能随「有几个是真的」变 —— DYNAMIC 输入的实例数不允许为 0"
            "（atc 报 EZ3002 the quantity of dynamic input should be larger than zero），"
            "所以恒长，哪些是真的由 bias_mask 属性和 dtype 组合决定",
            name, NUM_CONVS, got);
    return false;
}

// Read an optional Int attribute or its registered default; required attrs are checked separately.
// GetAttrNum() 的边界和 nullptr 都要兜住。
inline int64_t ReadIntAttr(const gert::RuntimeAttrs* attrs, size_t idx, int64_t dflt)
{
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return dflt;
    }
    const int64_t* p = attrs->GetInt(idx);
    return (p == nullptr) ? dflt : *p;
}

// dtype / bias_mask remain required; strides / pads have explicit defaults.
//
// 判据用 GetAttrNum() 的边界 + 取值指针是否为空：REQUIRED 被真正执行时这条恒真，
// 所以它平时是死代码；而它一旦触发，说明有一条路径绕过了 Verify，那更该知道。
enum class ReqKind { kInt, kListInt, kListBool };
inline bool RequiredAttrsPresent(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    struct Req {
        size_t idx;
        const char* name;
        ReqKind kind;
    };
    static const Req kReq[] = {
        {ATTR_DTYPE, "dtype", ReqKind::kInt},
        // bias_mask 是 ListBool，取法和 ListInt 不同 —— GetListInt 对它返回
        // nullptr，拿 GetListInt 判存在会把「给了」误判成「没给」。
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
                    "fused_conv2d: 属性 %s 是必填的，节点上没有。"
                    "它没有可用的缺省值 —— 回落到缺省会静默编出一个几何或通路全错的 om，"
                    "只在板上表现为数值不对（属性总数 %zu，它的下标是 %zu）",
                    r.name, attrs == nullptr ? static_cast<size_t>(0) : attrs->GetAttrNum(), r.idx);
            return false;
        }
    }
    return true;
}

// RuntimeAttrs getters reinterpret storage without checking its type. Reject an
// incomplete static layout before reading private slots: otherwise the SDK int
// can be mistaken for a ListInt and silently change MMAD's fixed-point shift.
inline bool CheckPrivateAttrsLayout(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    const size_t count = attrs == nullptr ? 0 : attrs->GetAttrNum();
    // Both private attrs may be absent in an explicit default-only context.
    // Actual AscendC compilation may append further registry-private attrs.
    // Their tail must not shift the public/SDK/private prefix used here.
    if (count == ATTR_FIXED_SHIFT || count >= RUNTIME_ATTR_COUNT) {
        return true;
    }
    OP_LOGE(nodeName,
            "fused_conv2d: invalid static RuntimeAttrs layout (%zu attrs): expected "
            "%zu public + 1 compiler-injected ascendc_op_para_size, optionally followed "
            "by both private shift attrs (%zu or at least %zu total). The compiler slot is not "
            "a public operator parameter",
            count, static_cast<size_t>(PUBLIC_ATTR_COUNT), static_cast<size_t>(ATTR_FIXED_SHIFT),
            static_cast<size_t>(RUNTIME_ATTR_COUNT));
    return false;
}

// 读一个「每层一个」的 ListInt 属性（private fixed_shift / public relu）。
// 不给就全取缺省；**给了就必须正好 NUM_CONVS 个**。
//
// 为什么不像 ReadPads 那样容忍短列表：pads 的短形式（长度 2）有明确语义
// —— H 和 W 同值；而这两个属性的短列表没有任何合理解释，静默补缺省会让调用方
// 给的那个值被悄悄丢掉。两边的后果都是「不报错、只是数值不对」：
// fixed_shift 写错一个值会让累加器溢出、结果的符号退化成掷硬币（这个算子踩过
// 一次）；relu 多做一次也只是把负数钳成 0。所以这里宁可拒。
inline bool ReadPerConvInts(const gert::RuntimeAttrs* attrs, size_t idx, const char* name,
                            int64_t dflt, const char* nodeName, int64_t out[NUM_CONVS])
{
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = dflt;
    }
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return true; // 整个属性没给 -> 全缺省
    }
    // GetListInt 返回 TypedContinuousVector<int64_t>*，不是 ContinuousVector* ——
    // 后者是它的**私有基类**，写成基类指针编不过（inaccessible base）。
    const auto* v = attrs->GetListInt(idx);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName,
                "fused_conv2d: 属性 %s 给了就必须正好 %zu 个（每层一个），实际 %zu 个。"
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

// 读一个「每层一个」的 ListBool 属性（bias_mask）。
//
// **ListBool 不能用 GetListBool 读 —— gert::RuntimeAttrs 没有那个方法。**
// 走的是通用指针 + 手工转换，房间里两个算子都这么干：
//   norm/batch_norm_grad/op_host/batch_norm_grad_tiling_infer_base.cpp:362
//   norm/layer_norm_grad_v3/op_host/layer_norm_grad_v3_tiling_base.cpp:185
// （上一版把 bias_mask 写成 Int 位掩码，就是因为误判了「tiling 读不到 ListBool」
// —— 只查了有没有 GetListBool 这个方法名，没查有没有别的路。）
//
// bias_mask 是 REQUIRED，所以「整个属性没给」是错误而不是取缺省；长度也必须
// 正好等于层数 —— 短列表补缺省会让调用方给的值被悄悄丢掉，而 bias 多加一次
// 不报任何错，只是数值不对。
inline bool ReadPerConvBools(const gert::RuntimeAttrs* attrs, size_t idx, const char* name,
                             const char* nodeName, bool out[NUM_CONVS])
{
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = false;
    }
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        OP_LOGE(nodeName, "fused_conv2d: 属性 %s 是必填的，节点上没有", name);
        return false;
    }
    const auto* v = attrs->GetAttrPointer<gert::ContinuousVector>(idx);
    if (v == nullptr) {
        OP_LOGE(nodeName, "fused_conv2d: 属性 %s 必须是 ListBool（每层一个布尔）", name);
        return false;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName,
                "fused_conv2d: 属性 %s 必须正好 %zu 个（每层一个），实际 %zu 个。"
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

// 从 ExtendConv2d 继承的那七个属性：**声明了，但先不支持。**
//
// 逐个拒非缺省值并给明确报错，**不是静默忽略** —— 忽略会让调用方以为自己开了
// 空洞卷积 / 分组卷积，而算子按 1 算，板上只表现为数值不对。
//
// 先例就是 ExtendConv2d 自己：它的 enable_hf32 / enable_relu0 / enable_relu1 /
// dual_output 文档上都写着「Must be false」，拦在一个三行的
// CheckExtendConv2DUnsupportCase 里（conv_forward_infershape.cpp:1095-1099）。
// 查过了：这种「保留属性」的成本就是一个 guard 函数 + 一个下标常量，**不会**
// 串进 tiling 的其它地方。
inline bool CheckReservedAttrs(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    if (attrs == nullptr) {
        return true;
    }
    // dilations：ExtendConv2d 的缺省是 [1,1,1,1]（四维，含 N 和 C）。只要有任何
    // 一项不是 1 就是真的空洞卷积，本算子的 img2col 不支持。
    if (attrs->GetAttrNum() > ATTR_DILATIONS) {
        const auto* v = attrs->GetListInt(ATTR_DILATIONS);
        if (v != nullptr) {
            const int64_t* p = v->GetData();
            for (size_t i = 0; i < v->GetSize(); ++i) {
                if (p[i] != 1) {
                    OP_LOGE(nodeName,
                            "fused_conv2d: dilations 目前只支持全 1（给的第 %zu 项是 %ld）。"
                            "这个属性是照 ExtendConv2d 声明的，还没实现 —— 静默按 1 算会让"
                            "结果不对而不报错，所以这里直接拒",
                            i, static_cast<long>(p[i]));
                    return false;
                }
            }
        }
    }
    struct IntReq {
        size_t idx;
        const char* name;
        int64_t want;
    };
    static const IntReq kInts[] = {
        {ATTR_GROUPS, "groups", 1},
        {ATTR_OFFSET_X, "offset_x", 0},
    };
    for (const IntReq& r : kInts) {
        if (attrs->GetAttrNum() <= r.idx) {
            continue;
        }
        const int64_t* p = attrs->GetInt(r.idx);
        if (p != nullptr && *p != r.want) {
            OP_LOGE(nodeName,
                    "fused_conv2d: %s 目前只支持 %ld（给的是 %ld）。这个属性是照 "
                    "ExtendConv2d 声明的，还没实现",
                    r.name, static_cast<long>(r.want), static_cast<long>(*p));
            return false;
        }
    }
    struct StrReq {
        size_t idx;
        const char* name;
        const char* want;
    };
    static const StrReq kStrs[] = {
        {ATTR_DATA_FORMAT, "data_format", "NCHW"},
        {ATTR_ROUND_MODE, "round_mode", "rint"},
        {ATTR_PAD_MODE, "pad_mode", "SPECIFIC"},
    };
    for (const StrReq& r : kStrs) {
        if (attrs->GetAttrNum() <= r.idx) {
            continue;
        }
        const char* p = attrs->GetStr(r.idx);
        if (p != nullptr && std::string(p) != std::string(r.want)) {
            OP_LOGE(nodeName,
                    "fused_conv2d: %s 目前只支持 \"%s\"（给的是 \"%s\"）。这个属性是照 "
                    "ExtendConv2d 声明的，还没实现",
                    r.name, r.want, p);
            return false;
        }
    }
    if (attrs->GetAttrNum() > ATTR_ENABLE_HF32) {
        const bool* p = attrs->GetBool(ATTR_ENABLE_HF32);
        if (p != nullptr && *p) {
            OP_LOGE(nodeName,
                    "fused_conv2d: enable_hf32 目前只支持 false。本算子没有 fp32 通路；"
                    "顺带 CANN 自己给 ExtendConv2D 读这个属性的那条路是坏的"
                    "（下标表错位，conv2d_v2_base_tiling.cpp:377），不要照抄");
            return false;
        }
    }
    return true;
}

int64_t DimOr(const gert::StorageShape* s, size_t i)
{
    return i < s->GetStorageShape().GetDimNum() ? s->GetStorageShape().GetDim(i) : -1;
}
size_t NDims(const gert::StorageShape* s) { return s->GetStorageShape().GetDimNum(); }

// pads 接受两种长度：
//   2 -> [p1, p2]                        两个卷积各一个值，H 和 W 同值
//   4 -> [padH1, padW1, padH2, padW2]    H 和 W 分开给
// 非方核（1x3、3x1、1x7……）必须用长度 4 的那种：1x3 要 padH = 0、padW = 1，
// 一个标量表达不了。长度 2 保留是为了让老调用方不用改。
bool ReadPads(const gert::RuntimeAttrs* attrs, const char* nodeName,
              int& ph1, int& pw1, int& ph2, int& pw2)
{
    ph1 = 0; pw1 = 0; ph2 = 0; pw2 = 0;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_PADS) {
        return true;
    }
    // GetListInt 返回的是 TypedContinuousVector<int64_t>*，不是 ContinuousVector* ——
    // 后者是它的**私有基类**，写成基类指针编不过（inaccessible base）。
    const auto* v = attrs->GetListInt(ATTR_PADS);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != 2 && v->GetSize() != 4) {
        OP_LOGE(nodeName, "fused_conv2d: pads 必须为长度 2 或 4 的列表，实际 %zu 项",
                static_cast<size_t>(v->GetSize()));
        return false;
    }
    const int64_t* q = v->GetData();
    for (size_t i = 0; i < v->GetSize(); ++i) {
        if (q[i] < 0 || q[i] > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_conv2d: pads[%zu]=%ld 必须为可表示的非负整数", i, q[i]);
            return false;
        }
    }
    if (v->GetSize() == 4) {
        ph1 = static_cast<int>(q[0]);
        pw1 = static_cast<int>(q[1]);
        ph2 = static_cast<int>(q[2]);
        pw2 = static_cast<int>(q[3]);
    } else {
        ph1 = pw1 = static_cast<int>(q[0]);
        ph2 = pw2 = static_cast<int>(q[1]);
    }
    return true;
}

// Origin shape carries the logical [Cout, Cin, Kh, Kw] information even when
// storage is FRACTAL_Z. The storage shape cannot recover Kh/Kw or unpadded Cout.
struct LogicalFilter {
    int64_t cout = 0;
    int64_t ci = 0;
    int64_t kh = 0;
    int64_t kw = 0;
};

bool ReadLogicalFilter(const gert::Shape* shape, const gert::CompileTimeTensorDesc* desc,
                       const char* nodeName, size_t layer, LogicalFilter& out)
{
    if (shape == nullptr || desc == nullptr || shape->GetDimNum() != 4) {
        OP_LOGE(nodeName, "fused_conv2d: filter%zu requires a four-dimensional logical origin shape", layer);
        return false;
    }
    size_t n = 0, c = 1, h = 2, w = 3;
    switch (static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetOriginFormat()))) {
        case ge::FORMAT_NCHW: break;
        case ge::FORMAT_NHWC: c = 3; h = 1; w = 2; break;
        case ge::FORMAT_HWCN: n = 3; c = 2; h = 0; w = 1; break;
        default:
            OP_LOGE(nodeName, "fused_conv2d: filter%zu origin format must be NCHW, NHWC or HWCN, got %d",
                    layer, static_cast<int>(desc->GetOriginFormat()));
            return false;
    }
    out = {shape->GetDim(n), shape->GetDim(c), shape->GetDim(h), shape->GetDim(w)};
    for (int64_t d : {out.cout, out.ci, out.kh, out.kw}) {
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_conv2d: filter%zu requires positive static logical dimensions in int range", layer);
            return false;
        }
    }
    return true;
}

// strides 省略时两层均为 1；显式列表必须正好两项，且步长为可表示的正整数。
bool ReadStrides(const gert::RuntimeAttrs* attrs, const char* nodeName, int& o0, int& o1)
{
    o0 = 1;
    o1 = 1;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_STRIDES) {
        return true;
    }
    const auto* v = attrs->GetListInt(ATTR_STRIDES);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName, "fused_conv2d: strides 必须正好 %zu 项（每层一个），实际 %zu 项",
                NUM_CONVS, static_cast<size_t>(v->GetSize()));
        return false;
    }
    const int64_t* p = v->GetData();
    for (size_t i = 0; i < NUM_CONVS; ++i) {
        if (p[i] <= 0 || p[i] > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_conv2d: strides[%zu]=%ld 必须为可表示的正整数", i, p[i]);
            return false;
        }
    }
    o0 = static_cast<int>(p[0]);
    o1 = static_cast<int>(p[1]);
    return true;
}
// Geometry uses int arithmetic. Reject an unrepresentable padded extent before
// its multiplication/addition reaches the shared host/kernel geometry code.
bool CheckedConvExtent(int64_t input, int kernel, int stride, int pad,
                       const char* nodeName, int64_t& output)
{
    const int64_t padded = input + 2LL * pad;
    if (input <= 0 || kernel <= 0 || stride <= 0 || pad < 0 ||
        padded < kernel || padded > std::numeric_limits<int>::max()) {
        OP_LOGE(nodeName, "fused_conv2d: padded convolution extent must contain its kernel and fit int");
        return false;
    }
    output = (padded - kernel) / stride + 1;
    return output > 0 && output <= std::numeric_limits<int>::max();
}

} // namespace

namespace optiling {

static ge::graphStatus TilingForFusedConv2d(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // MC62 / 5102 ONLY, checked at runtime.
    // kernel 是照着 dav-510r2 写的，它的头在别的 __NPU_ARCH__ 上直接 #error，
    // fused_conv2d_def.cpp 也只注册了 "mc62" 一个配置。这里是同一句话的运行期
    // 那一半 —— 万一图跑到别的部件上，在这里拒掉，而不是为一个不存在的二进制
    // 发一次 launch。
    if (platform.GetCurNpuArch() != NpuArch::DAV_5102) {
        return ge::GRAPH_FAILED;
    }

    uint32_t aicNum = platform.GetCoreNumAic();
    if (aicNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 通路由 x/filter/y dtype 与两张可选 scale 表共同决定。A16W8 的 x C0=16，
    // filter/mid C0=32，因此几何必须分别携带各类张量的元素宽度。
    // IR 序号在文件作用域（IR_X / IR_FILTERS / IR_BIAS / IR_SCALE）。
    // 本算子固定融两层，所以 filters 的实例数必须正好是 NUM_CONVS。多了少了都当
    // 非法形状拒掉 —— 否则 GetDynamicInputShape(IR_FILTERS, 1) 返回 nullptr，
    // 错误会漂到更远的地方。
    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    if (filtersInfo == nullptr || filtersInfo->GetInstanceNum() != NUM_CONVS) {
        OP_LOGE(context->GetNodeName(),
                "fused_conv2d: filters 这个 DYNAMIC list 必须正好 2 个实例（conv1/conv2），实际 %zu",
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

    // ---- 四条通路的合法组合。**通路由 dtype 组合判定**，y 的 dtype 由 dtype 属性说 --
    //   x fp16  / filter fp16 / y fp16   出口 DEQF16（定标走 fixed_shift，不读 scale）
    //   x int8  / filter int8 / y int8   两层都 VREQ8（scale[0] / scale[1]）
    //   x int8  / filter int8 / y fp16   conv1 VREQ8、conv2 VDEQF16（scale[0] / scale[1]）
    //   x fp16  / filter int8 / y fp16   A16W8：int8 mid / fp16 y，同上两张表
    //
    // 注意**不能**再按「哪几张表传了」判通路：四个 list 恒长，输入侧第 2、3 行
    // 完全同形。所以判据是 dtype 组合（四条两两可分），而「哪几张表会被读」是
    // 由通路反推出来的结论，不是判据。
    // 别的组合当场拒 —— 悄悄接受一个服务不了的组合，产出的是错数。
    const auto* yDesc = context->GetOutputDesc(0);
    if (yDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType yDtype = yDesc->GetDataType();

    // 输入顺序钉死（fused_conv2d_def.cpp）：
    //   0 x, 1 filters(DYNAMIC), 2 bias(DYNAMIC), 3 scale(DYNAMIC),
    //   4 relu_weight(DYNAMIC)  ->  y
    //
    // **必须用 GetRequiredInputShape，不能用 GetInputShape。** 两者的下标语义不同：
    //   GetInputShape(i)          i 是**实际传进来的**输入的序号
    //   GetRequiredInputShape(i)  i 是 **IR 原型里的**序号
    //   GetOptionalInputShape(i)  同上，没实例化时返回 nullptr
    // （exe_graph/runtime/tiling_context.h:63 / 108 / 119）
    // bias1 不传时，摊平后的序号会整体前移 —— 用 GetInputShape(i) 会读到别人的
    // 槽位甚至越界，而 fp16 通路正好是不带 bias 的那条。
    //   GetDynamicInputShape(ir, rel)  ir 是 IR 序号，rel 是 list 内的实例号
    // （tiling_context.h:135；它和 GetRequiredInput*/GetOptionalInput* 是同一族，
    //  后两者就是 rel 固定为 0 的特例，见 extended_kernel_context.h:37/45/54）
    const gert::StorageShape* xShape = context->GetRequiredInputShape(IR_X);
    const gert::StorageShape* f1Shape = context->GetDynamicInputShape(IR_FILTERS, 0);
    const gert::StorageShape* f2Shape = context->GetDynamicInputShape(IR_FILTERS, 1);
    // ---- 四个 list 的实例数都必须是 NUM_CONVS -------------------------------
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

    // ---- 通路由 **dtype 组合**决定，不再由「传了哪几张表」决定 -----------------
    // 四条通路仅靠 (x, filter, y) 的 dtype 就两两可分 —— binary.json 的 4 条
    // op_list 正是这么分的。恒长之后「传了哪几张表」不携带任何信息（恒为全传），
    // 所以它从**判据**变成了**结论**。
    //
    // 这一步顺带把一个脆弱的旧设计拆掉了：原来 y 的 dtype 和通路都靠
    // 「dequant_scale2 传没传」推断（那时注释里自己就在警告下标容易弄错）。现在 y 的
    // dtype 由 dtype 属性显式声明（InferDataType 读它），通路由 dtype 组合
    // 判定，两件事都不再依赖「某个可选输入在不在」。
    const bool allFp16 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_FLOAT16 &&
                         f2Dtype == ge::DT_FLOAT16 && yDtype == ge::DT_FLOAT16;
    const bool allInt8 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 &&
                         f2Dtype == ge::DT_INT8 && yDtype == ge::DT_INT8;
    const bool s8f16 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 &&
                       f2Dtype == ge::DT_INT8 && yDtype == ge::DT_FLOAT16;
    const bool a16w8 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_INT8 &&
                       f2Dtype == ge::DT_INT8 && yDtype == ge::DT_FLOAT16;
    if (!allFp16 && !allInt8 && !s8f16 && !a16w8) {
        OP_LOGE(context->GetNodeName(),
            "fused_conv2d: unsupported dtype combination x=%d filter1=%d filter2=%d y=%d。"
            "合法的四条是 fp16/fp16->fp16、int8/int8->int8、int8/int8->fp16、fp16/int8->fp16"
            "（y 的 dtype 由 dtype 属性决定）",
            static_cast<int>(xDtype), static_cast<int>(f1Dtype), static_cast<int>(f2Dtype),
            static_cast<int>(yDtype));
        return ge::GRAPH_FAILED;
    }
    // 这条通路实际会读哪几张定标表 —— 现在是算出来的。
    const bool hasQuantScale1 = !allFp16;        // 每个 int8 mid 都要 conv1 的 VREQ8 表
    const bool hasQuantScale2 = allInt8;         // 只有 int8 出口要 conv2 的 VREQ8 表
    const bool hasDeqScale2 = s8f16 || a16w8;    // fp16 出口要 conv2 的 VDEQF16 表

    // ---- bias：instance i 属于 conv_{i+1}，bias_mask 的 entry i 说它是不是真的 --
    // bias_mask 是 ListBool（每层一个布尔），不再是 Int 位掩码 —— 所以也不再需要
    // 「超出层数的位」那种范围检查：长度校验在 ReadPerConvBools 里，多一个少一个
    // 都当场拒。
    const auto* biasAttrsEarly = context->GetAttrs();
    bool biasFlags[NUM_CONVS];
    if (!ReadPerConvBools(biasAttrsEarly, ATTR_BIAS_MASK, "bias_mask", context->GetNodeName(),
                          biasFlags)) {
        return ge::GRAPH_FAILED;
    }
    const bool hasBias1 = biasFlags[0];
    const bool hasBias2 = biasFlags[1];

    // ---- 取形状。**没被选中/不会被读的那些置 nullptr** ------------------------
    // 恒长意味着图里一定有 NUM_CONVS 个 bias 实例和 NUM_CONVS 个 scale 实例，
    // 但没被 bias_mask 选中的 bias、以及这条通路不读的那张定标表，都是调用方
    // 随便给的占位张量。置 nullptr 之后，下面那套形状校验就只校验**真正会被读**
    // 的那些 —— 否则全 fp16 通路那两个占位张量的形状会被当成真表来校验。
    const gert::StorageShape* b1Shape = hasBias1 ? context->GetDynamicInputShape(IR_BIAS, 0) : nullptr;
    const gert::StorageShape* b2Shape = hasBias2 ? context->GetDynamicInputShape(IR_BIAS, 1) : nullptr;
    // scale 的 instance 0 恒是 conv1 的表、instance 1 恒是 conv2 的表。conv2 那张
    // 落到 q2（重量化）还是 dq2（反量化）由出口 dtype 决定 —— 这正是三张表能合并
    // 成一个 list 而无损的原因。
    const gert::StorageShape* q1Shape =
        hasQuantScale1 ? context->GetDynamicInputShape(IR_SCALE, 0) : nullptr;
    const gert::StorageShape* q2Shape =
        hasQuantScale2 ? context->GetDynamicInputShape(IR_SCALE, 1) : nullptr;
    const gert::StorageShape* dq2Shape =
        hasDeqScale2 ? context->GetDynamicInputShape(IR_SCALE, 1) : nullptr;
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType wantBias = allFp16 ? ge::DT_FLOAT16 : ge::DT_INT32;
    const auto* b1Desc = hasBias1 ? context->GetDynamicInputDesc(IR_BIAS, 0) : nullptr;
    const auto* b2Desc = hasBias2 ? context->GetDynamicInputDesc(IR_BIAS, 1) : nullptr;
    if ((b1Desc != nullptr && b1Desc->GetDataType() != wantBias) ||
        (b2Desc != nullptr && b2Desc->GetDataType() != wantBias)) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: bias dtype must be %d for this path",
                static_cast<int>(wantBias));
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    // 属性对象本身必须在，但**不能**要求「至少 N 个」—— 属性全是 OPTIONAL，一个
    // 都不传是合法的：int8 通路不用 fixed_shift，fp16 通路不用 scale 张量。
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!RequiredAttrsPresent(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }
    // 从 ExtendConv2d 继承、但还没实现的那七个：给了非缺省值就拒。
    if (!CheckReservedAttrs(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckPrivateAttrsLayout(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }
    // fixed_shift is private: the upstream parser/fusion supplies each layer value.
    // Its registered default is the vendor working point 42, not a shape-derived shift.
    // 给了就必须在范围内 —— 越界拒绝，不夹紧：夹紧只会让结果差一个 2 的幂而不
    // 报错，照 CANN conv2d_v2 的 CheckFixedShiftValueLegal 同样处理。
    int64_t fixedShift[NUM_CONVS];
    if (!ReadPerConvInts(attrs, ATTR_FIXED_SHIFT, FIXED_SHIFT_ATTR, DEFAULT_FIXED_SHIFT,
                         context->GetNodeName(), fixedShift)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t fs1v = fixedShift[0];
    const int64_t fs2v = fixedShift[1];
    const int64_t* a16w8p = attrs->GetAttrNum() > ATTR_A16W8_SHIFT ? attrs->GetInt(ATTR_A16W8_SHIFT) : nullptr;
    const int64_t a16w8Shift = (a16w8p == nullptr) ? DEFAULT_A16W8_SHIFT : *a16w8p;
    const int64_t useFs1 = a16w8 ? a16w8Shift : fs1v;
    const int64_t fs1Limit = a16w8 ? 29 : S::FIX_SHIFT_LEN_A16W16;
    if (useFs1 < 0 || useFs1 > fs1Limit || fs2v < 0 || fs2v > S::FIX_SHIFT_LEN_A16W16) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: fixed_shift 越界（%ld / %ld），合法区间是 [0, %d]",
                static_cast<long>(useFs1), static_cast<long>(fs2v), static_cast<int>(fs1Limit));
        return ge::GRAPH_FAILED;
    }
    // relu 每层一个，**值是硬件的 ReluMode 枚举**（见文件头的常量定义）：
    //   0 = NO_RELU  1 = NORMAL_RELU  2 = SCALAR_RELU  3 = VECTOR_RELU
    // 缺省 {1, 1} = 两层都做普通 relu，和上一版行为完全一致。
    //
    // 为什么是模式而不是开关：斜率表（relu_weight）进了原型之后，「这层有没有
    // 斜率、是标量还是逐通道」得有地方说。ExtendConv2d 靠「enable_relu 布尔 +
    // 斜率张量在不在 + 斜率长度」三者合起来编码
    // （conv2d_v2_base_tiling_check_attrs.cpp:382-404），但我们的 relu_weight 是
    // 恒长 DYNAMIC list，**表达不了「不在」**，所以那套编码在这里不成立。
    // 让这个属性直接带模式，一个属性说完、和硬件枚举逐值对应，也不会出现
    // 「relu=false 而 relu_weight_mask=true」那种自相矛盾的状态。
    //
    // **2/3 今天一律拒**：斜率还没在 kernel 里落地。静默降级成普通 relu 会让
    // 调用方以为自己开了 leaky relu，而算子按斜率 0 算 —— 不报错、只是数值不对。
    int64_t reluModes[NUM_CONVS];
    if (!ReadPerConvInts(attrs, ATTR_RELU, "relu", RELU_NORMAL, context->GetNodeName(), reluModes)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        if (reluModes[c] == RELU_SCALAR || reluModes[c] == RELU_VECTOR) {
            OP_LOGE(context->GetNodeName(),
                    "fused_conv2d: relu[%zu] = %ld（%s）目前不支持。斜率表 relu_weight 这个"
                    "输入已经在原型里声明了，但 kernel 侧还没落地 —— 硬件是支持的"
                    "（dav_m510 的 preReluMode，而且全仓只有 MC62 支持），落地时还要处理"
                    "reluEn 必须同时置 false、以及 VECTOR_RELU 会强制 fixpipe 的 n 方向"
                    "切分这两件事。合法值目前是 0（关）和 1（普通 relu）",
                    c, static_cast<long>(reluModes[c]),
                    reluModes[c] == RELU_SCALAR ? "SCALAR_RELU" : "VECTOR_RELU");
            return ge::GRAPH_FAILED;
        }
        if (reluModes[c] != RELU_NO && reluModes[c] != RELU_NORMAL) {
            OP_LOGE(context->GetNodeName(),
                    "fused_conv2d: relu[%zu] = %ld 不是合法的 ReluMode。合法值是 "
                    "0=NO_RELU 1=NORMAL_RELU 2=SCALAR_RELU 3=VECTOR_RELU，其中 2/3 "
                    "目前还不支持",
                    c, static_cast<long>(reluModes[c]));
            return ge::GRAPH_FAILED;
        }
    }
    // 下发给 kernel 的仍然是**布尔**（tilingData.relu1/relu2），不是模式 ——
    // 因为能走到这里的取值只有 0 和 1，两者等价，而 kernel 现在就是按
    // 「非 0 = 做 relu」用的。
    //
    // **真要落地斜率时这里要改**：把模式整个传下去（tilingData 的字段也要跟着
    // 改语义或改名），同时 kernel 侧 reluEn 必须置 false、改用 preReluMode ——
    // dav_m510:620-623 断言 !(params.reluEn == true)，而它的报错文案写反了。
    const bool relu1 = reluModes[0] != RELU_NO;
    const bool relu2 = reluModes[1] != RELU_NO;
    // Kernel dimensions and unpadded channels come from logical filter metadata.
    LogicalFilter filter1, filter2;
    if (!ReadLogicalFilter(&f1Shape->GetOriginShape(), f1Desc, context->GetNodeName(), 1, filter1) ||
        !ReadLogicalFilter(&f2Shape->GetOriginShape(), f2Desc, context->GetNodeName(), 2, filter2)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GetPrimaryFormat(xDesc->GetStorageFormat()) != ge::FORMAT_NCHW || ge::GetPrimaryFormat(yDesc->GetStorageFormat()) != ge::FORMAT_NCHW ||
        ge::GetPrimaryFormat(f1Desc->GetStorageFormat()) != ge::FORMAT_FRACTAL_Z ||
        ge::GetPrimaryFormat(f2Desc->GetStorageFormat()) != ge::FORMAT_FRACTAL_Z) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: storage formats must be NCHW/FRACTAL_Z/FRACTAL_Z/NCHW");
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

    // ---- 从 x 和两个 filter 的 shape 把 Params 拼出来 -----------------------
    if (NDims(xShape) != 4 || NDims(f1Shape) != 4 || NDims(f2Shape) != 4 || NDims(yShape) != 4) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: x / filter1 / filter2 / y 都必须是 4 维");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        const int64_t d = DimOr(xShape, i);
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(context->GetNodeName(), "fused_conv2d: x requires positive static dimensions in int range");
            return ge::GRAPH_FAILED;
        }
    }
    const int weightElemBytes = (f1Dtype == ge::DT_FLOAT16) ? 2 : 1;
    const int64_t c0 = 32 / weightElemBytes;
    const int64_t cout1 = filter1.cout;
    const int64_t cout2 = filter2.cout;
    if (filter1.ci != DimOr(xShape, 1) || filter2.ci != cout1) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: filter logical Cin must match x channels and preceding Cout");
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

    // L1 装不装得下，在这里问平台，不要假定。这个算子把 fm / mid / w1 / w2 / bias
    // 全常驻 L1，band 高度就是按这个预算选的。以前不校验，结果是按 1 MB 排的几何
    // 在只给 512 KB 的环境下，第一条越界的 GM->L1 直接报 MTE 指令异常（error 179），
    // 8 个核整齐挂掉，什么有用信息都没有。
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
            "fused_conv2d[%s]: 这个形状服务不了 —— %s。"
            "x=[%d,%d,%d,%d] cout1=%d cout2=%d k=%dx%d/%dx%d stride=%d/%d pad=%d,%d/%d,%d elemBytes=%d，"
            "L1 预算 %d 字节。"
            "这个算子要求 conv1 的一个 band 连同两套权重全部装进 L1（中间结果不落 GM）。",
            FC2D_GEOM_REV, S::RejectText(rc), p.n, p.ci, p.hi, p.wi, p.cout1, p.cout2, p.kh1, p.kw1,
            S::Kh2(p), S::Kw2(p),
            p.stride1, p.stride2,
            p.padH1, p.padW1, p.padH2, p.padW2, p.elemBytes, l1Budget);
        return ge::GRAPH_FAILED;
    }

    // ---- 逐维校验。拒绝要吵，别沉默 ----------------------------------------
    // 一个融合算子如果默默接受了它服务不了的 shape，产出的是错数，比不跑严重得多。
    // 两张 bias 表的长度也在这里查：表短了是唯一不会自行暴露的 shape 错误，
    // 因为 kernel 无论如何都搬固定的字节数。
    const bool ok =
        p.n >= 1 && p.ci >= 1 && p.hi >= 1 && p.wi >= 1 &&
        DimOr(f1Shape, 0) == g.fz1K && DimOr(f1Shape, 1) == g.fz1N && DimOr(f1Shape, 2) == 16 &&
        DimOr(f1Shape, 3) == c0 &&
        cout2 >= 1 && DimOr(f2Shape, 0) == g.fz2K && DimOr(f2Shape, 1) == g.fz2N &&
        DimOr(f2Shape, 2) == 16 &&
        DimOr(f2Shape, 3) == c0 &&
        (!hasBias1 || DimOr(b1Shape, 0) == p.cout1) && (!hasBias2 || DimOr(b2Shape, 0) == p.cout2) &&
        (!hasDeqScale2 || DimOr(dq2Shape, 0) == p.cout2) &&
        (!hasQuantScale1 || DimOr(q1Shape, 0) == p.cout1) &&
        (!hasQuantScale2 || DimOr(q2Shape, 0) == p.cout2) &&
        DimOr(yShape, 0) == p.n && DimOr(yShape, 1) == p.cout2 && DimOr(yShape, 2) == g.ho2 &&
        DimOr(yShape, 3) == g.wo2;
    if (!ok) {
        OP_LOGE(context->GetNodeName(),
            "fused_conv2d: shape 对不上。期望 filter1=[%d,%d,16,%ld] filter2=[%d,%d,16,%ld] "
            "bias1=[%d] bias2=[%d] y=[%d,%d,%d,%d]；实际 filter1=[%ld,%ld,%ld,%ld] filter2=[%ld,%ld,%ld,%ld] "
            "y=[%ld,%ld,%ld,%ld]",
            g.fz1K, g.fz1N, static_cast<long>(c0), g.fz2K, g.fz2N, static_cast<long>(c0), p.cout1, p.cout2,
            p.n, p.cout2, g.ho2, g.wo2,
            static_cast<long>(DimOr(f1Shape, 0)), static_cast<long>(DimOr(f1Shape, 1)),
            static_cast<long>(DimOr(f1Shape, 2)), static_cast<long>(DimOr(f1Shape, 3)),
            static_cast<long>(DimOr(f2Shape, 0)), static_cast<long>(DimOr(f2Shape, 1)),
            static_cast<long>(DimOr(f2Shape, 2)), static_cast<long>(DimOr(f2Shape, 3)),
            static_cast<long>(DimOr(yShape, 0)), static_cast<long>(DimOr(yShape, 1)),
            static_cast<long>(DimOr(yShape, 2)), static_cast<long>(DimOr(yShape, 3)));
        return ge::GRAPH_FAILED;
    }

    // 一个 chunk 是不可再分的工作单元；每核发 ceil(chunkTotal/blockDim) 个，
    // 正是 kernel 的 chunkStartIdx/chunkEndIdx 假定的分法。
    const uint32_t total = static_cast<uint32_t>(g.chunkTotal);
    uint32_t blockDim = aicNum < total ? aicNum : total;
    uint32_t chunksPerCore = (total + blockDim - 1) / blockDim;
    // 把 ceil() 之后无事可做的核裁掉。
    blockDim = (total + chunksPerCore - 1) / chunksPerCore;

    // ---- 下发**算好的几何**，不是算几何的原料 -------------------------------
    // kernel 侧不再调 DeriveWithHb()：那一趟有两轮 PickTileK、两轮 PickL0bChunks、
    // 一遍逐 band 校验，五百多个整数除法，上板量出来 scalar 从 3.8us 涨到 18.9us。
    // 这些数对一次 launch 而言全是常量，算一次就够，算的地方就是这里。
    //
    // 「host 和 device 只有一份几何」这条纪律没有松：算它的仍然只有 DeriveWithHb()
    // 这一处，kernel 现在连重算的机会都没有。
    S::FlatGeom flat;
    S::Flatten(g, static_cast<int>(chunksPerCore), flat);

    FusedConv2dTilingData tilingData;
    // 逐字段抄。清单在共用头的 FC2D_FLAT_FIELDS 里，漏一个字段编不过。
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
        "fused_conv2d tiling[%s]: hb=%d nchunk=%d wseg=%d nwseg=%d chunkTotal=%u blockDim=%u/%u | "
        "mid %d 行 x %d 列, staging %d 行 x %d 列 | tileK %d/%d, M 子块上限 %d/%d 个位置, "
        "L0B 折 %d/%d 段, 权重摆法 %d/%d | L0C 槽跨距 %d | L1 %d/%d 字节",
        FC2D_GEOM_REV, g.hb, g.nchunk, g.wseg, g.nwseg, total, blockDim, aicNum, g.midRows, g.wSubMax,
        g.xRows, g.wInMax, g.tileK1, g.tileK2, g.mMax1, g.mMax2, g.l0bChunks1, g.l0bChunks2,
        g.w1Stage, g.w2Stage, g.l0cStride, g.l1Used, l1Budget);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(16 * 1024 * 1024); // system workspace only

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForFusedConv2d(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedConv2d).Tiling(TilingForFusedConv2d).TilingParse<int>(TilingPrepareForFusedConv2d);
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForFusedConv2d(gert::InferShapeContext* context)
{
    // 同样的下标语义问题，见上面 TilingForFusedConv2d 里那段注释。
    // filters 是 DYNAMIC list，conv2 的核是它的 instance 1（infer_shape_context.h:76）。
    // IR 序号在文件作用域。
    // 实例数先拿出来：它既是校验对象，也是失败时最该打出来的那个数。
    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    const size_t filtersNum = (filtersInfo == nullptr) ? 0U : filtersInfo->GetInstanceNum();
    const gert::Shape* xShape = context->GetRequiredInputShape(IR_X);
    const gert::Shape* f1Shape = context->GetDynamicInputShape(IR_FILTERS, 0);
    const gert::Shape* f2Shape = context->GetDynamicInputShape(IR_FILTERS, 1);
    gert::Shape* yShape = context->GetOutputShape(0);
    // **每条拒绝路径都要说清拒了什么。** 原来这里是两个裸的 return GRAPH_FAILED，
    // 外面只能看到 GE 的一句 ret[-1]，根本无法归因。
    if (filtersNum != 2U) {
        OP_LOGE(context->GetNodeName(),
                "infershape: filters 这个 DYNAMIC list 必须正好 2 个实例（conv1/conv2），实际 %zu",
                filtersNum);
        return ge::GRAPH_FAILED;
    }
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetNodeName(),
                "infershape: 取形状失败 x=%d filters0=%d filters1=%d y=%d（1=拿到了）",
                xShape != nullptr, f1Shape != nullptr, f2Shape != nullptr, yShape != nullptr);
        return ge::GRAPH_FAILED;
    }
    const auto* xDesc = context->GetRequiredInputDesc(IR_X);
    const auto* f1Desc = context->GetDynamicInputDesc(IR_FILTERS, 0);
    const auto* f2Desc = context->GetDynamicInputDesc(IR_FILTERS, 1);
    LogicalFilter filter1, filter2;
    if (xDesc == nullptr || ge::GetPrimaryFormat(xDesc->GetOriginFormat()) != ge::FORMAT_NCHW || xShape->GetDimNum() != 4 ||
        !ReadLogicalFilter(f1Shape, f1Desc, context->GetNodeName(), 1, filter1) ||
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
    if (kh1 <= 0 || kw1 <= 0 || kh2 <= 0 || kw2 <= 0 || stride1 <= 0 || stride2 <= 0 || padH1 < 0 ||
        padW1 < 0 || padH2 < 0 || padW2 < 0) {
        // 属性读出来是 0 通常意味着**属性根本没读到**（名字对不上、或者
        // GetAttrs() 返回空），而不是调用方真传了 0 —— 所以要把读到的值全打出来。
        OP_LOGE(context->GetNodeName(),
                "infershape: 属性非法 k1=%dx%d k2=%dx%d strides=%d/%d pads=%d,%d/%d,%d"
                "（全 0 一般是属性没读到，不是真传了 0；attrs=%d）",
                kh1, kw1, kh2, kw2, stride1, stride2, padH1, padW1, padH2, padW2,
                attrs != nullptr);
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
    OP_LOGD(context->GetNodeName(), "infershape: y = [%ld, %ld, %ld, %ld]（filters 实例数 %zu）",
            n, cout2, ho2, wo2, filtersNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForFusedConv2d(gert::InferDataTypeContext* context)
{
    // y 的 dtype 由 **dtype 属性**说（房间惯例的名字，上一版叫 out_dtype）。
    //
    // 以前是推断出来的：「x int8 且没传 dequant_scale2」-> int8 出，否则 fp16 出。
    // 三张定标表并进 scale list 之后那个判别**消失了** —— 下面两条通路的输入侧
    // 完全同形，没有任何可读的差别：
    //   x int8 + scale 2 个实例 -> y int8    （conv2 出口 VREQ8）
    //   x int8 + scale 2 个实例 -> y fp16    （conv2 出口 VDEQF16）
    // dtype 都是 uint64、实例数都是 2、形状也都是 [Cout1] 和 [Cout2]。
    // 所以改成显式声明，这也比原来结实：「输出 dtype 由某个输入传没传决定」本身
    // 很脆，原来那段注释自己就在警告下标容易弄错。
    auto attrs = context->GetAttrs();
    const int64_t outDt = ReadIntAttr(attrs, ATTR_DTYPE, static_cast<int64_t>(ge::DT_FLOAT16));
    if (outDt != static_cast<int64_t>(ge::DT_FLOAT16) && outDt != static_cast<int64_t>(ge::DT_INT8)) {
        OP_LOGE(context->GetNodeName(),
                "fused_conv2d: dtype 只支持 DT_FLOAT16(%d) 和 DT_INT8(%d)，实际 %lld",
                static_cast<int>(ge::DT_FLOAT16), static_cast<int>(ge::DT_INT8),
                static_cast<long long>(outDt));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, static_cast<ge::DataType>(outDt));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedConv2d)
    .InferShape(InferShapeForFusedConv2d)
    .InferDataType(InferDataTypeForFusedConv2d)
    // A16W16: acc_int32 = real_sum * 2^(58-S), one S per convolution.
    // Default 42 is the MC62 vendor working point. Upstream calibration must
    // account for partial sums; neither shapes nor dtypes determine this value.
    .PrivateAttr(FusedConv2dAttrs::FIXED_SHIFT_ATTR,
                 std::vector<int64_t>{FusedConv2dAttrs::DEFAULT_FIXED_SHIFT,
                                      FusedConv2dAttrs::DEFAULT_FIXED_SHIFT})
    // A16W8 conv1 uses a separate 29-bit scale, preserving its previous semantics.
    .PrivateAttr(FusedConv2dAttrs::A16W8_SHIFT_ATTR, FusedConv2dAttrs::DEFAULT_A16W8_SHIFT);
} // namespace ops
