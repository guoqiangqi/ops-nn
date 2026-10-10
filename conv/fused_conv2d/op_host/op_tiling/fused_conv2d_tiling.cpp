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

// 属性下标。**追加只能加在末尾** —— ACL 按属性值匹配 .om，中间插一个会让所有
// 现存的 .om 匹配不上，报出来是「算子没找到」（100024），极难定位。
constexpr size_t ATTR_FIXED_SHIFT1 = 0;
constexpr size_t ATTR_FIXED_SHIFT2 = 1;
constexpr size_t ATTR_RELU1 = 2;
constexpr size_t ATTR_RELU2 = 3;
constexpr size_t ATTR_KERNEL_SIZE = 4; // [kh, kw] 或 [kh1, kw1, kh2, kw2]
constexpr size_t ATTR_STRIDES = 5;     // [stride1, stride2]
constexpr size_t ATTR_PADS = 6;        // [p1,p2] 或 [padH1,padW1,padH2,padW2]
constexpr size_t ATTR_A16W8_SHIFT1 = 7;

constexpr int DEFAULT_FIXED_SHIFT = 42; // 厂商在 5102 上的工作点，见 def.cpp
constexpr int DEFAULT_A16W8_SHIFT = 29;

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
void ReadPads(const gert::RuntimeAttrs* attrs, int& ph1, int& pw1, int& ph2, int& pw2)
{
    ph1 = 1; pw1 = 1; ph2 = 1; pw2 = 1;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_PADS) {
        return;
    }
    // GetListInt 返回的是 TypedContinuousVector<int64_t>*，不是 ContinuousVector* ——
    // 后者是它的**私有基类**，写成基类指针编不过（inaccessible base）。
    const auto* v = attrs->GetListInt(ATTR_PADS);
    if (v == nullptr) {
        return;
    }
    const int64_t* q = v->GetData();
    if (v->GetSize() >= 4) {
        ph1 = static_cast<int>(q[0]);
        pw1 = static_cast<int>(q[1]);
        ph2 = static_cast<int>(q[2]);
        pw2 = static_cast<int>(q[3]);
    } else if (v->GetSize() >= 2) {
        ph1 = pw1 = static_cast<int>(q[0]);
        ph2 = pw2 = static_cast<int>(q[1]);
    }
}

// kernel_size 接受两种长度，和 pads 是同一条约定：
//   2 -> [kh, kw]                  两个卷积同一个 kernel 大小（老调用方）
//   4 -> [kh1, kw1, kh2, kw2]      两层分开给
// 长度 4 是为了 1x1 接 3x3 这一类组合。它对这个算子特别划算：conv1 的窗口只有
// 一行一列时 band 之间没有 halo，重复计算全部来自 conv2。
void ReadKernelSize(const gert::RuntimeAttrs* attrs, int& kh1, int& kw1, int& kh2, int& kw2)
{
    kh1 = 3; kw1 = 3; kh2 = 3; kw2 = 3;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_KERNEL_SIZE) {
        return;
    }
    const auto* v = attrs->GetListInt(ATTR_KERNEL_SIZE);
    if (v == nullptr) {
        return;
    }
    const int64_t* q = v->GetData();
    if (v->GetSize() >= 4) {
        kh1 = static_cast<int>(q[0]);
        kw1 = static_cast<int>(q[1]);
        kh2 = static_cast<int>(q[2]);
        kw2 = static_cast<int>(q[3]);
    } else if (v->GetSize() >= 2) {
        kh1 = kh2 = static_cast<int>(q[0]);
        kw1 = kw2 = static_cast<int>(q[1]);
    }
}

// 取一个长度为 2 的 ListInt 属性；没给或长度不对就用缺省。
void ListInt2(const gert::RuntimeAttrs* attrs, size_t idx, int d0, int d1, int& o0, int& o1)
{
    o0 = d0;
    o1 = d1;
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return;
    }
    const auto* v = attrs->GetListInt(idx);
    if (v == nullptr || v->GetSize() < 2) {
        return;
    }
    const int64_t* p = v->GetData();
    o0 = static_cast<int>(p[0]);
    o1 = static_cast<int>(p[1]);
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
    // IR 序号。filters 是一个 DYNAMIC list，占**一个** IR 位置、两个实例，
    // 所以它后面所有输入的 IR 序号都比旧版（x filter1 bias1 filter2 bias2 ...）小 1。
    constexpr size_t IR_X = 0;
    constexpr size_t IR_FILTERS = 1;   // DYNAMIC: 0 = conv1, 1 = conv2
    constexpr size_t IR_BIAS1 = 2;
    constexpr size_t IR_BIAS2 = 3;
    constexpr size_t IR_DEQUANT_SCALE2 = 4;
    constexpr size_t IR_QUANT_SCALE1 = 5;
    constexpr size_t IR_QUANT_SCALE2 = 6;
    // 本算子固定融两层，所以实例数必须正好是 2。多了少了都当非法形状拒掉 ——
    // 否则 GetDynamicInputShape(IR_FILTERS, 1) 返回 nullptr，错误会漂到更远的地方。
    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    if (filtersInfo == nullptr || filtersInfo->GetInstanceNum() != 2) {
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

    // ---- 四条通路的合法组合。y 的 dtype 由 dequant_scale2 传没传决定 ----------
    //   x fp16                        -> y fp16   出口 DEQF16（定标 fixed_shift）
    //   x int8，不带 dequant_scale2   -> y int8   出口 VREQ8（quant_scale2）
    //   x int8，带  dequant_scale2    -> y fp16   出口 VDEQF16（per-channel）
    //   x fp16 + filter int8，同时带 q1/dq2 -> int8 mid / fp16 y（A16W8）
    // 别的组合当场拒 —— 悄悄接受一个服务不了的组合，产出的是错数。
    const auto* yDesc = context->GetOutputDesc(0);
    if (yDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType yDtype = yDesc->GetDataType();

    // 输入顺序钉死（fused_conv2d_def.cpp）：
    //   0 x, 1 filters(DYNAMIC: 0=conv1 1=conv2), 2 bias1, 3 bias2,
    //   4 dequant_scale2, 5 quant_scale1, 6 quant_scale2  ->  y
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
    const gert::StorageShape* b1Shape = context->GetOptionalInputShape(IR_BIAS1);
    const gert::StorageShape* b2Shape = context->GetOptionalInputShape(IR_BIAS2);
    // 传了它就是「int8 进 / fp16 出」那条通路 —— 通路由输入的有无来选，不另加属性。
    const gert::StorageShape* dq2Shape = context->GetOptionalInputShape(IR_DEQUANT_SCALE2);
    // conv1 的逐通道 VREQ8 表；所有 int8 mid 路径都必须传入。
    const gert::StorageShape* q1Shape = context->GetOptionalInputShape(IR_QUANT_SCALE1);
    // int8 y 的逐通道 VREQ8 表；只在全 int8 路径存在。
    const gert::StorageShape* q2Shape = context->GetOptionalInputShape(IR_QUANT_SCALE2);
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const bool hasBias1 = (b1Shape != nullptr);
    const bool hasBias2 = (b2Shape != nullptr);
    const bool hasDeqScale2 = (dq2Shape != nullptr);
    const bool hasQuantScale1 = (q1Shape != nullptr);
    const bool hasQuantScale2 = (q2Shape != nullptr);

    const bool allFp16 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_FLOAT16 &&
                         f2Dtype == ge::DT_FLOAT16 && yDtype == ge::DT_FLOAT16 &&
                         !hasQuantScale1 && !hasQuantScale2 && !hasDeqScale2;
    const bool allInt8 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 &&
                         f2Dtype == ge::DT_INT8 && yDtype == ge::DT_INT8 &&
                         hasQuantScale1 && hasQuantScale2 && !hasDeqScale2;
    const bool s8f16 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 &&
                       f2Dtype == ge::DT_INT8 && yDtype == ge::DT_FLOAT16 &&
                       hasQuantScale1 && !hasQuantScale2 && hasDeqScale2;
    const bool a16w8 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_INT8 &&
                       f2Dtype == ge::DT_INT8 && yDtype == ge::DT_FLOAT16 &&
                       hasQuantScale1 && !hasQuantScale2 && hasDeqScale2;
    if (!allFp16 && !allInt8 && !s8f16 && !a16w8) {
        OP_LOGE(context->GetNodeName(),
            "fused_conv2d: unsupported dtype/input combination x=%d f1=%d f2=%d y=%d q1=%d q2=%d dq2=%d",
            static_cast<int>(xDtype), static_cast<int>(f1Dtype), static_cast<int>(f2Dtype),
            static_cast<int>(yDtype), hasQuantScale1 ? 1 : 0, hasQuantScale2 ? 1 : 0,
            hasDeqScale2 ? 1 : 0);
        return ge::GRAPH_FAILED;
    }

    const ge::DataType wantBias = allFp16 ? ge::DT_FLOAT16 : ge::DT_INT32;
    const auto* b1Desc = context->GetOptionalInputDesc(IR_BIAS1);
    const auto* b2Desc = context->GetOptionalInputDesc(IR_BIAS2);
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
    // fixed_shift 是可选的（int8 通路不用它），缺省取厂商工作点 42。
    // 给了就必须在范围内 —— 越界拒绝，不夹紧：夹紧只会让结果差一个 2 的幂而不
    // 报错，照 CANN conv2d_v2 的 CheckFixedShiftValueLegal 同样处理。
    const int64_t* fs1p = attrs->GetAttrNum() > ATTR_FIXED_SHIFT1 ? attrs->GetInt(ATTR_FIXED_SHIFT1) : nullptr;
    const int64_t* fs2p = attrs->GetAttrNum() > ATTR_FIXED_SHIFT2 ? attrs->GetInt(ATTR_FIXED_SHIFT2) : nullptr;
    const int64_t fs1v = (fs1p == nullptr) ? DEFAULT_FIXED_SHIFT : *fs1p;
    const int64_t fs2v = (fs2p == nullptr) ? DEFAULT_FIXED_SHIFT : *fs2p;
    const int64_t* a16w8p = attrs->GetAttrNum() > ATTR_A16W8_SHIFT1 ? attrs->GetInt(ATTR_A16W8_SHIFT1) : nullptr;
    const int64_t a16w8Shift = (a16w8p == nullptr) ? DEFAULT_A16W8_SHIFT : *a16w8p;
    const int64_t useFs1 = a16w8 ? a16w8Shift : fs1v;
    const int64_t fs1Limit = a16w8 ? 29 : S::FIX_SHIFT_LEN_A16W16;
    if (useFs1 < 0 || useFs1 > fs1Limit || fs2v < 0 || fs2v > S::FIX_SHIFT_LEN_A16W16) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: fixed_shift 越界（%ld / %ld），合法区间是 [0, %d]",
                static_cast<long>(useFs1), static_cast<long>(fs2v), static_cast<int>(fs1Limit));
        return ge::GRAPH_FAILED;
    }
    // relu 是可选属性，缺省视为开。GetBool 在属性没给时返回 nullptr。
    const bool* r1 = attrs->GetAttrNum() > ATTR_RELU1 ? attrs->GetBool(ATTR_RELU1) : nullptr;
    const bool* r2 = attrs->GetAttrNum() > ATTR_RELU2 ? attrs->GetBool(ATTR_RELU2) : nullptr;
    const bool relu1 = (r1 == nullptr) ? true : *r1;
    const bool relu2 = (r2 == nullptr) ? true : *r2;
    // 卷积超参。缺省值就是这个算子上一版写死的那一套（3x3，stride 1/2，pad 1/1），
    // 所以不传属性的老调用方行为完全不变。
    int kh1 = 0, kw1 = 0, kh2 = 0, kw2 = 0, stride1 = 0, stride2 = 0;
    int padH1 = 0, padW1 = 0, padH2 = 0, padW2 = 0;
    ReadKernelSize(attrs, kh1, kw1, kh2, kw2);
    ListInt2(attrs, ATTR_STRIDES, 1, 2, stride1, stride2);
    ReadPads(attrs, padH1, padW1, padH2, padW2);

    // ---- 从 x 和两个 filter 的 shape 把 Params 拼出来 -----------------------
    if (NDims(xShape) != 4 || NDims(f1Shape) != 4 || NDims(f2Shape) != 4 || NDims(yShape) != 4) {
        OP_LOGE(context->GetNodeName(), "fused_conv2d: x / filter1 / filter2 / y 都必须是 4 维");
        return ge::GRAPH_FAILED;
    }
    const int weightElemBytes = (f1Dtype == ge::DT_FLOAT16) ? 2 : 1;
    const int64_t c0 = 32 / weightElemBytes;
    // filter 是 FRACTAL_Z：[Cin1*kh*kw, ceil(Cout/16), 16, C0] —— **N 方向向上补齐
    // 到 16**。所以第 1 维只能推出 ceil(Cout/16)，推不出 Cout 本身：cout2 = 2 和
    // cout2 = 16 打出来的 filter shape 一模一样。
    //
    // cout1 从 filter 推是安全的：它必须是 C0（16 或 32）的整数倍，补齐不会发生。
    // **cout2 必须从 y 取。** 上一版按 fz2N*16 推，cout2 不是 16 的整数倍时必错。
    const int64_t cout1 = DimOr(f1Shape, 1) * 16;
    const int64_t cout2 = DimOr(yShape, 1);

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
    constexpr size_t IR_X = 0;
    constexpr size_t IR_FILTERS = 1;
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
    if (xShape->GetDimNum() != 4 || f2Shape->GetDimNum() != 4) {
        OP_LOGE(context->GetNodeName(),
                "infershape: x 和 conv2 的核都必须是 4 维，实际 x=%zu filters1=%zu",
                xShape->GetDimNum(), f2Shape->GetDimNum());
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    int kh1 = 0, kw1 = 0, kh2 = 0, kw2 = 0, stride1 = 0, stride2 = 0;
    int padH1 = 0, padW1 = 0, padH2 = 0, padW2 = 0;
    ReadKernelSize(attrs, kh1, kw1, kh2, kw2);
    ListInt2(attrs, ATTR_STRIDES, 1, 2, stride1, stride2);
    ReadPads(attrs, padH1, padW1, padH2, padW2);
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
    const int64_t cout2 = f2Shape->GetDim(1) * 16;
    const int64_t ho1 = (hi + 2 * padH1 - kh1) / stride1 + 1;
    const int64_t wo1 = (wi + 2 * padW1 - kw1) / stride1 + 1;
    if (ho1 <= 0 || wo1 <= 0) {
        OP_LOGE(context->GetNodeName(), "infershape: conv1 的输出非法 %ldx%ld（hi=%ld wi=%ld）",
                ho1, wo1, hi, wi);
        return ge::GRAPH_FAILED;
    }
    const int64_t ho2 = (ho1 + 2 * padH2 - kh2) / stride2 + 1;
    const int64_t wo2 = (wo1 + 2 * padW2 - kw2) / stride2 + 1;
    if (ho2 <= 0 || wo2 <= 0) {
        OP_LOGE(context->GetNodeName(), "infershape: conv2 的输出非法 %ldx%ld（ho1=%ld wo1=%ld）",
                ho2, wo2, ho1, wo1);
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
    // y 的 dtype 由**有没有传 dequant_scale2** 决定，不看属性：
    //   x fp16                      -> y fp16
    //   x int8，不带 dequant_scale2 -> y int8   （出口 VREQ8，per-channel 重量化）
    //   x int8，带  dequant_scale2  -> y fp16   （出口 VDEQF16，per-channel 反量化）
    //   x fp16 + int8 filters，带两张表 -> y fp16（A16W8 mixed）
    //
    // GetOptionalInputDataType 的下标是 **IR 原型里的**下标，而且在该输入没有
    // 实例化时返回 DT_UNDEFINED（infer_datatype_context.h:43）—— 「传没传」这件事
    // 就是这么问出来的。用 GetInputDataType(4) 是错的：那个下标是实际传进来的
    // 输入的序号，bias 不传时会整体前移。
    const ge::DataType xDt = context->GetRequiredInputDataType(0);
    // dequant_scale2 的 IR 序号从 5 变成 4：filter1/filter2 合成一个 DYNAMIC list
    // 之后，它后面每个输入的 IR 序号都少 1。
    const bool hasDeqScale2 = (context->GetOptionalInputDataType(4) != ge::DT_UNDEFINED);
    context->SetOutputDataType(0, (xDt == ge::DT_INT8 && !hasDeqScale2) ? ge::DT_INT8 : ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedConv2d).InferShape(InferShapeForFusedConv2d).InferDataType(InferDataTypeForFusedConv2d);
} // namespace ops
