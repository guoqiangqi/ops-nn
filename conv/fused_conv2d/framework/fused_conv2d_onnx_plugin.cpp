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
 * \file fused_conv2d_onnx_plugin.cpp
 * \brief ONNX -> FusedConv2d 的解析插件。
 *
 * 为什么需要它：测试框架要求用 `atc --framework=5 --model=x.onnx` 编 om。
 * FusedConv2d 不是标准 ONNX 算子，不写这个插件 atc 不认图上的这个节点。
 * `atc --singleop` 走不通的原因另有记载：它给 DYNAMIC 输入只实例化一个。
 *
 * 用 **ParseParamsFn + NodeProto**，不是 ParseParamsByOperatorFn。理由：后者从 GE
 * 序列化出来的 json 串里读属性，而 **GE 会省略值为 0 的 "i" 字段** —— relu=0（关）
 * 恰好就是那种情况，当成「没给」就会回落到 IR 默认值，编出来的 om 静悄悄多做一次
 * relu，板上只表现为数值不对。NodeProto 是类型化访问（attr.type() 说类型、
 * attr.i() 取值），「给了 0」和「没给」由它在不在 attribute() 列表里区分，不会混。
 *
 * **四个 list 恒长，所以实例数不用推。** 上一版还得从 bias_mask 算 popcount、
 * 再用 input_size() 反推 quant 的实例数；现在 filters/bias/scale/relu_weight 都
 * 恒为 kNumConvs 个，输入个数是定死的 9，对不上直接报错。
 *
 * ONNX 的 AttributeProto 没有 BOOL / BOOLS，所以 IR 里的 Bool（enable_hf32）和
 * ListBool（bias_mask）分别从 INT 和 INTS 读，非 0 即 true。
 */

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "../op_host/fused_conv2d_attrs.h"
#include "graph/operator.h"
#include "onnx_common.h"
#include "plugin_util.h"
#include "register/register.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

namespace {
// 本算子固定融两层，所以每个 list 恒 2 个实例。tiling 里也有一条「实例数必须
// 正好 NUM_CONVS」的硬校验，两边是同一个约定。
constexpr uint32_t kNumConvs = 2U;
// 四个 DYNAMIC list。IR 输入表里的序号（见 fused_conv2d_def.cpp）：
//   0 x | 1 filters | 2 bias | 3 scale | 4 relu_weight
//
// 但 **DynamicInputRegisterByIndex 的 index 不是 IR 下标，是节点输入表里的起始
// 端口位置**。两者只在「只有一个 DYNAMIC 输入」时重合（filters 的 IR 下标和起始
// 端口都是 1）。多个 list 时必须按实例数累加，否则端口会重叠，而
// GE 要求**一个 IR 输入对应的端口集合必须连续**：
//     sym_dtype.cc:550 MappingDynamicIrDesc: Assert failed:
//         (indexes.size() <= 1U) || (*indexes.rbegin() - *indexes.begin() == indexes.size() - 1U)
// 之后 bg_kernel_context_extend.cc:32 报 ir_index_to_instance_index_pair_map
// is empty，infershape 的上下文建不出来，atc 只给一句 E19999「Internal error!」。
// **那三条线索是 WARNING/INFO 级的，--log=error 下完全看不到。**
constexpr size_t kFiltersPort = 1U;                             // x 占端口 0
constexpr size_t kBiasPort = kFiltersPort + kNumConvs;           // 3
constexpr size_t kScalePort = kBiasPort + kNumConvs;             // 5
constexpr size_t kReluWeightPort = kScalePort + kNumConvs;       // 7
// x 自己占一个输入位。
constexpr int kNumFixedInputs = 1;
constexpr int kNumLists = 4;

// 属性名分四类处理。**不认识的名字直接报错**，不要忽略：IR 上的属性名是手写的，
// 拼错一个字（比如 kernel_shape vs kernel_size）在「忽略」的策略下会变成一个能
// 编过、但几何全错的 om。
//
// ONNX 的 AttributeProto 只有 INT / INTS / STRING 这几个我们用得到的类型，
// **没有 BOOL / BOOLS**，所以：
//   * bias_mask（IR 里是 ListBool）从 INTS 读，非 0 即 true
//   * enable_hf32（IR 里是 Bool）从 INT 读，非 0 即 true
// GE 侧 Operator::SetAttr 有 std::vector<bool> 和 bool 的重载
// （graph/operator.h:345,347），所以转换是无损的。
const char* const kListIntAttrs[] = {"kernel_size", "strides", "pads", "relu", "dilations"};
const char* const kIntAttrs[] = {"dtype", "groups", "offset_x"};
const char* const kStringAttrs[] = {"data_format", "round_mode", "pad_mode"};
const char* const kListBoolAttrs[] = {"bias_mask"};
const char* const kBoolAttrs[] = {"enable_hf32"};

template <size_t N>
bool NameIn(const char* const (&tab)[N], const std::string& name)
{
    for (size_t i = 0; i < N; ++i) {
        if (name == tab[i]) {
            return true;
        }
    }
    return false;
}
}  // namespace

static Status ParseParamsFusedConv2d(const Message* op_src, ge::Operator& op_dst)
{
    const NodeProto* node = dynamic_cast<const NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE("FusedConv2d", "op_src 不是 onnx 的 NodeProto，解析不了");
        return FAILED;
    }

    // -----------------------------------------------------------------------
    // 1) 属性
    //
    // 用 ParseParamsFn + NodeProto 而不是 ParseParamsByOperatorFn 的理由：
    // 后者从 GE 序列化出来的 json 串里读属性，而 **GE 会省略值为 0 的 "i" 字段**
    // —— relu=0（关）恰好就是那种情况，当成「没给」就会回落到 IR 默认值，编出来
    // 的 om 静悄悄多做一次 relu，板上只表现为数值不对。NodeProto 是类型化访问
    // （attr.type() 说类型、attr.i() 取值），「给了 0」和「没给」由它在不在
    // attribute() 列表里区分，不会混。
    // -----------------------------------------------------------------------
    // ONNX/fusion metadata becomes private GE attributes, following ExtendConv2d.
    // Defaults are also registered by IMPL_OP_INFERSHAPE for non-ONNX producers.
    using namespace FusedConv2dAttrs;
    op_dst.SetAttr(FIXED_SHIFT_ATTR,
                   std::vector<int64_t>{DEFAULT_FIXED_SHIFT, DEFAULT_FIXED_SHIFT});
    op_dst.SetAttr(A16W8_SHIFT_ATTR, DEFAULT_A16W8_SHIFT);
    std::vector<std::string> seen;
    for (const auto& attr : node->attribute()) {
        const std::string name = attr.name();
        seen.push_back(name);
        if (name == FIXED_SHIFT_ATTR) {
            if (attr.type() != ge::onnx::AttributeProto::INTS ||
                attr.ints_size() != static_cast<int>(kNumConvs)) {
                OP_LOGE(GetOpName(op_dst).c_str(),
                        "private %s must be an INTS list with exactly %u layer values",
                        FIXED_SHIFT_ATTR, kNumConvs);
                return FAILED;
            }
            std::vector<int64_t> shifts;
            for (int i = 0; i < attr.ints_size(); ++i) {
                if (attr.ints(i) < 0 || attr.ints(i) > 58) {
                    OP_LOGE(GetOpName(op_dst).c_str(), "private %s[%d] must be in [0, 58]",
                            FIXED_SHIFT_ATTR, i);
                    return FAILED;
                }
                shifts.push_back(attr.ints(i));
            }
            op_dst.SetAttr(FIXED_SHIFT_ATTR, shifts);
        } else if (name == A16W8_SHIFT_ATTR) {
            if (attr.type() != ge::onnx::AttributeProto::INT ||
                attr.i() < 0 || attr.i() > 29) {
                OP_LOGE(GetOpName(op_dst).c_str(), "private %s must be an INT in [0, 29]",
                        A16W8_SHIFT_ATTR);
                return FAILED;
            }
            op_dst.SetAttr(A16W8_SHIFT_ATTR, attr.i());
        } else if (NameIn(kListIntAttrs, name)) {
            if (attr.type() != ge::onnx::AttributeProto::INTS || attr.ints_size() == 0) {
                // 空列表不是「用默认值」，是图写错了：这些属性都要么不给、要么给
                // 一个非空列表。静默放过会让 om 用 IR 默认几何编出来，那在板上只
                // 表现为结果不对。
                OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s 必须是非空的 INTS 列表", name.c_str());
                return FAILED;
            }
            std::vector<int64_t> v;
            for (int i = 0; i < attr.ints_size(); ++i) {
                v.push_back(attr.ints(i));
            }
            // 显式给出的几何必须完整有效，缺省只适用于整个属性省略。
            const bool isStrides = (name == "strides");
            const bool isPads = (name == "pads");
            if ((isStrides && v.size() != kNumConvs) ||
                (isPads && v.size() != 2 && v.size() != 4)) {
                OP_LOGE(GetOpName(op_dst).c_str(),
                        "属性 %s 长度非法：strides 必须 2 项，pads 必须 2 或 4 项，实际 %zu",
                        name.c_str(), v.size());
                return FAILED;
            }
            if (isStrides || isPads) {
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i] < (isStrides ? 1 : 0) || v[i] > std::numeric_limits<int>::max()) {
                        OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s[%zu]=%ld 超出支持范围",
                                name.c_str(), i, v[i]);
                        return FAILED;
                    }
                }
            }
            op_dst.SetAttr(name.c_str(), v);
        } else if (NameIn(kListBoolAttrs, name)) {
            // ONNX 没有 BOOLS，所以从 INTS 读，非 0 即 true。
            if (attr.type() != ge::onnx::AttributeProto::INTS || attr.ints_size() == 0) {
                OP_LOGE(GetOpName(op_dst).c_str(),
                        "属性 %s 必须是非空的 INTS 列表（IR 里它是 ListBool，但 ONNX 没有 "
                        "BOOLS 这个类型，所以用 0/1 的整数列表表达）",
                        name.c_str());
                return FAILED;
            }
            if (attr.ints_size() != static_cast<int>(kNumConvs)) {
                OP_LOGE(GetOpName(op_dst).c_str(),
                        "属性 %s 必须正好 %u 项（每层一个），实际 %d 项",
                        name.c_str(), kNumConvs, attr.ints_size());
                return FAILED;
            }
            std::vector<bool> v;
            for (int i = 0; i < attr.ints_size(); ++i) {
                v.push_back(attr.ints(i) != 0);
            }
            op_dst.SetAttr(name.c_str(), v);
        } else if (NameIn(kIntAttrs, name)) {
            if (attr.type() != ge::onnx::AttributeProto::INT) {
                OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s 必须是 INT", name.c_str());
                return FAILED;
            }
            op_dst.SetAttr(name.c_str(), attr.i());
        } else if (NameIn(kBoolAttrs, name)) {
            // 同样：ONNX 没有 BOOL，用 INT 的 0/1。
            if (attr.type() != ge::onnx::AttributeProto::INT) {
                OP_LOGE(GetOpName(op_dst).c_str(),
                        "属性 %s 必须是 INT（IR 里它是 Bool，ONNX 没有 BOOL，用 0/1 表达）",
                        name.c_str());
                return FAILED;
            }
            op_dst.SetAttr(name.c_str(), attr.i() != 0);
        } else if (NameIn(kStringAttrs, name)) {
            if (attr.type() != ge::onnx::AttributeProto::STRING) {
                OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s 必须是 STRING", name.c_str());
                return FAILED;
            }
            // 先例：conv/deformable_conv2d/framework/deformable_conv2d_onnx_plugin.cpp
            // 也是这么读 STRING 属性的。
            // 用 .c_str() 是为了精确命中 SetAttr(const char_t*, const char_t*)
            // （graph/operator.h:339）。传 std::string 也编得过（上面那个先例的
            // :96 就是），但那条走的是隐式转换，这里不留这个余地。
            op_dst.SetAttr(name.c_str(), attr.s().c_str());
        } else {
            OP_LOGE(GetOpName(op_dst).c_str(),
                    "onnx 节点上有 FusedConv2d 不认识的属性 %s。公开属性和解析配置认的是："
                    "dtype / kernel_size / strides / pads / bias_mask / fixed_shift / relu / "
                    "a16w8_shift / dilations / groups / data_format / offset_x / round_mode / "
                    "pad_mode / enable_hf32（fixed_shift / a16w8_shift 是私有定标配置）。"
                    "（out_dtype 改名 dtype、a16w8_shift1 改名 a16w8_shift、"
                    "bias_mask 从整数位掩码改成每层一项的 0/1 列表）",
                    name.c_str());
            return FAILED;
        }
    }

    // IR 里的必填属性。在这里查一遍是为了把错误提前到解析期，
    // 报「onnx 节点上少了属性 X」，而不是 GE 那句笼统的 verify 失败 ——
    // 手写 onnx 的时候这个差别很大。
    static const char* const kRequiredAttrs[] = {"dtype", "kernel_size", "bias_mask"};
    for (const char* req : kRequiredAttrs) {
        if (std::find(seen.begin(), seen.end(), std::string(req)) == seen.end()) {
            OP_LOGE(GetOpName(op_dst).c_str(),
                    "onnx 节点上少了必填属性 %s：dtype / kernel_size / bias_mask 必须显式指定",
                    req);
            return FAILED;
        }
    }

    // 与 OpDef / GE IR 一致。显式值保留原样，省略表示两层步长 1、无补边。
    if (std::find(seen.begin(), seen.end(), "strides") == seen.end()) {
        op_dst.SetAttr("strides", std::vector<int64_t>{1, 1});
    }
    if (std::find(seen.begin(), seen.end(), "pads") == seen.end()) {
        op_dst.SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0});
    }

    // -----------------------------------------------------------------------
    // 2) 输入个数是**定死的**：1(x) + 4 个 list x kNumConvs = 9。
    //
    // 四个 list 恒长，因为 **DYNAMIC 输入的实例数不能是 0** —— 实测 atc 报
    //     Unsupported_Operator(EZ3002): ... the quantity of dynamic input[bias]
    //     should be larger than zero
    // 所以「这一层没 bias」「全 fp16 通路没有定标表」「斜率还没落地」都不能用
    // 「list 短一截」表达，只能恒长 + 由属性和 dtype 组合说哪些实例是真的。
    // 没被选中的实例调用方也得给个张量，算子不读它。
    // -----------------------------------------------------------------------
    const int kExpectedInputs = kNumFixedInputs + kNumLists * static_cast<int>(kNumConvs);
    const int totalInputs = node->input_size();
    if (totalInputs != kExpectedInputs) {
        OP_LOGE(GetOpName(op_dst).c_str(),
                "输入个数必须正好 %d 个：x(1) + filters(%u) + bias(%u) + scale(%u) + "
                "relu_weight(%u)，实际 %d。四个 list 都恒长 —— DYNAMIC 输入的实例数不允许"
                "为 0，所以「没有」要靠属性和 dtype 组合表达，不能少给张量",
                kExpectedInputs, kNumConvs, kNumConvs, kNumConvs, kNumConvs, totalInputs);
        return FAILED;
    }

    // -----------------------------------------------------------------------
    // 3) 注册四个 DYNAMIC list。不注册的话节点上没有那些槽，解析器接下来按序号
    //    连边会把后面的输入连到错误的位置上。
    //
    //    **必须用 ByIndex 变体。** DynamicInputRegister() 默认 is_push_back=true，
    //    把动态输入追加到输入表**末尾**（operator_reg.h 的 DYNAMIC_INPUT 宏），
    //    而 filters 在 IR 里是序号 1，追加到末尾会让节点输入表和 IR 错位。症状极
    //    隐蔽：Operator 上读回 desc 是对的，但 infershape 里
    //    GetDynamicInputShape(1, 1) 拿到的是 dimNum=1。图模式上踩过一次，另一个
    //    算子也记过（multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:79）。
    // -----------------------------------------------------------------------
    op_dst.DynamicInputRegisterByIndex("filters", kNumConvs, kFiltersPort);
    op_dst.DynamicInputRegisterByIndex("bias", kNumConvs, kBiasPort);
    op_dst.DynamicInputRegisterByIndex("scale", kNumConvs, kScalePort);
    op_dst.DynamicInputRegisterByIndex("relu_weight", kNumConvs, kReluWeightPort);

    OP_LOGI(GetOpName(op_dst).c_str(),
            "FusedConv2d onnx 解析完成：filters/bias/scale/relu_weight 各 %u 个实例，"
            "属性 %zu 个",
            kNumConvs, seen.size());
    return SUCCESS;
}

// 用默认域（ONNX proto 里 domain 为空串，解析器归一成 ai.onnx）。先例：
// 被删掉的 onnx_block/build_block.py 对 AscendQuant/AscendDequant 也是走默认域，
// 并且记下了「onnx.checker 会拒这张图，但 atc 的解析器直接读 protobuf、
// 不跑 ONNX 类型推导，照样能编」—— FusedConv2d 同理。
// 覆盖一段 opset 版本，省得生成器换个 opset_import 就对不上。
REGISTER_CUSTOM_OP("FusedConv2d")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::FusedConv2d"), ge::AscendString("ai.onnx::10::FusedConv2d"),
                   ge::AscendString("ai.onnx::11::FusedConv2d"), ge::AscendString("ai.onnx::12::FusedConv2d"),
                   ge::AscendString("ai.onnx::13::FusedConv2d"), ge::AscendString("ai.onnx::14::FusedConv2d"),
                   ge::AscendString("ai.onnx::15::FusedConv2d"), ge::AscendString("ai.onnx::16::FusedConv2d"),
                   ge::AscendString("ai.onnx::17::FusedConv2d"), ge::AscendString("ai.onnx::18::FusedConv2d"),
                   ge::AscendString("ai.onnx::19::FusedConv2d"), ge::AscendString("ai.onnx::20::FusedConv2d"),
                   ge::AscendString("ai.onnx::21::FusedConv2d"), ge::AscendString("ai.onnx::22::FusedConv2d")})
    .ParseParamsFn(ParseParamsFusedConv2d)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
