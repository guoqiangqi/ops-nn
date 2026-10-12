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
 * **这一版从 ParseParamsByOperatorFn 换成了 ParseParamsFn**，理由有两条，都和
 * bias/quant 变成 DYNAMIC list 直接相关：
 *
 *   1. quant 的实例数推不出来。 bias 的实例数能从 bias_mask 算（popcount），
 *      但 quant 是 0 个（全 fp16 通路）还是 N 个（有量化）取决于 dtype，而解析
 *      期拿不到 dtype。NodeProto 有 input_size()，一减就出来了：
 *          quantNum = input_size() - 1(x) - N(filters) - popcount(bias_mask)
 *      仓里 deformable_conv2d_onnx_plugin.cpp:27 和 unique_onnx_plugin.cpp:42
 *      都是这么拿实例数的，这是惯例而不是特例。
 *
 *   2. 顺带填掉一个坑。 旧版从 GE 序列化出来的 json 串里读属性，而 **GE 会省略
 *      值为 0 的 "i" 字段** —— relu=false 恰好就是那种情况，当成「没给」就会
 *      回落到 IR 默认的 true，编出来的 om 静悄悄多做一次 relu，板上只表现为
 *      数值不对。NodeProto 是类型化访问（attr.type() 说类型、attr.i() 取值），
 *      「给了 0」和「没给」由它在不在 attribute() 列表里区分，不会混。
 */

#include <algorithm>
#include <string>
#include <vector>

#include "graph/operator.h"
#include "onnx_common.h"
#include "plugin_util.h"
#include "register/register.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

namespace {
// 本算子固定融两层，所以 filters 恒 2 个实例。tiling 里也有一条「实例数必须
// 正好 NUM_CONVS」的硬校验，两边是同一个约定。
constexpr uint32_t kNumConvs = 2U;
// IR 输入表里的序号（见 fused_conv2d_def.cpp）：0 x | 1 filters | 2 bias | 3 quant。
//
// 但 **DynamicInputRegisterByIndex 的 index 不是 IR 下标，是节点输入表里的起始
// 端口位置**。两者只在「只有一个 DYNAMIC 输入」时重合（filters 的 IR 下标和起始
// 端口都是 1）。三个 list 时必须按实例数累加，否则端口会重叠，而
// GE 要求**一个 IR 输入对应的端口集合必须连续**：
//     sym_dtype.cc:550 MappingDynamicIrDesc: Assert failed:
//         (indexes.size() <= 1U) || (*indexes.rbegin() - *indexes.begin() == indexes.size() - 1U)
// 之后 bg_kernel_context_extend.cc:32 报 ir_index_to_instance_index_pair_map
// is empty，infershape 的上下文建不出来，atc 只给一句 E19999「Internal error!」。
// **那三条线索是 WARNING/INFO 级的，--log=error 下完全看不到。**
constexpr size_t kFiltersPort = 1U;                        // x 占端口 0
constexpr size_t kBiasPort = kFiltersPort + kNumConvs;      // 3
constexpr size_t kQuantPort = kBiasPort + kNumConvs;        // 5
// bias_mask 的 IR 默认值：两层都带 bias。
constexpr int64_t kBiasMaskDefault = 3;
// x 自己占一个输入位。
constexpr int kNumFixedInputs = 1;
}  // namespace

static Status ParseParamsFusedConv2d(const Message* op_src, ge::Operator& op_dst)
{
    const NodeProto* node = dynamic_cast<const NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE("FusedConv2d", "op_src 不是 onnx 的 NodeProto，解析不了");
        return FAILED;
    }

    // -----------------------------------------------------------------------
    // 1) 属性先读完 —— bias 的实例数要靠 bias_mask 才能算出来。
    // -----------------------------------------------------------------------
    // IR 里是 REQUIRED 的那几个。在这里查一遍是为了把错误提前到**解析期**，
    // 报「onnx 节点上少了属性 X」，而不是 GE 那句笼统的 verify 失败 ——
    // 手写 onnx 的时候这个差别很大。
    static const char* const kRequiredAttrs[] = {"kernel_size", "strides", "pads",
                                                 "out_dtype", "bias_mask"};
    std::vector<std::string> seen;
    int64_t biasMask = kBiasMaskDefault;
    bool biasMaskGiven = false;
    for (const auto& attr : node->attribute()) {
        const std::string name = attr.name();
        seen.push_back(name);
        if (name == "kernel_size" || name == "strides" || name == "pads" ||
            name == "fixed_shift" || name == "relu") {
            // fixed_shift 和 relu 也是 INTS 了（每层一项）。
            // **relu 用 INTS 而不是某种布尔列表**：ONNX 的 AttributeProto 根本没有
            // BOOLS 这个类型，而算子侧 gert::RuntimeAttrs 也没有 GetListBool ——
            // 两头都只能走整数列表，所以这里不需要任何转换。
            if (attr.type() != ge::onnx::AttributeProto::INTS || attr.ints_size() == 0) {
                // 空列表不是「用默认值」，是图写错了：这三个属性都要么不给、要么给
                // 一个非空列表。静默放过会让 om 用 IR 默认几何编出来，那在板上只
                // 表现为结果不对。
                OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s 必须是非空的 INTS 列表", name.c_str());
                return FAILED;
            }
            std::vector<int64_t> v;
            for (int i = 0; i < attr.ints_size(); ++i) {
                v.push_back(attr.ints(i));
            }
            op_dst.SetAttr(name.c_str(), v);
        } else if (name == "a16w8_shift1" || name == "out_dtype") {
            if (attr.type() != ge::onnx::AttributeProto::INT) {
                OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s 必须是 INT", name.c_str());
                return FAILED;
            }
            op_dst.SetAttr(name.c_str(), attr.i());
        } else if (name == "bias_mask") {
            if (attr.type() != ge::onnx::AttributeProto::INT) {
                OP_LOGE(GetOpName(op_dst).c_str(), "属性 bias_mask 必须是 INT");
                return FAILED;
            }
            biasMask = attr.i();
            biasMaskGiven = true;
            op_dst.SetAttr(name.c_str(), biasMask);
        } else {
            // 不认识的属性直接报错，不要忽略：IR 上的属性名是手写的，拼错一个字
            // （比如 kernel_shape vs kernel_size）在「忽略」的策略下会变成一个
            // 能编过、但几何全错的 om。
            OP_LOGE(GetOpName(op_dst).c_str(),
                    "onnx 节点上有 FusedConv2d 不认识的属性 %s；IR 认的是 fixed_shift/"
                    "relu/kernel_size/strides/pads/a16w8_shift1/out_dtype/bias_mask"
                    "（fixed_shift1/2 和 relu1/2 已经收成每层一项的列表 fixed_shift/relu）",
                    name.c_str());
            return FAILED;
        }
    }
    for (const char* req : kRequiredAttrs) {
        if (std::find(seen.begin(), seen.end(), std::string(req)) == seen.end()) {
            OP_LOGE(GetOpName(op_dst).c_str(),
                    "onnx 节点上少了必填属性 %s。这几个都是必填的：kernel_size / strides / "
                    "pads / out_dtype / bias_mask —— 它们没有可用的缺省值，漏传会静默编出"
                    "一个几何或通路全错的 om",
                    req);
            return FAILED;
        }
    }

    // mask 里超出 kNumConvs 的位表达不了任何东西 —— 拦在这里，否则调用方以为自己
    // 给某一层开了 bias，而那一层根本不存在。
    if ((biasMask >> static_cast<int64_t>(kNumConvs)) != 0 || biasMask < 0) {
        OP_LOGE(GetOpName(op_dst).c_str(),
                "bias_mask = 0x%llx 超出 %u 层的范围（合法值 0..0x%x）",
                static_cast<unsigned long long>(biasMask), kNumConvs, (1U << kNumConvs) - 1U);
        return FAILED;
    }

    // -----------------------------------------------------------------------
    // 2) 输入个数是**定死的**：1(x) + 3 个 list x kNumConvs。
    //
    // 三个 list 恒长，因为 **DYNAMIC 输入的实例数不能是 0** —— 实测 atc 报
    //     Unsupported_Operator(EZ3002): ... the quantity of dynamic input[bias]
    //     should be larger than zero
    // 所以「这一层没 bias」「全 fp16 通路没有定标表」都不能用「list 短一截」表达，
    // 只能恒长 + 由 bias_mask 属性和 dtype 组合说哪些实例是真的。没被选中的实例
    // 调用方也得给个张量，算子不读它。
    // -----------------------------------------------------------------------
    const int kExpectedInputs = kNumFixedInputs + 3 * static_cast<int>(kNumConvs);
    const int totalInputs = node->input_size();
    if (totalInputs != kExpectedInputs) {
        OP_LOGE(GetOpName(op_dst).c_str(),
                "输入个数必须正好 %d 个：x(1) + filters(%u) + bias(%u) + quant(%u)，实际 %d。"
                "三个 list 都恒长 —— DYNAMIC 输入的实例数不允许为 0，所以「没有」要靠"
                "bias_mask 属性和 dtype 组合表达，不能少给张量",
                kExpectedInputs, kNumConvs, kNumConvs, kNumConvs, totalInputs);
        return FAILED;
    }

    // -----------------------------------------------------------------------
    // 3) 注册三个 DYNAMIC list。不注册的话节点上没有那些槽，解析器接下来按序号
    //    连边会把后面的输入连到错误的位置上。
    //
    //    **必须用 ByIndex 变体。** DynamicInputRegister() 默认 is_push_back=true，
    //    把动态输入追加到输入表**末尾**（operator_reg.h 的 DYNAMIC_INPUT 宏）；
    //    filters 在 IR 里是序号 1，追加到末尾会让节点输入表和 IR 错位。症状极
    //    隐蔽：Operator 上读回 desc 是对的，但 infershape 里
    //    GetDynamicInputShape(1, 1) 拿到的是 dimNum=1。图模式上踩过一次，另一个
    //    算子也记过（multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:79）。
    //
    //    三个 list 都注册 kNumConvs 个实例，一个不少 —— 0 个实例是非法的，
    //    详见上面第 2 步那段。
    // -----------------------------------------------------------------------
    op_dst.DynamicInputRegisterByIndex("filters", kNumConvs, kFiltersPort);
    op_dst.DynamicInputRegisterByIndex("bias", kNumConvs, kBiasPort);
    op_dst.DynamicInputRegisterByIndex("quant", kNumConvs, kQuantPort);

    OP_LOGI(GetOpName(op_dst).c_str(),
            "FusedConv2d onnx 解析完成：filters/bias/quant 各 %u 个实例，bias_mask=0x%llx%s",
            kNumConvs, static_cast<unsigned long long>(biasMask),
            biasMaskGiven ? "" : "（未给，用 IR 默认 3）");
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
