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
 */

#include <string>
#include <vector>

#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "plugin_util.h"
#include "register/register.h"

namespace domi {
using json = nlohmann::json;

namespace {
// filters 是 DYNAMIC list：实例 0 是 conv1 的核，实例 1 是 conv2 的核。
// 这个算子只融两层，实例数定死为 2，不从图上读 —— tiling 里也有一条
// 「实例数必须正好 2」的硬校验，两边是同一个约定。
constexpr uint32_t kFiltersNum = 2U;
// filters 在 IR 输入表里的序号：x=0, filters=1, bias1=2, bias2=3,
// dequant_scale2=4, quant_scale1=5, quant_scale2=6（见 fused_conv2d_def.cpp）。
constexpr size_t kFiltersIrIndex = 1U;

// 取整数列表属性（kernel_size / strides / pads）。
bool GetInts(const json& attr, std::vector<int64_t>& out)
{
    if (!attr.contains("ints") || !attr["ints"].is_array() || attr["ints"].empty()) {
        return false;
    }
    out.clear();
    for (const json& v : attr["ints"]) {
        out.push_back(v.get<int64_t>());
    }
    return true;
}

// 取单个整数属性。
// **GE 序列化属性时会省略值为 0 的 "i" 字段**，所以「有这个属性但没有 i 键」的
// 正确解读是 0，而不是「没给、该用 IR 默认值」。同一个坑在
// leaky_relu_onnx_plugin.cpp 里对 float 的 "f" 字段记过一次。
// relu1/relu2 在 ONNX 里也是 INT（0/1），走同一条路 —— 这一条尤其要紧：
// relu=false 恰好就是「值为 0 被省略」，如果当成没给就会回落到 IR 默认的 true，
// 编出来的 om 静悄悄多做一次 relu，板上只表现为数值不对。
int64_t GetInt(const json& attr)
{
    return attr.contains("i") ? attr["i"].get<int64_t>() : 0;
}
}  // namespace

static Status ParseParamsFusedConv2d(const ge::Operator& op_src, ge::Operator& op_dst)
{
    // -----------------------------------------------------------------------
    // 1) 先把 DYNAMIC 输入的实例数注册出来。不注册的话节点上没有 filters[1]
    //    这个槽，解析器接下来按序号连边会把 bias1 连到 filters[1] 的位置上。
    //
    //    **必须用 ByIndex 变体。** DynamicInputRegister() 默认 is_push_back=true，
    //    把动态输入追加到输入表**末尾**（operator_reg.h 的 DYNAMIC_INPUT 宏）；
    //    filters 在 IR 里是序号 1，追加到末尾会让节点输入表和 IR 错位。
    //    症状极隐蔽：Operator 上读回 desc 是对的，但 infershape 里
    //    GetDynamicInputShape(1, 1) 拿到的是 dimNum=1。图模式上踩过一次，
    //    另一个算子也记过（multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:79）。
    // -----------------------------------------------------------------------
    op_dst.DynamicInputRegisterByIndex("filters", kFiltersNum, kFiltersIrIndex);

    // -----------------------------------------------------------------------
    // 2) 属性。GE 把 ONNX 节点的 attribute 列表序列化成一个 json 字符串，塞进
    //    op_src 的 "attribute" 属性里（leaky_relu_onnx_plugin.cpp 同样的拿法）。
    // -----------------------------------------------------------------------
    ge::AscendString attrsString;
    if (op_src.GetAttr("attribute", attrsString) != ge::GRAPH_SUCCESS) {
        // 八个属性在 IR 里全是 OPTIONAL 且有默认值，一个都不给也能编过。
        // 但对这个算子来说「全走默认」几乎一定不是调用方想要的，所以要出声。
        OP_LOGW(GetOpName(op_dst).c_str(),
                "onnx 节点上没有任何属性，kernel_size/strides/pads 全部回落到 IR 默认值");
        return SUCCESS;
    }

    try {
        json attrs = json::parse(attrsString.GetString());
        if (!attrs.contains("attribute") || !attrs["attribute"].is_array()) {
            OP_LOGW(GetOpName(op_dst).c_str(), "attribute json 里没有 attribute 数组，全走 IR 默认值");
            return SUCCESS;
        }
        for (json& attr : attrs["attribute"]) {
            const std::string name = attr.value("name", "");
            if (name == "kernel_size" || name == "strides" || name == "pads") {
                std::vector<int64_t> v;
                if (!GetInts(attr, v)) {
                    // 空列表不是「用默认值」，是图写错了：这三个属性都要么不给、
                    // 要么给一个非空列表。静默放过会让 om 用 IR 默认几何编出来，
                    // 那在板上只表现为结果不对。
                    OP_LOGE(GetOpName(op_dst).c_str(), "属性 %s 给了但取不到非空 ints 列表", name.c_str());
                    return FAILED;
                }
                op_dst.SetAttr(name.c_str(), v);
            } else if (name == "relu1" || name == "relu2") {
                op_dst.SetAttr(name.c_str(), GetInt(attr) != 0);
            } else if (name == "fixed_shift1" || name == "fixed_shift2" || name == "a16w8_shift1") {
                op_dst.SetAttr(name.c_str(), GetInt(attr));
            } else {
                // 不认识的属性直接报错，不要忽略：IR 上的属性名是手写的，
                // 拼错一个字（比如 kernel_shape vs kernel_size）在「忽略」的
                // 策略下会变成一个能编过、但几何全错的 om。
                OP_LOGE(GetOpName(op_dst).c_str(),
                        "onnx 节点上有 FusedConv2d 不认识的属性 %s；IR 认的是 "
                        "fixed_shift1/fixed_shift2/relu1/relu2/kernel_size/strides/pads/a16w8_shift1",
                        name.c_str());
                return FAILED;
            }
        }
    } catch (const json::exception& e) {
        OP_LOGE(GetOpName(op_dst).c_str(), "attribute json 解析失败: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dst).c_str(), "解析 attribute 时抛了未知异常");
        return FAILED;
    }

    OP_LOGI(GetOpName(op_dst).c_str(), "FusedConv2d onnx 解析完成，filters 注册了 %u 个实例", kFiltersNum);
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
    .ParseParamsByOperatorFn(ParseParamsFusedConv2d)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
