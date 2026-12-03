/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 用例说明：MaxPool onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsMaxPool(const ge::Operator&, ge::Operator&)
 * （函数名保持迁移前拼写；该插件注册为 PartitionedCall，同时挂 ParseOpToGraphFn，
 * 拆图函数不在本次迁移范围），并保持迁移前语义（逐条对照迁移前源码 ParseParamsMaxPool /
 * UpdateOnnxAttrFromOnnx / MaybeChangeAttr）：
 *   - kernel_shape（INTS，type=7，唯一必选属性）：按序追加全部元素，一元时追加常量 1 且
 *     trans_2d=true；解析后长度必须为 2 或 3（dims）——长度 4/5 等返回 FAILED；kernel_shape
 *     缺失（空属性数组 / 无 attribute 键 / type 非 INTS）返回 FAILED；
 *   - strides（INTS）：一元时追加常量 1；缺失/type 不符 → 默认 {1,1,1,1}（2D，dims 决定长度）；
 *     MaybeChangeAttr 对非空且长度 4、num!=0 的列表做 [1,1,x,y] 重排（3 元 kernel/strides 的
 *     [1,1,h,w] 语义）；
 *   - dilations（INTS）：一元时追加**首元素本身**（迁移前 attr.ints(0)，不是常量 1）且
 *     trans_2d=true；缺失 → 默认 {1,1,1,1}；
 *   - pads（INTS）：奇数长度 → FAILED；按 [begin..., end...] 交错重排（ints[i] 与 ints[i+len/2]）；
 *     长度为 2（len/2==1）时再补 {0,0}；缺失 → 默认 {0,0,0,0}；
 *   - auto_pad（STRING，type=3，初值 "NOTSET"）→ padding_mode 映射：
 *     NOTSET→CALCULATED、SAME_UPPER/SAME_LOWER→SAME、VALID→VALID、未知值→""；
 *     s 键缺省（proto3 省略空串）按 "" 处理（同样映射为 ""）；
 *   - ceil_mode（INT，type=2，默认 0；i 键缺省按 0）→ 同名属性（int64）；
 *   - storage_order（INT）：值为 1 → FAILED（只支持 0），值为 0 不失败；
 *   - 写出属性：name（GetOpName(op_src)）、dims（int64）、ceil_mode（int64）、trans_2d（bool）、
 *     padding_mode（string）、ksize/strides/pads/dilation（int64 列表）、
 *     original_type（恒定 "ai.onnx::11::MaxPool"）；
 *   - 非法 attribute JSON（语法错误，或 ints 中出现非整数触发 nlohmann 异常）→ FAILED。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node->output_size() != 1 → FAILED（不支持 Indices 第二输出）：迁移后对应
 *     op_src.GetOutputsSize() != 1 → FAILED，且该检查先于属性解析执行——UT 的成功用例一律在
 *     op_src 上挂载 1 个输出，另有专门用例断言 0 个输出与 2 个输出均 FAILED；
 *   - 迁移前 node == nullptr → FAILED 随 protobuf 解耦消失；
 *   - DynamicInputRegister("x", 1) / DynamicOutputRegister("y", 1) 为固定常量注册，UT 断言；
 *     本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：common/tests/ut/framework/test_max_pool_onnx_plugin.cpp，
 * 本文件 include 路径即按此位置书写）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// 插件源（max_pool_onnx_plugin.cpp）在 IsRegBasePlatform() 里调用 device runtime 的
// rtGetSocVersion()（extern "C"，插件 .so 里由 libruntime.so 在加载期解析）。UT 进程不加载
// libruntime，若不提供定义会在链接期报 undefined reference，故此处给出桩实现：写入 Ascend910B3，
// 与 A2 实机返回一致（不在 Ascend950/MC62 名单内 → is_regbase=false，其余解析逻辑不受影响）。
extern "C" int32_t rtGetSocVersion(char* version, const uint32_t maxLen)
{
    const char* soc = "Ascend910B3";
    if (version == nullptr || maxLen < std::strlen(soc) + 1) {
        return -1;
    }
    std::strcpy(version, soc);
    return 0;
}

#include "../../../src/framework/max_pool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    op_src.DynamicOutputRegister("y", 1); // 迁移前 node->output_size() == 1 校验：须挂载 1 个输出
    return op_src;
}

void ExpectInt64ListAttr(const ge::Operator& op_dest, const char* name, const std::vector<int64_t>& expect)
{
    std::vector<int64_t> value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectInt64Attr(const ge::Operator& op_dest, const char* name, int64_t expect)
{
    int64_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectStringAttr(const ge::Operator& op_dest, const char* name, const std::string& expect)
{
    std::string value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op_dest, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析（2D）——kernel_shape/strides/pads/ceil_mode/dilations/auto_pad 全部生效；
// kernel_shape/strides 经 [1,1,h,w] 重排，pads 经 [begin..., end...] 交错重排
TEST(OnnxMaxPoolPluginTest, Parse2DAttributesAllSet)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,3]},)"
                                               R"({"name":"strides","type":7,"ints":[1,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]},)"
                                               R"({"name":"ceil_mode","type":2,"i":1},)"
                                               R"({"name":"dilations","type":7,"ints":[2,2]},)"
                                               R"({"name":"auto_pad","type":3,"s":"SAME_UPPER"}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectInt64Attr(op_dest, "ceil_mode", 1);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectStringAttr(op_dest, "padding_mode", "SAME");
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 3}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 2}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{1, 3, 2, 4}));
    ExpectInt64ListAttr(op_dest, "dilation", (std::vector<int64_t>{1, 1, 2, 2}));
    ExpectStringAttr(op_dest, "name", "src");
    ExpectStringAttr(op_dest, "original_type", "ai.onnx::11::MaxPool");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景2：可选属性全部缺失（仅 kernel_shape）——strides/pads/dilation 补默认，ceil_mode=0、
// trans_2d=false、padding_mode 取 auto_pad 初值 NOTSET 的映射 CALCULATED
TEST(OnnxMaxPoolPluginTest, UseDefaultsWhenOptionalAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectInt64Attr(op_dest, "ceil_mode", 0);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectStringAttr(op_dest, "padding_mode", "CALCULATED");
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 2}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
    ExpectInt64ListAttr(op_dest, "dilation", (std::vector<int64_t>{1, 1, 1, 1}));
}

// 场景1/4：一元属性——kernel_shape/strides 一元时补常量 1（trans_2d=true）；
// dilations 一元时补的是"首元素本身"（迁移前 attr.ints(0)），本用例取 [2] → [2,2]
TEST(OnnxMaxPoolPluginTest, Parse1DAttributesSetTrans2d)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3]},)"
                                               R"({"name":"dilations","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 2);
    ExpectBoolAttr(op_dest, "trans_2d", true);
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 3, 1}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "dilation", (std::vector<int64_t>{1, 1, 2, 2}));
}

// 场景1：3D（kernel_shape 三元）——dims=3，ksize/strides/pads/dilation 按 3D 语义（不重排），
// pads 仍按 [begin..., end...] 逐元素交错重排（迁移前对任意偶数长度都如此处理）
TEST(OnnxMaxPoolPluginTest, Parse3DAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2,2]},)"
                                               R"({"name":"strides","type":7,"ints":[1,1,1]},)"
                                               R"({"name":"pads","type":7,"ints":[1,1,1,2,2,2]},)"
                                               R"({"name":"dilations","type":7,"ints":[1,1,1]},)"
                                               R"({"name":"ceil_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "dims", 3);
    ExpectInt64Attr(op_dest, "ceil_mode", 1);
    ExpectBoolAttr(op_dest, "trans_2d", false);
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{2, 2, 2}));
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{1, 2, 1, 2, 1, 2}));
    ExpectInt64ListAttr(op_dest, "dilation", (std::vector<int64_t>{1, 1, 1}));
}

// 场景4：pads 长度为 2（len/2==1）——重排后补 {0,0}（迁移前 pads.push_back(0) 两次）
TEST(OnnxMaxPoolPluginTest, ParseOneDimensionalPadsExpandsWithZeros)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{1, 2, 0, 0}));
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 2}));
}

// 场景1/4：auto_pad 字符串映射——SAME_LOWER→SAME、VALID→VALID、未知值→""（map::operator[]）、
// s 键缺省（proto3 省略空串）→""
TEST(OnnxMaxPoolPluginTest, ParseAutoPadMapping)
{
    const char* kKernelShape = R"({"name":"kernel_shape","type":7,"ints":[2,2]})";

    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3,"s":"SAME_LOWER"}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "SAME");
    }
    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3,"s":"VALID"}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "VALID");
    }
    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3,"s":"PICK_UNKNOWN"}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "");
    }
    {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kKernelShape +
                                                   R"(,{"name":"auto_pad","type":3}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "padding_mode", "");
    }
}

// 场景4：proto3 零值缺键与非数组列表——ceil_mode 有 type 无 i → 0；
// strides/dilations/pads 有 type 无 ints（空列表）→ 按缺失补默认值
TEST(OnnxMaxPoolPluginTest, ParseZeroIntKeysAndEmptyIntsLists)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"ceil_mode","type":2},)"
                                               R"({"name":"strides","type":7},)"
                                               R"({"name":"dilations","type":7},)"
                                               R"({"name":"pads","type":7}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ceil_mode", 0);
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
    ExpectInt64ListAttr(op_dest, "dilation", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "ksize", (std::vector<int64_t>{1, 1, 2, 2}));
}

// 场景4：属性 type 与声明不符按缺失处理——strides 误标 INT、pads 误标 FLOAT、
// auto_pad 误标 INT、ceil_mode 误标 INTS，均不参与解析（保默认值）
TEST(OnnxMaxPoolPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"strides","type":2,"i":5},)"
                                               R"({"name":"pads","type":1,"f":"1"},)"
                                               R"({"name":"auto_pad","type":2,"s":"SAME_UPPER"},)"
                                               R"({"name":"ceil_mode","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "strides", (std::vector<int64_t>{1, 1, 1, 1}));
    ExpectInt64ListAttr(op_dest, "pads", (std::vector<int64_t>{0, 0, 0, 0}));
    ExpectStringAttr(op_dest, "padding_mode", "CALCULATED");
    ExpectInt64Attr(op_dest, "ceil_mode", 0);
}

// 场景3：输出个数校验（迁移前 node->output_size() != 1 → FAILED）——0 个输出与 2 个输出均
// FAILED，且该检查先于属性解析：即使属性合法也不写任何属性
TEST(OnnxMaxPoolPluginTest, ReturnFailedWhenOutputCountIsNotOne)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 0 个输出
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]}]})");
        op_src.DynamicOutputRegister("y2", 1); // 共 2 个输出
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
        std::string original_type;
        EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
    }
}

// 场景3/4：kernel_shape 缺失/非法 → FAILED（保持迁移前"必选属性"判定）：
// 空属性数组、无 attribute 键、type 非 INTS（按缺失处理）、长度 4（dims 既不是 2 也不是 3）
TEST(OnnxMaxPoolPluginTest, ReturnFailedWhenKernelShapeMissingOrInvalid)
{
    ge::Operator op_dest = CreateOperator("maxpool");

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1]}]})");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":2,"i":2}]})");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2,2,2]}]})");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
}

// 场景3：pads 奇数长度 → FAILED（迁移前 OP_LOGE 后返回 FAILED）
TEST(OnnxMaxPoolPluginTest, ReturnFailedWhenPadsOddLength)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("maxpool");

    EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
}

// 场景3/4：storage_order——值为 1 → FAILED（只支持 0）；值为 0（含 i 键缺省）不失败
TEST(OnnxMaxPoolPluginTest, HandleStorageOrder)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"storage_order","type":2,"i":1}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"storage_order","type":2,"i":0}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
        ExpectInt64Attr(op_dest, "dims", 2);
    }
    {
        // i 键缺省（proto3 零值省略）等价 storage_order=0，不失败
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]},)"
                                                   R"({"name":"storage_order","type":2}]})");
        ge::Operator op_dest = CreateOperator("maxpool");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::SUCCESS);
    }
}

// 场景3：非法 attribute JSON——截断/语法错误，或 ints 中出现非整数（nlohmann 类型异常）→ FAILED
TEST(OnnxMaxPoolPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("maxpool");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[2,2]})");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"kernel_shape","type":7,"ints":["2","2"]}]})");
        EXPECT_EQ(domi::ParseParamsMaxPool(op_src, op_dest), domi::FAILED);
    }
}
