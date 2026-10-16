/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>
#include "../../../op_graph/fused_multi_conv2d_proto.h"
#include "../../../framework/fused_multi_conv2d_onnx_plugin.cpp"
namespace {
void AddInts(ge::onnx::NodeProto& node, const char* name, const std::vector<int64_t>& values)
{
    auto* a=node.add_attribute(); a->set_name(name); a->set_type(ge::onnx::AttributeProto::INTS);
    for (auto v:values) { a->add_ints(v); }
}
ge::onnx::NodeProto MakeNode()
{
    ge::onnx::NodeProto node; node.set_op_type("FusedMultiConv2d");
    for (int i=0;i<9;++i) { node.add_input("input"+std::to_string(i)); }
    AddInts(node,"bias_mask",{1,1}); return node;
}
std::vector<int64_t> GetInts(const ge::Operator& op,const char* name)
{
    std::vector<int64_t> v; EXPECT_EQ(op.GetAttr(name,v),ge::GRAPH_SUCCESS); return v;
}
}
TEST(FusedMultiConv2dOnnxPlugin, DefaultsAndOptionalDtype)
{
    ge::op::FusedMultiConv2d dst("defaults");
    const auto node=MakeNode(); ASSERT_EQ(domi::ParseParamsFusedMultiConv2d(&node,dst),domi::SUCCESS);
    int64_t dtype=0; ASSERT_EQ(dst.GetAttr("dtype",dtype),ge::GRAPH_SUCCESS); EXPECT_EQ(dtype,-1);
    EXPECT_EQ(GetInts(dst,"strides"),(std::vector<int64_t>{1,1,1,1}));
    EXPECT_EQ(GetInts(dst,"pads"),std::vector<int64_t>(8,0));
    EXPECT_EQ(GetInts(dst,"dilations"),std::vector<int64_t>(8,1));
    EXPECT_EQ(GetInts(dst,"groups"),(std::vector<int64_t>{1,1}));
    EXPECT_EQ(GetInts(dst,"offset_x"),(std::vector<int64_t>{0,0}));
    EXPECT_EQ(GetInts(dst,"enable_relu"),(std::vector<int64_t>{1,1}));
    EXPECT_EQ(GetInts(dst,"data_format"),(std::vector<int64_t>{0,0}));
    EXPECT_EQ(GetInts(dst,"round_mode"),(std::vector<int64_t>{0,0}));
    EXPECT_EQ(GetInts(dst,"pad_mode"),(std::vector<int64_t>{0,0}));
    EXPECT_EQ(GetInts(dst,"fixed_shift_value"),(std::vector<int64_t>{0,0}));
    std::vector<bool> hf; ASSERT_EQ(dst.GetAttr("enable_hf32",hf),ge::GRAPH_SUCCESS);
    EXPECT_EQ(hf,(std::vector<bool>{false,false}));
}
TEST(FusedMultiConv2dOnnxPlugin, ExplicitGeometryAndPrivateCalibration)
{
    auto node=MakeNode(); AddInts(node,"strides",{2,2,3,3});
    AddInts(node,"pads",{0,0,2,2,3,3,0,0}); AddInts(node,"enable_relu",{0,1});
    AddInts(node,"fixed_shift_value",{27,37});
    ge::op::FusedMultiConv2d dst("explicit"); ASSERT_EQ(domi::ParseParamsFusedMultiConv2d(&node,dst),domi::SUCCESS);
    EXPECT_EQ(GetInts(dst,"strides"),(std::vector<int64_t>{2,2,3,3}));
    EXPECT_EQ(GetInts(dst,"pads"),(std::vector<int64_t>{0,0,2,2,3,3,0,0}));
    EXPECT_EQ(GetInts(dst,"enable_relu"),(std::vector<int64_t>{0,1}));
    EXPECT_EQ(GetInts(dst,"fixed_shift_value"),(std::vector<int64_t>{27,37}));
}
TEST(FusedMultiConv2dOnnxPlugin, RejectsMalformedOrUnsupportedLists)
{
    const std::vector<std::pair<const char*,std::vector<int64_t>>> invalid={
      {"strides",{}},{"strides",{1,2}},{"strides",{1,2,2,2}},{"strides",{1,1,2,3}},
      {"strides",{0,0,1,1}}, {"strides",{1,1,2147483648LL,2147483648LL}},
      {"pads",{0,0,0,0}}, {"pads",{0,1,0,0,0,0,0,0}}, {"pads",{-1,-1,0,0,0,0,0,0}},
      {"dilations",{1,1,1,1}}, {"dilations",{1,1,1,1,1,1,2,1}},
      {"groups",{1}}, {"groups",{1,2}}, {"offset_x",{0,1}},
      {"enable_hf32",{0}}, {"enable_hf32",{0,1}}, {"enable_hf32",{0,2}},
      {"enable_relu",{1}}, {"enable_relu",{0,2}}, {"enable_relu",{3,0}},
      {"fixed_shift_value",{0}}, {"fixed_shift_value",{-1,0}}, {"fixed_shift_value",{0,59}}};
    for (const auto& attr:invalid) {
        auto node=MakeNode(); AddInts(node,attr.first,attr.second); ge::op::FusedMultiConv2d dst("invalid");
        EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node,dst),domi::FAILED)<<attr.first;
    }
}
TEST(FusedMultiConv2dOnnxPlugin, RequiresOnlyBiasMaskAndRejectsOldNames)
{
    auto missing=MakeNode(); missing.clear_attribute(); ge::op::FusedMultiConv2d dst("missing");
    EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&missing,dst),domi::FAILED);
    for (const auto* name:{"kernel_size","relu","fixed_shift","a16w8_shift"}) {
        auto node=MakeNode(); AddInts(node,name,{1,1}); ge::op::FusedMultiConv2d old("old");
        EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node,old),domi::FAILED)<<name;
    }
}
TEST(FusedMultiConv2dOnnxPlugin, DtypeAndAttributeTypesAreChecked)
{
    for (int64_t value:{int64_t{-1},int64_t{1},int64_t{2},int64_t{0},int64_t{3}}) {
        auto node=MakeNode(); auto* a=node.add_attribute(); a->set_name("dtype");
        a->set_type(ge::onnx::AttributeProto::INT); a->set_i(value); ge::op::FusedMultiConv2d dst("dtype");
        EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node,dst),value==-1||value==1||value==2?domi::SUCCESS:domi::FAILED);
    }
    auto node=MakeNode(); auto* a=node.add_attribute(); a->set_name("groups");
    a->set_type(ge::onnx::AttributeProto::INT); a->set_i(1); ge::op::FusedMultiConv2d dst("scalar");
    EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node,dst),domi::FAILED);
}
TEST(FusedMultiConv2dOnnxPlugin, RejectsDuplicateAttributesAndMissingListInstances)
{
    auto node=MakeNode(); AddInts(node,"bias_mask",{0,0}); ge::op::FusedMultiConv2d dst("duplicate");
    EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node,dst),domi::FAILED);
    node=MakeNode(); node.mutable_input()->RemoveLast(); ge::op::FusedMultiConv2d shortNode("short");
    EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node,shortNode),domi::FAILED);
}

TEST(FusedMultiConv2dOnnxPlugin, MappedEnumsAcceptExplicitZeroListsAndRejectEachLayerModes)
{
    for (const char* name : {"data_format", "round_mode", "pad_mode"}) {
        auto node = MakeNode(); AddInts(node, name, {0,0}); ge::op::FusedMultiConv2d dst("enum_zero");
        ASSERT_EQ(domi::ParseParamsFusedMultiConv2d(&node, dst), domi::SUCCESS);
        EXPECT_EQ(GetInts(dst, name), (std::vector<int64_t>{0,0}));
        const int maxCode = std::string(name) == "pad_mode" ? 5 : 1;
        for (int code = -1; code <= maxCode + 1; ++code) {
            if (code == 0) { continue; }
            for (size_t layer = 0; layer < 2; ++layer) {
                auto bad = MakeNode(); std::vector<int64_t> values{0,0}; values[layer] = code;
                AddInts(bad, name, values); ge::op::FusedMultiConv2d rejected("enum_mode");
                EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&bad, rejected), domi::FAILED) << name << " code=" << code;
            }
        }
        for (auto values : {std::vector<int64_t>{}, {0}, {0,0,0}}) {
            auto bad = MakeNode(); AddInts(bad, name, values); ge::op::FusedMultiConv2d rejected("enum_length");
            EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&bad, rejected), domi::FAILED) << name;
        }
    }
}

TEST(FusedMultiConv2dOnnxPlugin, MappedEnumsRejectLegacyStringsAndScalarIntegers)
{
    const std::pair<const char*, const char*> attrs[] = {
        {"data_format", "NCHW"}, {"round_mode", "rint"}, {"pad_mode", "SPECIFIC"}};
    for (const auto& attr : attrs) {
        for (bool asString : {true, false}) {
            auto node = MakeNode(); auto* value = node.add_attribute(); value->set_name(attr.first);
            if (asString) { value->set_type(ge::onnx::AttributeProto::STRING); value->set_s(attr.second); }
            else { value->set_type(ge::onnx::AttributeProto::INT); value->set_i(0); }
            ge::op::FusedMultiConv2d dst("enum_type");
            EXPECT_EQ(domi::ParseParamsFusedMultiConv2d(&node, dst), domi::FAILED) << attr.first;
        }
    }
}
