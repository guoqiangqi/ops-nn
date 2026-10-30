// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef NVFP4_WHITEBOX_CASES_H
#define NVFP4_WHITEBOX_CASES_H

// Included after nvfp4_contract_cases.h: use the existing real inference helpers.
namespace {
struct Nvfp4InvalidShapeCase {
    const char* id;
    std::vector<int64_t> shape;
    int64_t axis;
    int64_t blockSize;
};

class Nvfp4InvalidShape : public testing::TestWithParam<Nvfp4InvalidShapeCase> {};
TEST_P(Nvfp4InvalidShape, RejectsInvalidContract)
{
    const auto& c = GetParam();
    ge::op::DynamicMxQuant op;
    ge::TensorDesc input(ge::Shape(c.shape), ge::FORMAT_ND, ge::DT_FLOAT16);
    input.SetOriginShape(ge::Shape(c.shape));
    op.UpdateInputDesc("x", input);
    op.SetAttr("axis", c.axis);
    op.SetAttr("round_mode", std::string("rint"));
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_FLOAT4_E2M1));
    op.SetAttr("blocksize", c.blockSize);
    op.SetAttr("scale_alg", int64_t(3));
    op.SetAttr("dst_type_max", 0.0F);
    op.SetAttr("max_low_bound", 0.0F);
    Runtime2TestParam param{
        {"axis", "round_mode", "dst_type", "blocksize", "scale_alg", "dst_type_max", "max_low_bound"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED) << c.id;
}
INSTANTIATE_TEST_SUITE_P(Nvfp4Whitebox, Nvfp4InvalidShape,
                         testing::Values(Nvfp4InvalidShapeCase{"RankZero", {}, -1, 16},
                                         Nvfp4InvalidShapeCase{"RankEight", {1, 1, 1, 1, 1, 1, 1, 16}, -1, 16},
                                         Nvfp4InvalidShapeCase{"AxisHigh", {2, 16}, 2, 16},
                                         Nvfp4InvalidShapeCase{"AxisLow", {2, 16}, -3, 16},
                                         Nvfp4InvalidShapeCase{"RankOneAxisHigh", {16}, 1, 16},
                                         Nvfp4InvalidShapeCase{"RankOneAxisLow", {16}, -2, 16},
                                         Nvfp4InvalidShapeCase{"NotTail", {2, 16}, 0, 16},
                                         Nvfp4InvalidShapeCase{"NegativeNotTail", {2, 16}, -2, 16},
                                         Nvfp4InvalidShapeCase{"DynamicNotTail", {2, -1}, 0, 16},
                                         Nvfp4InvalidShapeCase{"OddKnownTail", {2, 17}, -1, 16},
                                         Nvfp4InvalidShapeCase{"BlockZero", {2, 16}, -1, 0},
                                         Nvfp4InvalidShapeCase{"BlockNegative", {2, 16}, -1, -16},
                                         Nvfp4InvalidShapeCase{"BlockWrong", {2, 16}, -1, 32}),
                         [](const testing::TestParamInfo<Nvfp4InvalidShapeCase>& info) { return info.param.id; });

struct Nvfp4InvalidTypeCase {
    const char* id;
    ge::DataType inputType;
    ge::DataType outputType;
};
class Nvfp4InvalidType : public testing::TestWithParam<Nvfp4InvalidTypeCase> {};
TEST_P(Nvfp4InvalidType, RejectsInvalidContract)
{
    const auto& c = GetParam();
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicMxQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto inputType = c.inputType;
    ge::DataType yType = ge::DT_UNDEFINED, scaleType = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 2)
                      .NodeInputTd(0, c.inputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, c.outputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(c.outputType)},
                                  {"blocksize", Ops::NN::AnyValue::CreateFrom<int64_t>(16)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .InputDataTypes({&inputType})
                      .OutputDataTypes({&yType, &scaleType})
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_FAILED) << c.id;
}
INSTANTIATE_TEST_SUITE_P(Nvfp4Whitebox, Nvfp4InvalidType,
                         testing::Values(Nvfp4InvalidTypeCase{"Fp32", ge::DT_FLOAT, ge::DT_FLOAT4_E2M1},
                                         Nvfp4InvalidTypeCase{"Int32", ge::DT_INT32, ge::DT_FLOAT4_E2M1},
                                         Nvfp4InvalidTypeCase{"Uint8", ge::DT_UINT8, ge::DT_FLOAT4_E2M1},
                                         Nvfp4InvalidTypeCase{"UndefinedInput", ge::DT_UNDEFINED, ge::DT_FLOAT4_E2M1},
                                         Nvfp4InvalidTypeCase{"E1m2", ge::DT_FLOAT16, ge::DT_FLOAT4_E1M2},
                                         Nvfp4InvalidTypeCase{"E4m3", ge::DT_BF16, ge::DT_FLOAT8_E4M3FN},
                                         Nvfp4InvalidTypeCase{"E5m2", ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2},
                                         Nvfp4InvalidTypeCase{"UnsupportedDst", ge::DT_FLOAT16, ge::DT_FLOAT}),
                         [](const testing::TestParamInfo<Nvfp4InvalidTypeCase>& info) { return info.param.id; });

TEST(Nvfp4Whitebox, DynamicPrefixAndTail)
{
    CheckNvfp4Shape({"WB-DynamicPrefixAndTail",
                     {-1, 3, -1},
                     {-1, 3, -1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     2,
                     16,
                     3,
                     "rint",
                     0,
                     0});
}
TEST(Nvfp4Whitebox, FourBlockBoundary)
{
    CheckNvfp4Shape({"WB-FourBlockBoundary",
                     {57, 64},
                     {57, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0,
                     0});
}
TEST(Nvfp4Whitebox, SecondTileOddScale)
{
    CheckNvfp4Shape({"WB-SecondTileOddScale",
                     {113, 258},
                     {113, 9, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     1,
                     16,
                     3,
                     "round",
                     0,
                     3});
}
} // namespace
#endif
