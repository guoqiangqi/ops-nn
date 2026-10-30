// NVFP4 shape and dtype contract cases.
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef NVFP4_CONTRACT_CASES_H
#define NVFP4_CONTRACT_CASES_H

#include <cstdint>
#include <string>
#include <vector>

// These cases validate host shape/dtype contracts; tensor value semantics are covered by ST.
namespace {
struct Nvfp4HostCase {
    const char* id;
    std::vector<int64_t> shape, scaleShape;
    ge::DataType inputType, outputType, scaleType;
    int64_t axis, blockSize, scaleAlg;
    const char* roundMode;
    float maximum, low;
};
void CheckNvfp4Shape(const Nvfp4HostCase& c)
{
    ge::op::DynamicMxQuant op;
    ge::TensorDesc input(ge::Shape(c.shape), ge::FORMAT_ND, c.inputType);
    input.SetOriginShape(ge::Shape(c.shape));
    op.UpdateInputDesc("x", input);
    op.SetAttr("axis", c.axis);
    op.SetAttr("round_mode", std::string(c.roundMode));
    op.SetAttr("dst_type", static_cast<int64_t>(c.outputType));
    op.SetAttr("blocksize", c.blockSize);
    op.SetAttr("scale_alg", c.scaleAlg);
    op.SetAttr("dst_type_max", c.maximum);
    op.SetAttr("max_low_bound", c.low);
    Runtime2TestParam param{
        {"axis", "round_mode", "dst_type", "blocksize", "scale_alg", "dst_type_max", "max_low_bound"}, {}, {}};
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS) << c.id;
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), c.shape) << c.id;
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), c.scaleShape) << c.id;
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicMxQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    ge::DataType yType = ge::DT_UNDEFINED, scaleType = ge::DT_UNDEFINED;
    auto inputType = c.inputType;
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 2)
                      .NodeInputTd(0, c.inputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, c.outputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, c.scaleType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(c.axis)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(c.roundMode)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(c.outputType)},
                                  {"blocksize", Ops::NN::AnyValue::CreateFrom<int64_t>(c.blockSize)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(c.scaleAlg)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(c.maximum)},
                                  {"max_low_bound", Ops::NN::AnyValue::CreateFrom<float>(c.low)}})
                      .InputDataTypes({&inputType})
                      .OutputDataTypes({&yType, &scaleType})
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS) << c.id;
    EXPECT_EQ(context->GetInputDataType(0), c.inputType) << c.id;
    EXPECT_EQ(context->GetOutputDataType(0), c.outputType) << c.id;
    EXPECT_EQ(context->GetOutputDataType(1), c.scaleType) << c.id;
}

TEST(Nvfp4Contract, L0_F16_rint)
{
    CheckNvfp4Shape({"L0-F16-rint",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L0_F16_round)
{
    CheckNvfp4Shape({"L0-F16-round",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L0_F16_floor)
{
    CheckNvfp4Shape({"L0-F16-floor",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     3.0F});
}

TEST(Nvfp4Contract, L0_BF16_rint)
{
    CheckNvfp4Shape({"L0-BF16-rint",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L0_BF16_round)
{
    CheckNvfp4Shape({"L0-BF16-round",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L0_BF16_floor)
{
    CheckNvfp4Shape({"L0-BF16-floor",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     3.0F});
}

TEST(Nvfp4Contract, L0_K2)
{
    CheckNvfp4Shape({"L0-K2",
                     {1, 2},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L0_K14)
{
    CheckNvfp4Shape({"L0-K14",
                     {1, 14},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L0_K18)
{
    CheckNvfp4Shape({"L0-K18",
                     {1, 18},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L0_K34)
{
    CheckNvfp4Shape({"L0-K34",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L0_ZERO_rint)
{
    CheckNvfp4Shape({"L0-ZERO-rint",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     3.0F});
}

TEST(Nvfp4Contract, L0_ZERO_round)
{
    CheckNvfp4Shape({"L0-ZERO-round",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     3.0F});
}

TEST(Nvfp4Contract, L0_ZERO_floor)
{
    CheckNvfp4Shape({"L0-ZERO-floor",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     3.0F});
}

TEST(Nvfp4Contract, L0_INF)
{
    CheckNvfp4Shape({"L0-INF",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K2)
{
    CheckNvfp4Shape({"L1-K2",
                     {3, 2},
                     {3, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K14)
{
    CheckNvfp4Shape({"L1-K14",
                     {3, 14},
                     {3, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K16)
{
    CheckNvfp4Shape({"L1-K16",
                     {3, 16},
                     {3, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_K18)
{
    CheckNvfp4Shape({"L1-K18",
                     {3, 18},
                     {3, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_K30)
{
    CheckNvfp4Shape({"L1-K30",
                     {3, 30},
                     {3, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K32)
{
    CheckNvfp4Shape({"L1-K32",
                     {3, 32},
                     {3, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K34)
{
    CheckNvfp4Shape({"L1-K34",
                     {3, 34},
                     {3, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_K48)
{
    CheckNvfp4Shape({"L1-K48",
                     {3, 48},
                     {3, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_K64)
{
    CheckNvfp4Shape({"L1-K64",
                     {3, 64},
                     {3, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K254)
{
    CheckNvfp4Shape({"L1-K254",
                     {3, 254},
                     {3, 8, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K256)
{
    CheckNvfp4Shape({"L1-K256",
                     {3, 256},
                     {3, 8, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_K258)
{
    CheckNvfp4Shape({"L1-K258",
                     {3, 258},
                     {3, 9, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_K4096)
{
    CheckNvfp4Shape({"L1-K4096",
                     {3, 4096},
                     {3, 128, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_K4098)
{
    CheckNvfp4Shape({"L1-K4098",
                     {3, 4098},
                     {3, 129, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_MD)
{
    CheckNvfp4Shape({"L1-MD",
                     {2, 3, 34},
                     {2, 3, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     2,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_MDNEG)
{
    CheckNvfp4Shape({"L1-MDNEG",
                     {2, 3, 34},
                     {2, 3, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_MD64)
{
    CheckNvfp4Shape({"L1-MD64",
                     {4, 8, 64},
                     {4, 8, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     2,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_R1)
{
    CheckNvfp4Shape({"L1-R1",
                     {48},
                     {2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     0,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_R7)
{
    CheckNvfp4Shape({"L1-R7",
                     {1, 2, 1, 2, 1, 2, 18},
                     {1, 2, 1, 2, 1, 2, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     6,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TARGET_F16)
{
    CheckNvfp4Shape({"L1-TARGET-F16",
                     {256, 4096},
                     {256, 128, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TARGET_BF16)
{
    CheckNvfp4Shape({"L1-TARGET-BF16",
                     {256, 4096},
                     {256, 128, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_BIG)
{
    CheckNvfp4Shape({"L1-BIG",
                     {2, 1048578},
                     {2, 32769, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_DEFAULT)
{
    CheckNvfp4Shape({"L1-DEFAULT",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_STRIDE)
{
    CheckNvfp4Shape({"L1-STRIDE",
                     {2, 34},
                     {2, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_LB_LOW)
{
    CheckNvfp4Shape({"L1-LB-LOW",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_LB_EQUAL)
{
    CheckNvfp4Shape({"L1-LB-EQUAL",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     3.0F});
}

TEST(Nvfp4Contract, L1_LB_HIGH)
{
    CheckNvfp4Shape({"L1-LB-HIGH",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_N00_F16)
{
    CheckNvfp4Shape({"L1-N00-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N01_F16)
{
    CheckNvfp4Shape({"L1-N01-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N02_F16)
{
    CheckNvfp4Shape({"L1-N02-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N03_F16)
{
    CheckNvfp4Shape({"L1-N03-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N04_F16)
{
    CheckNvfp4Shape({"L1-N04-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N05_F16)
{
    CheckNvfp4Shape({"L1-N05-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N06_F16)
{
    CheckNvfp4Shape({"L1-N06-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N07_F16)
{
    CheckNvfp4Shape({"L1-N07-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N08_F16)
{
    CheckNvfp4Shape({"L1-N08-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N09_F16)
{
    CheckNvfp4Shape({"L1-N09-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N10_F16)
{
    CheckNvfp4Shape({"L1-N10-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N11_F16)
{
    CheckNvfp4Shape({"L1-N11-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N12_F16)
{
    CheckNvfp4Shape({"L1-N12-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N13_F16)
{
    CheckNvfp4Shape({"L1-N13-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N14_F16)
{
    CheckNvfp4Shape({"L1-N14-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N15_F16)
{
    CheckNvfp4Shape({"L1-N15-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N16_F16)
{
    CheckNvfp4Shape({"L1-N16-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_LAST_F16)
{
    CheckNvfp4Shape({"L1-POS-LAST-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_EVEN_F16)
{
    CheckNvfp4Shape({"L1-POS-EVEN-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_ODD_F16)
{
    CheckNvfp4Shape({"L1-POS-ODD-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_SCAT_F16)
{
    CheckNvfp4Shape({"L1-POS-SCAT-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_ALL_F16)
{
    CheckNvfp4Shape({"L1-TAIL-ALL-F16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_MIX_F16)
{
    CheckNvfp4Shape({"L1-TAIL-MIX-F16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_ZERO_F16)
{
    CheckNvfp4Shape({"L1-TAIL-ZERO-F16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_INF_F16)
{
    CheckNvfp4Shape({"L1-TAIL-INF-F16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_Z_PLUS_F16)
{
    CheckNvfp4Shape({"L1-Z-PLUS-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_Z_MINUS_F16)
{
    CheckNvfp4Shape({"L1-Z-MINUS-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_Z_NAN_F16)
{
    CheckNvfp4Shape({"L1-Z-NAN-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_INF_F16)
{
    CheckNvfp4Shape({"L1-INF-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_UNDER_F16)
{
    CheckNvfp4Shape({"L1-UNDER-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_RESCUE_F16)
{
    CheckNvfp4Shape({"L1-RESCUE-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_HALF_F16)
{
    CheckNvfp4Shape({"L1-HALF-F16",
                     {4, 48},
                     {4, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_SAT_F16)
{
    CheckNvfp4Shape({"L1-SAT-F16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_E2_F16_rint)
{
    CheckNvfp4Shape({"L1-E2-F16-rint",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_E2_F16_round)
{
    CheckNvfp4Shape({"L1-E2-F16-round",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_E2_F16_floor)
{
    CheckNvfp4Shape({"L1-E2-F16-floor",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_FLOOREDGE_F16)
{
    CheckNvfp4Shape({"L1-FLOOREDGE-F16",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     48.0F});
}

TEST(Nvfp4Contract, L1_N00_BF16)
{
    CheckNvfp4Shape({"L1-N00-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N01_BF16)
{
    CheckNvfp4Shape({"L1-N01-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N02_BF16)
{
    CheckNvfp4Shape({"L1-N02-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N03_BF16)
{
    CheckNvfp4Shape({"L1-N03-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N04_BF16)
{
    CheckNvfp4Shape({"L1-N04-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N05_BF16)
{
    CheckNvfp4Shape({"L1-N05-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N06_BF16)
{
    CheckNvfp4Shape({"L1-N06-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N07_BF16)
{
    CheckNvfp4Shape({"L1-N07-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N08_BF16)
{
    CheckNvfp4Shape({"L1-N08-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N09_BF16)
{
    CheckNvfp4Shape({"L1-N09-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N10_BF16)
{
    CheckNvfp4Shape({"L1-N10-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N11_BF16)
{
    CheckNvfp4Shape({"L1-N11-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N12_BF16)
{
    CheckNvfp4Shape({"L1-N12-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N13_BF16)
{
    CheckNvfp4Shape({"L1-N13-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N14_BF16)
{
    CheckNvfp4Shape({"L1-N14-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N15_BF16)
{
    CheckNvfp4Shape({"L1-N15-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_N16_BF16)
{
    CheckNvfp4Shape({"L1-N16-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_LAST_BF16)
{
    CheckNvfp4Shape({"L1-POS-LAST-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_EVEN_BF16)
{
    CheckNvfp4Shape({"L1-POS-EVEN-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_ODD_BF16)
{
    CheckNvfp4Shape({"L1-POS-ODD-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_POS_SCAT_BF16)
{
    CheckNvfp4Shape({"L1-POS-SCAT-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_ALL_BF16)
{
    CheckNvfp4Shape({"L1-TAIL-ALL-BF16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_MIX_BF16)
{
    CheckNvfp4Shape({"L1-TAIL-MIX-BF16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_ZERO_BF16)
{
    CheckNvfp4Shape({"L1-TAIL-ZERO-BF16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_TAIL_INF_BF16)
{
    CheckNvfp4Shape({"L1-TAIL-INF-BF16",
                     {1, 34},
                     {1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_Z_PLUS_BF16)
{
    CheckNvfp4Shape({"L1-Z-PLUS-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_Z_MINUS_BF16)
{
    CheckNvfp4Shape({"L1-Z-MINUS-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_Z_NAN_BF16)
{
    CheckNvfp4Shape({"L1-Z-NAN-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     6.0F});
}

TEST(Nvfp4Contract, L1_INF_BF16)
{
    CheckNvfp4Shape({"L1-INF-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_UNDER_BF16)
{
    CheckNvfp4Shape({"L1-UNDER-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_RESCUE_BF16)
{
    CheckNvfp4Shape({"L1-RESCUE-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.5F});
}

TEST(Nvfp4Contract, L1_HALF_BF16)
{
    CheckNvfp4Shape({"L1-HALF-BF16",
                     {4, 48},
                     {4, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_SAT_BF16)
{
    CheckNvfp4Shape({"L1-SAT-BF16",
                     {1, 16},
                     {1, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_E2_BF16_rint)
{
    CheckNvfp4Shape({"L1-E2-BF16-rint",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_E2_BF16_round)
{
    CheckNvfp4Shape({"L1-E2-BF16-round",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_E2_BF16_floor)
{
    CheckNvfp4Shape({"L1-E2-BF16-floor",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_FLOOREDGE_BF16)
{
    CheckNvfp4Shape({"L1-FLOOREDGE-BF16",
                     {7, 16},
                     {7, 1, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "floor",
                     0.0F,
                     48.0F});
}

TEST(Nvfp4Contract, L1_OLD_A0_F4)
{
    CheckNvfp4Shape({"L1-OLD-A0-F4",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     0,
                     "floor",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A0_E1)
{
    CheckNvfp4Shape({"L1-OLD-A0-E1",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E1M2,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     0,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A0_F8)
{
    CheckNvfp4Shape({"L1-OLD-A0-F8",
                     {2, 192},
                     {2, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     64,
                     0,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A1_ZERO)
{
    CheckNvfp4Shape({"L1-OLD-A1-ZERO",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     1,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A1_LB)
{
    CheckNvfp4Shape({"L1-OLD-A1-LB",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT8_E5M2,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     1,
                     "rint",
                     0.0F,
                     16.0F});
}

TEST(Nvfp4Contract, L1_OLD_A2_D0)
{
    CheckNvfp4Shape({"L1-OLD-A2-D0",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     2,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A2_D6)
{
    CheckNvfp4Shape({"L1-OLD-A2-D6",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     2,
                     "round",
                     6.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A2_D7)
{
    CheckNvfp4Shape({"L1-OLD-A2-D7",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     2,
                     "floor",
                     7.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A2_D8)
{
    CheckNvfp4Shape({"L1-OLD-A2-D8",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     2,
                     "rint",
                     8.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_OLD_A2_D12)
{
    CheckNvfp4Shape({"L1-OLD-A2-D12",
                     {2, 96},
                     {2, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -1,
                     32,
                     2,
                     "rint",
                     12.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_CSV_1)
{
    CheckNvfp4Shape({"L1-CSV-1",
                     {1, 6011, 1, 47, 2},
                     {1, 6011, 1, 47, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E1M2,
                     ge::DT_FLOAT8_E8M0,
                     -3,
                     32,
                     0,
                     "round",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_CSV_2)
{
    CheckNvfp4Shape({"L1-CSV-2",
                     {197, 2},
                     {1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT8_E5M2,
                     ge::DT_FLOAT8_E8M0,
                     0,
                     224,
                     1,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_CSV_3)
{
    CheckNvfp4Shape({"L1-CSV-3",
                     {2, 2, 78, 4, 222},
                     {1, 2, 78, 4, 222, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E8M0,
                     -5,
                     32,
                     0,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_CSV_4)
{
    CheckNvfp4Shape({"L1-CSV-4",
                     {6216, 64},
                     {49, 64, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT8_E5M2,
                     ge::DT_FLOAT8_E8M0,
                     0,
                     64,
                     0,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_CSV_5)
{
    CheckNvfp4Shape({"L1-CSV-5",
                     {1, 1, 1, 392, 456, 1, 2},
                     {1, 1, 1, 392, 456, 1, 2, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT8_E5M2,
                     ge::DT_FLOAT8_E8M0,
                     0,
                     128,
                     0,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L2_EMPTY_PREFIX)
{
    CheckNvfp4Shape({"L2-EMPTY-PREFIX",
                     {0, 16},
                     {0, 1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L2_EMPTY_K)
{
    CheckNvfp4Shape({"L2-EMPTY-K",
                     {2, 0},
                     {2, 0, 2},
                     ge::DT_BF16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_GRAPH_DYNK)
{
    CheckNvfp4Shape({"L1-GRAPH-DYNK",
                     {2, -1},
                     {2, -1, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_GRAPH_DYNPREFIX)
{
    CheckNvfp4Shape({"L1-GRAPH-DYNPREFIX",
                     {-1, 34},
                     {-1, 2, 2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

TEST(Nvfp4Contract, L1_GRAPH_DYNRANK)
{
    CheckNvfp4Shape({"L1-GRAPH-DYNRANK",
                     {-2},
                     {-2},
                     ge::DT_FLOAT16,
                     ge::DT_FLOAT4_E2M1,
                     ge::DT_FLOAT8_E4M3FN,
                     -1,
                     16,
                     3,
                     "rint",
                     0.0F,
                     0.0F});
}

} // namespace
#endif
