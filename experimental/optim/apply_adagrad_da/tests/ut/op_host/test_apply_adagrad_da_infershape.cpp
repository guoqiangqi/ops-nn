/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file test_apply_adagrad_da_infershape.cpp
 * \brief ApplyAdagradDA InferShape UT（迭代一：核心路径 + 基础异常）
 *
 * 输入: var / ga / gsa / grad（4 tensor，shape 必须全部一致）
 * Attr: lr / l1 / l2 / global_step（不参与 shape 推导）
 * 输出: var_out / ga_out / gsa_out（shape = var shape）
 *
 * 覆盖：
 *   S_001  基础 2D shape   → SUCCESS
 *   S_002  1D shape        → SUCCESS
 *   S_003  4D shape        → SUCCESS
 *   S_004  动态 shape（含 -1） → SUCCESS
 *   S_005  ga shape != var → FAIL
 *   S_006  gsa shape != var → FAIL
 *   S_007  grad shape != var → FAIL
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace ApplyAdagradDAUT {

using namespace gert;

class ApplyAdagradDAInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ApplyAdagradDAInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ApplyAdagradDAInfershape TearDown" << std::endl;
    }
};

// 4 个输入 shape 全部相同 + 3 个输出
static InfershapeContextPara MakeInfershapePara(const gert::StorageShape& shape)
{
    std::vector<InfershapeContextPara::TensorDescription> inputs;
    inputs.emplace_back(shape, ge::DT_FLOAT, ge::FORMAT_ND);  // var
    inputs.emplace_back(shape, ge::DT_FLOAT, ge::FORMAT_ND);  // ga
    inputs.emplace_back(shape, ge::DT_FLOAT, ge::FORMAT_ND);  // gsa
    inputs.emplace_back(shape, ge::DT_FLOAT, ge::FORMAT_ND);  // grad

    gert::StorageShape outShape({}, {});
    std::vector<InfershapeContextPara::TensorDescription> outputs;
    outputs.emplace_back(outShape, ge::DT_FLOAT, ge::FORMAT_ND);  // var_out
    outputs.emplace_back(outShape, ge::DT_FLOAT, ge::FORMAT_ND);  // ga_out
    outputs.emplace_back(outShape, ge::DT_FLOAT, ge::FORMAT_ND);  // gsa_out

    return InfershapeContextPara("ApplyAdagradDA", inputs, outputs);
}

// 自定义各 tensor shape（用于异常用例）
static InfershapeContextPara MakeInfershapeParaCustom(
    const gert::StorageShape& varShape,
    const gert::StorageShape& gaShape,
    const gert::StorageShape& gsaShape,
    const gert::StorageShape& gradShape)
{
    std::vector<InfershapeContextPara::TensorDescription> inputs;
    inputs.emplace_back(varShape,  ge::DT_FLOAT, ge::FORMAT_ND);
    inputs.emplace_back(gaShape,   ge::DT_FLOAT, ge::FORMAT_ND);
    inputs.emplace_back(gsaShape,  ge::DT_FLOAT, ge::FORMAT_ND);
    inputs.emplace_back(gradShape, ge::DT_FLOAT, ge::FORMAT_ND);

    gert::StorageShape outShape({}, {});
    std::vector<InfershapeContextPara::TensorDescription> outputs;
    outputs.emplace_back(outShape, ge::DT_FLOAT, ge::FORMAT_ND);
    outputs.emplace_back(outShape, ge::DT_FLOAT, ge::FORMAT_ND);
    outputs.emplace_back(outShape, ge::DT_FLOAT, ge::FORMAT_ND);

    return InfershapeContextPara("ApplyAdagradDA", inputs, outputs);
}

// S_001 基础 2D shape
TEST_F(ApplyAdagradDAInfershape, S001_Basic2DShape)
{
    gert::StorageShape shape({32, 64}, {32, 64});
    auto para = MakeInfershapePara(shape);
    std::vector<std::vector<int64_t>> expect = {
        {32, 64}, {32, 64}, {32, 64}
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}

// S_002 1D shape
TEST_F(ApplyAdagradDAInfershape, S002_1D_Shape)
{
    gert::StorageShape shape({1024}, {1024});
    auto para = MakeInfershapePara(shape);
    std::vector<std::vector<int64_t>> expect = {
        {1024}, {1024}, {1024}
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}

// S_003 4D shape
TEST_F(ApplyAdagradDAInfershape, S003_4D_Shape)
{
    gert::StorageShape shape({8, 4, 4, 4}, {8, 4, 4, 4});
    auto para = MakeInfershapePara(shape);
    std::vector<std::vector<int64_t>> expect = {
        {8, 4, 4, 4}, {8, 4, 4, 4}, {8, 4, 4, 4}
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}

// S_004 动态 shape
TEST_F(ApplyAdagradDAInfershape, S004_DynamicShape)
{
    gert::StorageShape shape({1, -1, -1, 32}, {1, -1, -1, 32});
    auto para = MakeInfershapePara(shape);
    std::vector<std::vector<int64_t>> expect = {
        {1, -1, -1, 32}, {1, -1, -1, 32}, {1, -1, -1, 32}
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}

// S_005 ga shape 与 var 不一致 → FAIL
TEST_F(ApplyAdagradDAInfershape, S005_Err_GaShape_Mismatch)
{
    gert::StorageShape varShape ({32, 4, 4, 4}, {32, 4, 4, 4});
    gert::StorageShape badShape ({32, 4, 4, 8}, {32, 4, 4, 8});
    auto para = MakeInfershapeParaCustom(varShape, badShape, varShape, varShape);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// S_006 gsa shape 与 var 不一致 → FAIL
TEST_F(ApplyAdagradDAInfershape, S006_Err_GsaShape_Mismatch)
{
    gert::StorageShape varShape ({16, 16}, {16, 16});
    gert::StorageShape badShape ({16, 32}, {16, 32});
    auto para = MakeInfershapeParaCustom(varShape, varShape, badShape, varShape);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// S_007 grad shape 与 var 不一致 → FAIL
TEST_F(ApplyAdagradDAInfershape, S007_Err_GradShape_Mismatch)
{
    gert::StorageShape varShape  ({1024}, {1024});
    gert::StorageShape badShape  ({512}, {512});
    auto para = MakeInfershapeParaCustom(varShape, varShape, varShape, badShape);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

}  // namespace ApplyAdagradDAUT
