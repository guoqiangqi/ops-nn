/**
 * \file test_foreach_div_scalar_infershape.cpp
 * \brief ForeachDivScalar InferShape UT tests (Iteration 1: core path)
 *
 * Tests cover:
 *   - Basic shape inference (output shape = input shape)
 *   - Multi-dimensional shape
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace ForeachDivScalarUT {

class ForeachDivScalarInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ForeachDivScalarInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ForeachDivScalarInfershape TearDown" << std::endl;
    }
};

// Test: Basic shape [1024] -> output shape [1024]
TEST_F(ForeachDivScalarInfershape, basic_shape_1024)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ForeachDivScalar",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},   // x (first tensor)
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},         // scalar
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},            // y (output, to be inferred)
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: Multi-dimensional shape [32, 4, 4, 4] -> output shape [32, 4, 4, 4]
TEST_F(ForeachDivScalarInfershape, multidim_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ForeachDivScalar",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 4, 4, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: 2D shape [64, 128]
TEST_F(ForeachDivScalarInfershape, shape_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ForeachDivScalar",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {64, 128},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

} // namespace ForeachDivScalarUT
