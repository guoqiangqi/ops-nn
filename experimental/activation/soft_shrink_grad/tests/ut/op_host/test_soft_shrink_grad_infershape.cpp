#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SoftShrinkGradInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "SoftShrinkGradInferShapeTest SetUp" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SoftShrinkGradInferShapeTest TearDown" << std::endl;
    }
};

TEST_F(SoftShrinkGradInferShapeTest, infershape_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftShrinkGrad",
        {
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftShrinkGradInferShapeTest, infershape_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftShrinkGrad",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftShrinkGradInferShapeTest, infershape_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftShrinkGrad",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 8, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SoftShrinkGradInferShapeTest, infershape_bf16_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SoftShrinkGrad",
        {
            {{{32, 64}, {32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{32, 64}, {32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
