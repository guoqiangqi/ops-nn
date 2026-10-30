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

#include "infershape_case_executor.h"

class FusedmatmulgeluInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedmatmulgeluInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FusedmatmulgeluInfershape TearDown" << std::endl; }
};

TEST_F(FusedmatmulgeluInfershape, fusedmatmulgelu_infershape_test_bf16)
{
    gert::InfershapeContextPara infershapeContextPara("FusedMatmulGelu",
                                                      {

                                                      },
                                                      {

                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {

    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(FusedmatmulgeluInfershape, fusedmatmulgelu_infershape_test_float16)
{
    gert::InfershapeContextPara infershapeContextPara("FusedMatmulGelu",
                                                      {

                                                      },
                                                      {

                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {

    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
