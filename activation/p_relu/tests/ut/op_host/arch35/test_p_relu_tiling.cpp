/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_tiling_registry.h"
#include "nonlinear_fuc_ops.h"
#include "array_ops.h"
#include "common_unittest.h"
#include "array_ops.h"
#include "prelu.h"

using namespace std;

class PReluTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "PReluTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "PReluTilingTest TearDown" << std::endl;
    }
};

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int32_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int32_t)) {
        memcpy(&tmp, data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }
    return result;
}

using namespace ge;
#include "common/utils/ut_op_util.h"
using namespace ut_util;

static void run_case(
    std::vector<int64_t> input_shape_0, std::vector<int64_t> input_shape_1, const ge::Format& src_format,
    std::string expect_tiling, std::string case_name)
{
    auto opParas = op::PRelu("PRelu");
    std::string compile_info =
        R"({"_is_pure_elewise": false, "is_unknown_rank": true,
      "broadcast_weight_shape": [1], "_fusion_index": [[0]], "push_status": 1, "_pattern": "Broadcast",
      "_only_const_tiling" : false, "_is_const_shapes" : false,"_support_broadcast" : true,
      "_use_special_pattern" : false,"_support_absorbable_broadcast" : false, "_unknown_rank" : false,
      "_has_all_unknown" : false, "_ub_factor_align": 128,
      "_base_info": {"000": [32, 2, 31728, 15856]}, "_elewise_vars": {"0": [10000, 20000, 30000]},
      "_vars": {"0": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"]},
      "_normal_vars": {"0": ["_dim_0_0", "_block_factor_0", "_ub_factor_0"]},
      "_attr_vars": {"0": []}, "_custom_vars": {"0": []}})";

    TENSOR_INPUT_WITH_SHAPE(opParas, x, input_shape_0, ge::DT_FLOAT16, src_format, {});
    TENSOR_INPUT_WITH_SHAPE(opParas, weight, input_shape_1, ge::DT_FLOAT16, src_format, {});
    TENSOR_OUTPUT_WITH_SHAPE(opParas, y, input_shape_0, ge::DT_FLOAT16, src_format, {});

    // do tilling, get runInfo

    std::unique_ptr<uint8_t[]> tilingdata;
    optiling::PReluCompileInfo info;
    EXPECT_EQ(TilingParseTest("PRelu", compile_info, &info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(TilingTest(opParas, &info, tilingdata), ge::GRAPH_SUCCESS);
    gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
    ASSERT_NE(raw_tiling_data, nullptr);
    EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()), expect_tiling);
}

TEST_F(PReluTilingTest, is_unknown_rank_nc1hwco_test_1)
{
    std::vector<int64_t> input_0 = {3, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {3, 2, 1, 1, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NC1HWC0;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_nc1hwco_test_2)
{
    std::vector<int64_t> input_0 = {3, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NC1HWC0;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_nc1hwco_test_3)
{
    std::vector<int64_t> input_0 = {3, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {5, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NC1HWC0;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_ndc1hwco_test_1)
{
    std::vector<int64_t> input_0 = {3, 2, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {3, 2, 2, 1, 1, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NDC1HWC0;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_ndc1hwco_test_2)
{
    std::vector<int64_t> input_0 = {3, 2, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NDC1HWC0;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_ndc1hwco_test_3)
{
    std::vector<int64_t> input_0 = {3, 2, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {5, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NDC1HWC0;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_fractal_nz_test_1)
{
    std::vector<int64_t> input_0 = {3, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {1};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_FRACTAL_NZ;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_fractal_nz_test_2)
{
    std::vector<int64_t> input_0 = {3, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_FRACTAL_NZ;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_fractal_nz_test_3)
{
    std::vector<int64_t> input_0 = {3, 2, 4, 5, 16};
    std::vector<int64_t> input_1 = {5, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_FRACTAL_NZ;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_nhwc_test_1)
{
    std::vector<int64_t> input_0 = {3, 4, 5, 16};
    std::vector<int64_t> input_1 = {1};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NHWC;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_nhwc_test_2)
{
    std::vector<int64_t> input_0 = {3, 4, 5, 16};
    std::vector<int64_t> input_1 = {16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NHWC;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, is_unknown_rank_nhwc_test_3)
{
    std::vector<int64_t> input_0 = {3, 4, 5, 16};
    std::vector<int64_t> input_1 = {4, 5, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_NHWC;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, input_x_rank_num_two_test_1)
{
    std::vector<int64_t> input_0 = {2, 1};
    std::vector<int64_t> input_1 = {2};
    std::string expect_tiling = "2 1 2 ";
    const ge::Format format = ge::FORMAT_ND;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, input_x_rank_num_two_test_2)
{
    std::vector<int64_t> input_0 = {2, 16};
    std::vector<int64_t> input_1 = {16};
    std::string expect_tiling = "2 1 2 ";
    const ge::Format format = ge::FORMAT_ND;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}

TEST_F(PReluTilingTest, input_x_rank_num_two_test_3)
{
    std::vector<int64_t> input_0 = {3, 2, 16};
    std::vector<int64_t> input_1 = {2, 16};
    std::string expect_tiling = "3 1 3 ";
    const ge::Format format = ge::FORMAT_ND;
    run_case(input_0, input_1, format, expect_tiling, this->test_info_->name());
}
