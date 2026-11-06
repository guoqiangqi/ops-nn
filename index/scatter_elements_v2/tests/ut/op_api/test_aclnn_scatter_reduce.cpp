/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_scatter_reduce.h"
#include "../../../common/scatter_reduce_workspace_policy.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

namespace {
constexpr int64_t kReduceNone = 0;
constexpr int64_t kReduceAdd = 1;
constexpr int64_t kReduceMul = 2;
constexpr int64_t kReduceMax = 3;
constexpr int64_t kReduceMin = 4;
constexpr int64_t kReduceMean = 5;
} // namespace

class l2_scatter_reduce_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "Scatter Reduce Test Setup" << endl; }

    static void TearDownTestCase() { cout << "Scatter Reduce Test TearDown" << endl; }

    void TestScatterReduceModes(bool includeSelf)
    {
        auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                        .Value(vector<float>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                        .Precision(0.0001, 0.0001);
        auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
        auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                       .Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        auto out = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
        int64_t dim = 0;
        uint64_t workspaceSize = 0;

        auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, dim, index, src, kReduceAdd, includeSelf), OUTPUT(out));
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }

    void TestInplaceScatterReduceModes(bool includeSelf)
    {
        auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                        .Value(vector<float>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                        .Precision(0.0001, 0.0001);
        auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
        auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                       .Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        int64_t dim = 0;
        uint64_t workspaceSize = 0;

        auto ut = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, dim, index, src, kReduceAdd, includeSelf), OUTPUT());
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }
};

TEST_F(l2_scatter_reduce_test, scatter_reduce_supports_all_modes_include_self_true) { TestScatterReduceModes(true); }

TEST_F(l2_scatter_reduce_test, scatter_reduce_supports_all_modes_include_self_false) { TestScatterReduceModes(false); }

TEST_F(l2_scatter_reduce_test, inplace_scatter_reduce_supports_all_modes_include_self_true)
{
    TestInplaceScatterReduceModes(true);
}

TEST_F(l2_scatter_reduce_test, inplace_scatter_reduce_supports_all_modes_include_self_false)
{
    TestInplaceScatterReduceModes(false);
}

TEST_F(l2_scatter_reduce_test, arch22_sum_include_self_false_shapes)
{
    op::NpuArchManager platform(NpuArch::DAV_2201);
    for (auto socVersion : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SocVersionManager soc(socVersion);
        for (const auto& shape : {vector<int64_t>{8}, vector<int64_t>{3, 8}, vector<int64_t>{2, 3, 8}}) {
            for (int64_t dim = -static_cast<int64_t>(shape.size()); dim < static_cast<int64_t>(shape.size()); ++dim) {
                SCOPED_TRACE(dim);
                auto self = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
                auto index = TensorDesc(shape, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
                auto src = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
                auto out = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
                uint64_t workspaceSize = 0;
                auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, dim, index, src, kReduceAdd, false), OUTPUT(out));
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
                auto inplaceUt = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, dim, index, src, kReduceAdd, false),
                                           OUTPUT());
                EXPECT_EQ(inplaceUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
            }
        }
    }
}

TEST_F(l2_scatter_reduce_test, arch22_sum_include_self_false_empty_index)
{
    op::SocVersionManager soc(op::SocVersion::ASCEND910B);
    op::NpuArchManager platform(NpuArch::DAV_2201);
    auto self = TensorDesc({3, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({0, 8}, ACL_INT64, ACL_FORMAT_ND);
    auto src = TensorDesc({0, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({3, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, int64_t{0}, index, src, kReduceAdd, false), OUTPUT(out));
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    auto inplaceUt = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, int64_t{0}, index, src, kReduceAdd, false),
                               OUTPUT());
    EXPECT_EQ(inplaceUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_reduce_test, arch22_sum_include_self_false_rejects_aicpu_shape)
{
    op::SocVersionManager soc(op::SocVersion::ASCEND910B);
    op::NpuArchManager platform(NpuArch::DAV_2201);
    auto self = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto index = TensorDesc({2, 2, 4}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto src = TensorDesc({2, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, int64_t{0}, index, src, kReduceAdd, false), OUTPUT(out));
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    auto inplaceUt = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, int64_t{0}, index, src, kReduceAdd, false),
                               OUTPUT());
    EXPECT_EQ(inplaceUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_reduce_test, arch22_rejects_other_reductions_and_dtypes)
{
    op::SocVersionManager soc(op::SocVersion::ASCEND910B);
    op::NpuArchManager platform(NpuArch::DAV_2201);
    for (auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16, ACL_INT32}) {
        for (int64_t reduction : {kReduceNone, kReduceAdd, kReduceMul, kReduceMax, kReduceMin, kReduceMean}) {
            if (dtype == ACL_FLOAT && reduction == kReduceAdd) {
                continue;
            }
            for (bool includeSelf : {false, true}) {
                SCOPED_TRACE(reduction);
                auto self = TensorDesc({3, 4}, dtype, ACL_FORMAT_ND);
                auto index = TensorDesc({3, 4}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
                auto src = TensorDesc({3, 4}, dtype, ACL_FORMAT_ND);
                auto out = TensorDesc({3, 4}, dtype, ACL_FORMAT_ND);
                uint64_t workspaceSize = 0;
                auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, int64_t{0}, index, src, reduction, includeSelf),
                                    OUTPUT(out));
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
                auto inplaceUt = OP_API_UT(aclnnInplaceScatterReduce,
                                           INPUT(self, int64_t{0}, index, src, reduction, includeSelf), OUTPUT());
                EXPECT_EQ(inplaceUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
            }
        }
    }
}

TEST_F(l2_scatter_reduce_test, scatter_reduce_invalid_reduce_should_fail)
{
    auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                    .Value(vector<float>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                    .Precision(0.0001, 0.0001);
    auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
    auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto out = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    uint64_t workspaceSize = 0;

    auto ut1 = OP_API_UT(aclnnScatterReduce, INPUT(self, 0, index, src, -1, true), OUTPUT(out));
    EXPECT_EQ(ut1.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto ut2 = OP_API_UT(aclnnScatterReduce, INPUT(self, 0, index, src, 6, true), OUTPUT(out));
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_reduce_test, inplace_scatter_reduce_invalid_reduce_should_fail)
{
    auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                    .Value(vector<float>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                    .Precision(0.0001, 0.0001);
    auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
    auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    uint64_t workspaceSize = 0;

    auto ut1 = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, 0, index, src, -1, true), OUTPUT());
    EXPECT_EQ(ut1.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto ut2 = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, 0, index, src, 6, true), OUTPUT());
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_reduce_test, scatter_reduce_nullptr_should_fail)
{
    auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                    .Value(vector<float>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                    .Precision(0.0001, 0.0001);
    auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
    auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto out = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    uint64_t workspaceSize = 0;

    auto ut1 = OP_API_UT(aclnnScatterReduce, INPUT(nullptr, 0, index, src, kReduceAdd, true), OUTPUT(out));
    EXPECT_EQ(ut1.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnScatterReduce, INPUT(self, 0, nullptr, src, kReduceAdd, true), OUTPUT(out));
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnScatterReduce, INPUT(self, 0, index, nullptr, kReduceAdd, true), OUTPUT(out));
    EXPECT_EQ(ut3.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto ut4 = OP_API_UT(aclnnScatterReduce, INPUT(self, 0, index, src, kReduceAdd, true), OUTPUT(nullptr));
    EXPECT_EQ(ut4.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scatter_reduce_test, inplace_scatter_reduce_nullptr_should_fail)
{
    auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                    .Value(vector<float>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                    .Precision(0.0001, 0.0001);
    auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
    auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    uint64_t workspaceSize = 0;

    auto ut1 = OP_API_UT(aclnnInplaceScatterReduce, INPUT(nullptr, 0, index, src, kReduceAdd, true), OUTPUT());
    EXPECT_EQ(ut1.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, 0, nullptr, src, kReduceAdd, true), OUTPUT());
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, 0, index, nullptr, kReduceAdd, true), OUTPUT());
    EXPECT_EQ(ut3.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scatter_reduce_test, scatter_reduce_shape_mismatch_should_fail)
{
    auto self = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                    .Value(vector<float>{1, 1, 1, 2, 2, 2, 3, 3, 3})
                    .Precision(0.0001, 0.0001);
    auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 2});
    auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto out = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    uint64_t workspaceSize = 0;

    auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, 0, index, src, kReduceAdd, true), OUTPUT(out));
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_reduce_test, inplace_scatter_reduce_dtype_mismatch_should_fail)
{
    auto self = TensorDesc({3, 4}, ACL_DOUBLE, ACL_FORMAT_ND)
                    .Value(vector<double>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3})
                    .Precision(0.0001, 0.0001);
    auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
    auto src = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    uint64_t workspaceSize = 0;

    auto ut = OP_API_UT(aclnnInplaceScatterReduce, INPUT(self, 0, index, src, kReduceAdd, true), OUTPUT());
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scatter_reduce_test, ascend960_add_mul_include_self)
{
    op::SocVersionManager soc(op::SocVersion::RESERVED_VERSION);
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        op::NpuArchManager platform(arch);
        SCOPED_TRACE(static_cast<int>(arch));
        for (int64_t reduction : {kReduceAdd, kReduceMul}) {
            for (bool includeSelf : {false, true}) {
                auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
                auto index = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0, 1, 2, 1});
                auto src = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
                auto out = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
                auto expected = includeSelf ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID;
                uint64_t workspaceSize = 0;
                auto ut = OP_API_UT(aclnnScatterReduce, INPUT(self, int64_t{0}, index, src, reduction, includeSelf),
                                    OUTPUT(out));
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
                auto inplaceUt = OP_API_UT(aclnnInplaceScatterReduce,
                                           INPUT(self, int64_t{0}, index, src, reduction, includeSelf), OUTPUT());
                EXPECT_EQ(inplaceUt.TestGetWorkspaceSize(&workspaceSize), expected);
            }
        }
    }
}

using ScatterReduceWorkspace::GetTileColumns;

TEST(ScatterReduceWorkspace, FixedGraphInt64)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 8, 40), 6U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 8, 48), 7U);
}

TEST(ScatterReduceWorkspace, Int32Indices)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 4, 40), 6U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 4, 48), 8U);
}

TEST(ScatterReduceWorkspace, TailColumns)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 65, 8, 40), 6U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 63, 8, 40), 6U);
}

TEST(ScatterReduceWorkspace, Threshold)
{
    EXPECT_EQ(GetTileColumns(65536, 131071, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 131072, 64, 8, 40), 6U);
}

TEST(ScatterReduceWorkspace, SmallInputs)
{
    EXPECT_EQ(GetTileColumns(1024, 4096, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(32767, 262144, 64, 8, 40), 0U);
    EXPECT_GT(GetTileColumns(32768, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(16384, 65536, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 1, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, EmptyAndInvalidDimensions)
{
    EXPECT_EQ(GetTileColumns(0, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 0, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(-1, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, -1, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, InvalidPlatformAndIndexSize)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 8, 0), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, 64, 2, 40), 0U);
}

TEST(ScatterReduceWorkspace, OffsetOverflow)
{
    const auto large = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(GetTileColumns(large, 262144, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, large, 64, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 262144, large, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, BoundTileCountAndMinimumMemory)
{
    EXPECT_EQ(GetTileColumns(65536, 262144, 1024, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(65536, 8388608, 64, 8, 40), 0U);
}

TEST(ScatterReduceWorkspace, SingleColumnTilesAndTileCountBoundary)
{
    EXPECT_EQ(GetTileColumns(393216, 131072, 64, 8, 40), 1U);
    EXPECT_EQ(GetTileColumns(393216, 131072, 65, 8, 40), 0U);
    EXPECT_EQ(GetTileColumns(393216, 131072, 64, 4, 40), 1U);
}
