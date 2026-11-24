/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_addcdiv_list.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {

// Phase-one tests do not execute kernels; non-contiguous data checks require ST.
class L2ForeachAddcdivListTest : public testing::TestWithParam<op::SocVersion> {
protected:
    void SetUp() override { versionManager_ = std::make_unique<op::SocVersionManager>(GetParam()); }

    void ExpectWorkspaceStatus(const TensorListDesc& x1, const TensorListDesc& x2, const TensorListDesc& x3,
                               const TensorDesc& scalars, const TensorListDesc& out, aclnnStatus expected)
    {
        auto ut = OP_API_UT(aclnnForeachAddcdivList, INPUT(x1, x2, x3, scalars), OUTPUT(out));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    }

    static aclnnStatus GetWorkspaceStatus(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                          const aclTensor* scalars, aclTensorList* out, uint64_t* workspaceSize)
    {
        aclOpExecutor* executor = nullptr;
        auto status = aclnnForeachAddcdivListGetWorkspaceSize(x1, x2, x3, scalars, out, workspaceSize, &executor);
        std::unique_ptr<aclOpExecutor> executorGuard(executor);
        return status;
    }

    // 构造包含 n 个 {2,4} ND Tensor 的原始 TensorList；nullLast 为 true 时最后一个元素为空指针。
    static std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> MakeRawList(size_t n, bool nullLast = false)
    {
        std::vector<const aclTensor*> items;
        for (size_t i = 0; i < n; i++) {
            if (nullLast && i == n - 1) {
                items.push_back(nullptr);
            } else {
                items.push_back(TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ToAclTypeRawPtr());
            }
        }
        return std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>(
            aclCreateTensorList(items.data(), items.size()), &aclDestroyTensorList);
    }

private:
    std::unique_ptr<op::SocVersionManager> versionManager_;
};

TEST_P(L2ForeachAddcdivListTest, supported_contiguous_dtypes)
{
    for (auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        auto x = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
        auto scalars = TensorDesc({1}, dtype, ACL_FORMAT_ND);
        ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars,
                              TensorListDesc({x}), ACLNN_SUCCESS);
    }
}

// support non-contiguous input and output
TEST_P(L2ForeachAddcdivListTest, non_contiguous_input_and_out)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, transposed_out)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, mixed_out_layouts_and_empty_view)
{
    auto contiguous = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto transposed = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto strided = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {6, 2}, 1, {12});
    auto fused = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 5, {20});
    auto empty = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND, {3, 1}, 2, {16});
    // 输入与输出逐项 view shape 一致即可，layout 允许不同
    auto in = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inEmpty = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto inList = TensorListDesc({in, in, in, in, inEmpty});
    ExpectWorkspaceStatus(inList, inList, inList, scalars,
                          TensorListDesc({contiguous, transposed, strided, fused, empty}), ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, non_contiguous_scalars)
{
    // scalars 为带 offset/stride 的视图，需在 aclnn 层转连续后再进 kernel
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND, {2}, 1, {4});
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, empty_list_is_noop)
{
    auto x1 = MakeRawList(0);
    auto x2 = MakeRawList(0);
    auto x3 = MakeRawList(0);
    auto out = MakeRawList(0);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(x1.get(), nullptr);
    ASSERT_NE(scalars.get(), nullptr);
    uint64_t workspaceSize = 1;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_P(L2ForeachAddcdivListTest, maximum_list_length)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc(256, x), TensorListDesc(256, x), TensorListDesc(256, x), scalars,
                          TensorListDesc(256, x), ACLNN_SUCCESS);
}

TEST_P(L2ForeachAddcdivListTest, excessive_list_length)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({257}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc(257, x), TensorListDesc(257, x), TensorListDesc(257, x), scalars,
                          TensorListDesc(257, x), ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_P(L2ForeachAddcdivListTest, null_list)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(nullptr, nullptr, nullptr, nullptr, nullptr, &workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachAddcdivListTest, null_workspace_size)
{
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto x1 = x.ToAclType();
    auto x2 = x.ToAclType();
    auto x3 = x.ToAclType();
    auto out = x.ToAclType();
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachAddcdivListGetWorkspaceSize(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), nullptr,
                                                      &executor),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachAddcdivListTest, null_executor)
{
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto x1 = x.ToAclType();
    auto x2 = x.ToAclType();
    auto x3 = x.ToAclType();
    auto out = x.ToAclType();
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(aclnnForeachAddcdivListGetWorkspaceSize(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(),
                                                      &workspaceSize, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(L2ForeachAddcdivListTest, null_element_after_valid_tensor)
{
    auto x1 = MakeRawList(2, true);
    auto x2 = MakeRawList(2);
    auto x3 = MakeRawList(2);
    auto out = MakeRawList(2);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(x1.get(), nullptr);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(GetWorkspaceStatus(x1.get(), x2.get(), x3.get(), scalars.get(), out.get(), &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, unsupported_dtype)
{
    auto x = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_DOUBLE, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, mixed_dtypes)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xFp16 = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({xFp16}), TensorListDesc({x}), scalars,
                          TensorListDesc({x}), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, scalars_dtype_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, out_shape_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({out}),
                          ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_P(L2ForeachAddcdivListTest, scalars_count_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_INNER_TILING_ERROR);
}

TEST_P(L2ForeachAddcdivListTest, list_size_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x, x}), TensorListDesc({x}), scalars,
                          TensorListDesc({x}), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, private_format)
{
    auto x = TensorDesc({1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_PARAM_INVALID);
}

TEST_P(L2ForeachAddcdivListTest, excessive_rank)
{
    auto x = TensorDesc(std::vector<int64_t>(9, 1), ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars, TensorListDesc({x}),
                          ACLNN_ERR_INNER_TILING_ERROR);
}

INSTANTIATE_TEST_SUITE_P(A2A3And950, L2ForeachAddcdivListTest,
                         testing::Values(op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93,
                                         op::SocVersion::ASCEND950));

// NpuArch 与 SocVersion 的对应关系（真源：CANN platform_config/*.ini 的 NpuArch 字段）：
// DAV_2201 -> Ascend910B/Ascend910_93, DAV_3510 -> Ascend950/Ascend350,
// DAV_3003 -> KirinX90, DAV_3113 -> Kirin9030。
class L2ForeachAddcdivListArchTest : public testing::TestWithParam<NpuArch> {
protected:
    void SetUp() override { archManager_ = std::make_unique<op::NpuArchManager>(GetParam()); }

    void ExpectWorkspaceStatus(const TensorListDesc& x1, const TensorListDesc& x2, const TensorListDesc& x3,
                               const TensorDesc& scalars, const TensorListDesc& out, aclnnStatus expected)
    {
        auto ut = OP_API_UT(aclnnForeachAddcdivList, INPUT(x1, x2, x3, scalars), OUTPUT(out));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    }

private:
    std::unique_ptr<op::NpuArchManager> archManager_;
};

TEST_P(L2ForeachAddcdivListArchTest, arch_dtypes_follow_mapping)
{
    auto f32 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto f32Scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({f32}), TensorListDesc({f32}), TensorListDesc({f32}), f32Scalars,
                          TensorListDesc({f32}), ACLNN_SUCCESS);

    bool kirinArch = GetParam() == NpuArch::DAV_3003 || GetParam() == NpuArch::DAV_3113;
    auto bf16 = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND);
    auto bf16Scalars = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(TensorListDesc({bf16}), TensorListDesc({bf16}), TensorListDesc({bf16}), bf16Scalars,
                          TensorListDesc({bf16}), kirinArch ? ACLNN_ERR_PARAM_INVALID : ACLNN_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(SocArchMapping, L2ForeachAddcdivListArchTest,
                         testing::Values(NpuArch::DAV_2201, NpuArch::DAV_3510, NpuArch::DAV_3003, NpuArch::DAV_3113));

TEST(L2ForeachAddcdivListArchTest, unsupported_arch_is_rejected)
{
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202, NpuArch::DAV_1001}) {
        SCOPED_TRACE(static_cast<uint32_t>(arch));
        op::NpuArchManager archManager(arch);
        auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
        auto scalars = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnForeachAddcdivList,
                            INPUT(TensorListDesc({x}), TensorListDesc({x}), TensorListDesc({x}), scalars),
                            OUTPUT(TensorListDesc({x})));
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

} // namespace
