/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <float.h>
#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_foreach_pow_scalar_list.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_foreach_pow_scalar_list_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "foreach_pow_scalar_list_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_pow_scalar_list_test TearDown" << endl; }
};

// 统一入口：只走第一段接口（workspace 计算 + executor 组装），与仓内其它 l2_* 用例口径一致。
static aclnnStatus CallGetWorkspaceSize(const aclTensorList* x, const aclScalarList* scalars, const aclTensorList* out,
                                        uint64_t* workspaceSize)
{
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnForeachPowScalarListGetWorkspaceSize(x, scalars, out, workspaceSize, &executor);
    if (executor != nullptr) {
        delete executor;
    }
    return ret;
}

static aclScalarList* MakeFloatScalarList(const vector<float>& values)
{
    vector<const aclScalar*> scalars;
    scalars.reserve(values.size());
    for (float value : values) {
        scalars.push_back(ScalarDesc(value).ToAclType().release());
    }
    return aclCreateScalarList(scalars.data(), scalars.size());
}

static aclScalarList* MakeInt64ScalarList(const vector<int64_t>& values)
{
    vector<const aclScalar*> scalars;
    scalars.reserve(values.size());
    for (int64_t value : values) {
        scalars.push_back(ScalarDesc(value).ToAclType().release());
    }
    return aclCreateScalarList(scalars.data(), scalars.size());
}

// 改动点 6g：输出非连续（transpose 布局）时先取连续临时缓冲计算再 ViewCopy 回写，
// 接口必须成功（修复前 autogen 无此步）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_non_contiguous_out_transposed)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto scalars = MakeFloatScalarList({2.0f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 改动点 6g：输入输出同时非连续（不同 stride/storage），连续化 + 回写组合路径。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_non_contiguous_input_and_out)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(0.5, 2.0);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {9, 2}, 1, {2, 9});
    auto scalars = MakeFloatScalarList({2.0f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 改动点 6g：out 的 view 布局连续但 storage 大于 view（共享大 buffer 的切片），
// 走 storage_shape != view_shape 判定分支：必须先 Contiguous 再 ViewCopy。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_out_storage_slice)
{
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {6, 1}, 0, {2, 6});
    auto scalars = MakeFloatScalarList({2.0f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 改动点 6g：单次调用内多个 tensor 的输出布局混杂（连续 / transpose / storage 切片），
// 回写必须逐项按索引对齐。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_multi_tensor_mixed_out_layouts)
{
    auto x0 = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto x1 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto x2 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto out0 = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out1 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto out2 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {6, 1}, 0, {2, 6});
    auto scalars = MakeFloatScalarList({1.0f, 2.0f, 3.0f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x0, x1, x2})), scalars,
                                    DescToAclContainer(TensorListDesc({out0, out1, out2})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 改动点 6f：int32 的 x 走 INT64 标量分支（aclScalarList -> shape[N] int64 tensor）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_int32_tensor_int64_scalars)
{
    vector<int64_t> xDims = {3};
    auto x = TensorDesc(xDims, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto out = TensorDesc(xDims, ACL_INT32, ACL_FORMAT_ND);
    auto scalars = MakeInt64ScalarList({2});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 改动点 6f：fp16 的 x 走 FLOAT 标量分支。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_fp16_tensor_float_scalars)
{
    auto x = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto out = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({3.0f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 指数语义看护：负指数（-2）与零指数（0）必须被接受（数值正确性由 TTK aclnn 用例看护）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_negative_and_zero_exponents)
{
    auto x0 = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto x1 = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto out0 = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out1 = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({-2.0f, 0.0f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x0, x1})), scalars,
                                    DescToAclContainer(TensorListDesc({out0, out1})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 指数语义看护：小数指数（0.5）必须被接受（数值正确性由 TTK aclnn 用例看护）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_fractional_exponent)
{
    auto x = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    auto out = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({0.5f});

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    aclDestroyScalarList(scalars);
}

// 改动点 6h：空 TensorList 短路返回成功且 workspaceSize 为 0（手写 L2 的可观测行为，
// autogen 路径会走到 tiling 报错，故此用例同时是"手写实现生效"的行为断言）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_empty_tensor_list)
{
    aclTensorList* xList = aclCreateTensorList(nullptr, 0);
    aclTensorList* outList = aclCreateTensorList(nullptr, 0);
    ASSERT_NE(xList, nullptr);
    ASSERT_NE(outList, nullptr);

    uint64_t workspaceSize = 1;
    aclScalarList* scalars = MakeFloatScalarList({});
    ASSERT_NE(scalars, nullptr);
    auto ret = CallGetWorkspaceSize(xList, scalars, outList, &workspaceSize);
    EXPECT_EQ(ret, ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    aclDestroyScalarList(scalars);
    aclDestroyTensorList(xList);
    aclDestroyTensorList(outList);
}

// 反向：x 为空指针。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_null_x_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(nullptr, scalars, DescToAclContainer(TensorListDesc({x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
    aclDestroyScalarList(scalars);
}

// 反向：out 为空指针。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_null_out_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars, nullptr, &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
    aclDestroyScalarList(scalars);
}

// 反向：scalars 为空指针。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_null_scalars_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), nullptr,
                                    DescToAclContainer(TensorListDesc({x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_NULLPTR);
}

// 反向：list 内元素为空指针，必须在解引用前被 CheckTensorListNotNull 拦下。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_null_entry_in_list_rejected)
{
    const aclTensor* nullEntry[] = {nullptr};
    aclTensorList* xList = aclCreateTensorList(nullEntry, 1);
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    ASSERT_NE(xList, nullptr);

    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(xList, scalars, DescToAclContainer(TensorListDesc({x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
    aclDestroyTensorList(xList);
}

// 反向：scalars 个数与 x 的 tensor 个数不一致。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_scalars_count_mismatch_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x, x})), scalars,
                                    DescToAclContainer(TensorListDesc({x, x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：list 内 tensor 之间 dtype 不一致。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_x_dtype_mismatch_rejected)
{
    auto xf32 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xf16 = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f, 2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({xf32, xf16})), scalars,
                                    DescToAclContainer(TensorListDesc({xf32, xf16})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：out 的 dtype 与 x 不一致。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_out_dtype_mismatch_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：不在支持列表内的 dtype（double）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_unsupported_dtype_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：float 的 x 配整型标量，标量 dtype 不在 {FLOAT, DOUBLE} 内。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_int_scalars_with_float_x_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeInt64ScalarList({2});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：int32 的 x 配 float 标量，标量 dtype 不在 {INT32, INT64} 内。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_float_scalars_with_int32_x_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({x})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：out 为私有格式（NC1HWC0）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_private_format_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：out 的 view shape 与 x 不一致。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_out_shape_mismatch_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：out list 长度短于 x（对应 CheckShape 的 list 长度一致性校验）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_out_list_too_short)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f, 2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x, x})), scalars,
                                    DescToAclContainer(TensorListDesc({out})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}

// 反向：out list 长度长于 x（对应 CheckShape 的 list 长度一致性校验）。
TEST_F(l2_foreach_pow_scalar_list_test, ascend910B2_pow_scalar_list_test_out_list_too_long)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalars = MakeFloatScalarList({2.0f});
    uint64_t workspaceSize = 0;
    auto ret = CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), scalars,
                                    DescToAclContainer(TensorListDesc({out, out})), &workspaceSize);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    aclDestroyScalarList(scalars);
}
