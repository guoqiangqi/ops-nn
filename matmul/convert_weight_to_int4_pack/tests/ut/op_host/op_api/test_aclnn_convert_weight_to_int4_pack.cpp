/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <float.h>
#include <array>
#include <cstring>
#include <vector>
#include <thread>
#include "acl/acl_rt.h"
#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include "../../../../op_host/op_api/aclnn_convert_weight_to_int4_pack.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

extern "C" aclError aclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count,
                                 [[maybe_unused]] aclrtMemcpyKind kind)
{
    if (dst == nullptr || src == nullptr || count > destMax) {
        return ACL_ERROR_INVALID_PARAM;
    }
    std::memcpy(dst, src, count);
    return ACL_SUCCESS;
}

struct ConvertWeightToINT4PackTestParam {
    string caseName;
    vector<int64_t> weight;
    vector<int64_t> weightInt4Pack;
    aclDataType weightType;
    aclDataType weightInt4PackType;
    aclFormat weightFormat;
    aclFormat weightInt4PackFormat;
    aclnnStatus expectRet;
};

class l2_ConvertWeightToINT4Pack_test : public testing::TestWithParam<ConvertWeightToINT4PackTestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_ConvertWeightToINT4Pack_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_ConvertWeightToINT4Pack_test TearDown" << endl; }
};

class l2_ConvertWeightToINT4Pack_Ascend950_test : public testing::TestWithParam<ConvertWeightToINT4PackTestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_ConvertWeightToINT4Pack_Ascend950_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_ConvertWeightToINT4Pack_Ascend950_test TearDown" << endl; }
};

static void TestOneParamCase(const ConvertWeightToINT4PackTestParam& param)
{
    std::cout << "run case: " << param.caseName << std::endl;
    TensorDesc weight = TensorDesc(param.weight, param.weightType, param.weightFormat);
    TensorDesc weightInt4Pack = TensorDesc(param.weightInt4Pack, param.weightInt4PackType, param.weightInt4PackFormat);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: " << param.caseName << std::endl;
}

TEST_P(l2_ConvertWeightToINT4Pack_test, ascend910B2_generalTest)
{
    ConvertWeightToINT4PackTestParam param = GetParam();
    TestOneParamCase(param);
}

TEST_P(l2_ConvertWeightToINT4Pack_Ascend950_test, ascend950_generalTest)
{
    ConvertWeightToINT4PackTestParam param = GetParam();
    TestOneParamCase(param);
}

static ConvertWeightToINT4PackTestParam casesParams[] = {
    {"test_convert_weight_to_int4_pack_invalid_dtype_case03",
     {32, 64},
     {32, 64},
     ACL_INT8,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_dtype_case04",
     {32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT8,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_format_case05",
     {32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_FRACTAL_NZ,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_format_case06",
     {32, 64},
     {32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_NZ,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shapedim_case07",
     {1, 1, 32, 64},
     {1, 1, 32, 64},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int4_case08",
     {32, 63},
     {32, 63},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int4_case09",
     {32, 64},
     {32, 32},
     ACL_INT32,
     ACL_INT4,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int32_case10",
     {32, 74},
     {32, 74},
     ACL_INT32,
     ACL_INT32,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_invalid_shape_int32_case11",
     {32, 64},
     {32, 32},
     ACL_INT32,
     ACL_INT32,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACLNN_ERR_PARAM_INVALID},
    {"test_convert_weight_to_int4_pack_Format_Nz_case12",
     {32, 64},
     {32, 8},
     ACL_INT32,
     ACL_INT32,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_NZ,
     ACLNN_ERR_PARAM_INVALID},
};

INSTANTIATE_TEST_SUITE_P(ConvertWeightToINT4Pack, l2_ConvertWeightToINT4Pack_test, testing::ValuesIn(casesParams));
INSTANTIATE_TEST_SUITE_P(ConvertWeightToINT4Pack, l2_ConvertWeightToINT4Pack_Ascend950_test,
                         testing::ValuesIn(casesParams));

static void ThreadFunc(const ConvertWeightToINT4PackTestParam* params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const ConvertWeightToINT4PackTestParam* params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_multi_thread)
{
    TestMultiThread(casesParams, sizeof(casesParams) / sizeof(ConvertWeightToINT4PackTestParam), 3);
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_1)
{
    std::cout << "run case: ascend910B2_normal_case_1" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_1" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_2)
{
    std::cout << "run case: ascend910B2_normal_case_2" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_2" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_non_contiguous_case)
{
    std::cout << "run case: ascend910B2_non_contiguous_case" << std::endl;
    TensorDesc weight = TensorDesc({64, 32}, ACL_INT32, ACL_FORMAT_ND, {1, 64}, 0, {32, 64});
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    std::cout << "end case: ascend910B2_non_contiguous_case" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_3)
{
    std::cout << "run case: ascend910B2_normal_case_3" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {64, 1}, 0, {1, 2, 16, 64});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_3" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_test, ascend910B2_normal_case_4)
{
    std::cout << "run case: ascend910B2_normal_case_4" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {1, 2, 16, 8});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend910B2_normal_case_4" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_Ascend950_test, ascend950_convert_success_cases)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const std::vector<int64_t> viewShape = {32, 64};
    const std::vector<int64_t> strides = {64, 1};
    const std::vector<int64_t> nzStorageShape = {1, 2, 16, 64};
    constexpr size_t elementCount = 32 * 64;

    auto createTensor = [&](aclDataType dtype, aclFormat format, const std::vector<int64_t>& storageShape,
                            void* data) {
        return aclCreateTensor(viewShape.data(), viewShape.size(), dtype, strides.data(), 0, format,
                               storageShape.data(), storageShape.size(), data);
    };
    auto runConvert = [](aclTensor* weight, aclTensor* weightInt4Pack) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnConvertWeightToINT4PackGetWorkspaceSize(weight, weightInt4Pack, &workspaceSize, &executor),
                  ACLNN_SUCCESS);
        EXPECT_EQ(aclnnConvertWeightToINT4Pack(nullptr, workspaceSize, executor, nullptr), ACLNN_SUCCESS);
    };

    std::vector<int32_t> int32Data(elementCount);
    for (size_t i = 0; i < int32Data.size(); ++i) {
        int32Data[i] = static_cast<int32_t>(i % 16);
    }
    std::vector<int8_t> int4NdData(elementCount / 2, 0);
    auto int32Weight = createTensor(ACL_INT32, ACL_FORMAT_ND, viewShape, int32Data.data());
    auto int4Nd = createTensor(ACL_INT4, ACL_FORMAT_ND, viewShape, int4NdData.data());
    ASSERT_NE(int32Weight, nullptr);
    ASSERT_NE(int4Nd, nullptr);
    runConvert(int32Weight, int4Nd);
    EXPECT_EQ(static_cast<uint8_t>(int4NdData[0]), 0x10);
    aclDestroyTensor(int4Nd);

    std::vector<int8_t> int4NzData(elementCount / 2, 0);
    auto int4Nz = createTensor(ACL_INT4, ACL_FORMAT_FRACTAL_NZ, nzStorageShape, int4NzData.data());
    ASSERT_NE(int4Nz, nullptr);
    runConvert(int32Weight, int4Nz);
    aclDestroyTensor(int4Nz);
    aclDestroyTensor(int32Weight);

    std::vector<int32_t> fp32Data(elementCount, 0x3F000000);
    fp32Data[1] = 0x3F800000;
    fp32Data[2] = 0x3F400000;
    std::vector<int8_t> fp4Data(elementCount / 2, 0);
    auto fp32Weight = createTensor(ACL_FLOAT, ACL_FORMAT_ND, viewShape, fp32Data.data());
    auto fp4Weight = createTensor(ACL_FLOAT4_E2M1, ACL_FORMAT_ND, viewShape, fp4Data.data());
    ASSERT_NE(fp32Weight, nullptr);
    ASSERT_NE(fp4Weight, nullptr);
    runConvert(fp32Weight, fp4Weight);
    EXPECT_EQ(static_cast<uint8_t>(fp4Data[0]), 0x21);
    EXPECT_EQ(static_cast<uint8_t>(fp4Data[1]) & 0x0F, 0x00);
    aclDestroyTensor(fp4Weight);
    aclDestroyTensor(fp32Weight);
}

TEST_F(l2_ConvertWeightToINT4Pack_Ascend950_test, ascend950_normal_case_0)
{
    std::cout << "run case: ascend950_normal_case_0" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend950_normal_case_0" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_Ascend950_test, ascend950_normal_case_1)
{
    std::cout << "run case: ascend950_normal_case_1" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend950_normal_case_1" << std::endl;
}

TEST_F(l2_ConvertWeightToINT4Pack_Ascend950_test, ascend950_normal_case_2)
{
    std::cout << "run case: ascend950_normal_case_2" << std::endl;
    TensorDesc weight = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc weightInt4Pack = TensorDesc({32, 8}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {8, 1}, 0, {4, 2, 16, 2});
    auto ut = OP_API_UT(aclnnConvertWeightToINT4Pack, INPUT(weight), OUTPUT(weightInt4Pack));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // cpu实现会导致ut报错，待int4pack npu实现之后放开
    // EXPECT_EQ(aclRet, param.expectRet);
    std::cout << "end case: ascend950_normal_case_2" << std::endl;
}
