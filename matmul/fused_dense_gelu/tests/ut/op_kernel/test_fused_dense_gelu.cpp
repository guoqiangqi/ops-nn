/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <gtest/gtest.h>

namespace {
std::string FindRuntimeBinary(const std::string& name)
{
    const std::vector<std::string> dirs = {
        "./runtime_test",
        "../runtime_test",
        "../../runtime_test",
        "../../../runtime_test",
        "../../../../runtime_test",
        "/ddhome/InternVL_lxlf/ops-nn/runtime_test"
    };

    for (const auto& dir : dirs) {
        std::string path = dir + "/" + name;
        if (access(path.c_str(), X_OK) == 0) {
            return path;
        }
    }

    return "";
}

void RunNumericCase(const std::string& binaryName)
{
    std::string binaryPath = FindRuntimeBinary(binaryName);
    if (binaryPath.empty()) {
        GTEST_SKIP() << "Skip local runtime numeric test because executable is not found: " << binaryName;
    }

    std::string cmd =
        "bash -lc '"
        "source /ddhome/InternVL_lxlf/Ascend/cann-9.1.0-beta.3/set_env.sh >/dev/null 2>&1; "
        "source /ddhome/InternVL_lxlf/custom_opp/fused_dense_gelu_9.1/vendors/custom_nn/bin/set_env.bash >/dev/null 2>&1; "
        + binaryPath + "'";

    int ret = std::system(cmd.c_str());
    ASSERT_TRUE(WIFEXITED(ret)) << "Numeric test terminated abnormally: " << binaryName;
    EXPECT_EQ(WEXITSTATUS(ret), 0) << "Numeric test failed: " << binaryName;
}
}  // namespace

class FusedDenseGeluKernelNumericTest : public testing::Test {};

TEST_F(FusedDenseGeluKernelNumericTest, fp16_tanh_with_bias)
{
    RunNumericCase("test_aclnn_fused_dense_gelu_fp16");
}

TEST_F(FusedDenseGeluKernelNumericTest, fp16_tanh_no_bias)
{
    RunNumericCase("test_aclnn_fused_dense_gelu_fp16_nobias");
}

TEST_F(FusedDenseGeluKernelNumericTest, bf16_tanh_zero_weight_no_bias)
{
    RunNumericCase("test_aclnn_fused_dense_gelu_bf16_zero_weight_nobias");
}

TEST_F(FusedDenseGeluKernelNumericTest, bf16_tanh_zero_weight_with_bias)
{
    RunNumericCase("test_aclnn_fused_dense_gelu_bf16_zero_weight");
}

TEST_F(FusedDenseGeluKernelNumericTest, bf16_tanh_with_bias)
{
    RunNumericCase("test_aclnn_fused_dense_gelu_bf16_tanh");
}

TEST_F(FusedDenseGeluKernelNumericTest, bf16_erf_with_bias)
{
    RunNumericCase("test_aclnn_fused_dense_gelu_bf16_erf");
}
