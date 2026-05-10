/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include <array>
#include <vector>
#include <iostream>
#include "gtest/gtest.h"

// 引入单测桩核心头文件
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

// 引入算子指令接口
#include "../../../op_api/aclnn_apply_adam_w.h"

using namespace op;
using namespace std;

class l2_apply_adam_w_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_apply_adam_w_test Setup" << std::endl; }
    static void TearDownTestCase() { std::cout << "l2_apply_adam_w_test TearDown" << std::endl; }
};

// ============================================================
// TC 001: float32 正常路径
// ============================================================
TEST_F(l2_apply_adam_w_test, apply_adam_w_001_fp32_normal) {
    // 数据 Tensor
    auto d = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 0.5f);
    // 标量参数：给一个 0.9 之类的正常值，防止 Tiling 逻辑内部计算（如开方/除法）时崩溃
    auto s = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.9f, 0.9f);

    // 调用 OP_API_UT 宏：
    // INPUT 包含 14 个参数：11个必选输入 + 1个可选输入(max_grad_norm) + 2个bool属性
    // 即使 max_grad_norm 是可选的，也建议传一个有效的 TensorDesc 占位
    auto ut = OP_API_UT(aclnnApplyAdamW,
        INPUT(d, d, d, s, s, s, s, s, s, s, d, d, false, false),
        OUTPUT());

    uint64_t ws = 0;
    // 如果这里依然返回 361001，通常说明该算子的 Tiling 逻辑未能在单测桩中正确注册
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// ============================================================
// TC 013: 不支持的类型校验 (INT32)
// ============================================================
TEST_F(l2_apply_adam_w_test, apply_adam_w_013_unsupported_dtype) {
    auto i = TensorDesc({4, 8}, ACL_INT32, ACL_FORMAT_ND);
    auto s = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 0.1f);

    auto ut = OP_API_UT(aclnnApplyAdamW,
        INPUT(i, i, i, s, s, s, s, s, s, s, i, i, false, false),
        OUTPUT());

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), 161002); // 预期返回参数非法
}

// ============================================================
// TC 014: 形状不匹配校验 (var vs grad)
// ============================================================
TEST_F(l2_apply_adam_w_test, apply_adam_w_014_shape_mismatch) {
    auto d1 = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 0.1f);
    auto d2 = TensorDesc({4, 16}, ACL_FLOAT, ACL_FORMAT_ND); // 维度冲突
    auto s = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 0.1f);

    auto ut = OP_API_UT(aclnnApplyAdamW,
        INPUT(d1, d1, d1, s, s, s, s, s, s, s, d2, d1, false, false),
        OUTPUT());

    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), 161002);
}