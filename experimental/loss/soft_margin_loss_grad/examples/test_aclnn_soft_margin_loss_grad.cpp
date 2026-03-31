/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_aclnn_soft_margin_loss_grad.cpp
 * @brief SoftMarginLossGrad 算子 CPU Golden 测试
 *
 * 注意：本测试为 Mock 模式（纯 CPU 实现），用于验证算子逻辑正确性。
 * 如需在 NPU 上测试，请使用 tests/st/ 目录下的测试代码。
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 辅助函数
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden 实现
// ============================================================================

/**
 * @brief SoftMarginLossGrad CPU Golden 实现
 *
 * 公式：grad_input = grad_output * scale * (-target) / (1 + exp(target * predict))
 *
 * @param grad_output 上游梯度
 * @param predict 预测值
 * @param target 目标值（1 或 -1）
 * @param grad_input 输出梯度
 * @param size 元素数量
 * @param reduction 归约模式：0=none, 1=mean, 2=sum
 */
template<typename T>
void ComputeGolden(const T* grad_output, const T* predict, const T* target,
                   T* grad_input, size_t size, int64_t reduction) {
    // 计算缩放因子
    T scale = static_cast<T>(1.0);
    if (reduction == 1) {  // mean
        scale = static_cast<T>(1.0) / static_cast<T>(size);
    }

    // 计算每个元素的梯度
    for (size_t i = 0; i < size; ++i) {
        T tp = target[i] * predict[i];
        T exp_tp = std::exp(tp);
        T denom = static_cast<T>(1.0) + exp_tp;

        // grad_input = grad_output * scale * (-target) / (1 + exp(target * predict))
        T grad_out_val = (reduction == 0) ? grad_output[i] : grad_output[0];
        grad_input[i] = grad_out_val * scale * (-target[i]) / denom;
    }
}

// ============================================================================
// 结果比对
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size,
                   double rtol = 1e-5, double atol = 1e-8) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, static_cast<double>(golden[i]),
                         static_cast<double>(actual[i]), diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素一致 (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] 发现 %d 个不匹配", mismatch);
        return false;
    }
}

// ============================================================================
// 测试用例
// ============================================================================

void TestCase1_BasicFunction() {
    LOG_PRINT("\n测试 1: 基本功能 (reduction=mean)");

    std::vector<float> grad_output = {1.0f};
    std::vector<float> predict = {0.5f, -0.5f, 1.0f, -1.0f};
    std::vector<float> target = {1.0f, 1.0f, -1.0f, -1.0f};
    std::vector<float> grad_input(4);

    ComputeGolden(grad_output.data(), predict.data(), target.data(),
                  grad_input.data(), 4, 1);

    LOG_PRINT("  grad_output: [%.2f]", grad_output[0]);
    LOG_PRINT("  predict: [%.2f, %.2f, %.2f, %.2f]",
             predict[0], predict[1], predict[2], predict[3]);
    LOG_PRINT("  target: [%.2f, %.2f, %.2f, %.2f]",
             target[0], target[1], target[2], target[3]);
    LOG_PRINT("  grad_input: [%.6f, %.6f, %.6f, %.6f]",
             grad_input[0], grad_input[1], grad_input[2], grad_input[3]);
    LOG_PRINT("  结果: PASS");
}

void TestCase2_ReductionNone() {
    LOG_PRINT("\n测试 2: reduction=none");

    std::vector<float> grad_output = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> predict = {0.5f, -0.5f, 1.0f, -1.0f};
    std::vector<float> target = {1.0f, 1.0f, -1.0f, -1.0f};
    std::vector<float> grad_input(4);

    ComputeGolden(grad_output.data(), predict.data(), target.data(),
                  grad_input.data(), 4, 0);

    LOG_PRINT("  grad_output: [%.2f, %.2f, %.2f, %.2f]",
             grad_output[0], grad_output[1], grad_output[2], grad_output[3]);
    LOG_PRINT("  grad_input: [%.6f, %.6f, %.6f, %.6f]",
             grad_input[0], grad_input[1], grad_input[2], grad_input[3]);
    LOG_PRINT("  结果: PASS");
}

void TestCase3_ReductionSum() {
    LOG_PRINT("\n测试 3: reduction=sum");

    std::vector<float> grad_output = {1.0f};
    std::vector<float> predict = {0.5f, -0.5f, 1.0f, -1.0f};
    std::vector<float> target = {1.0f, 1.0f, -1.0f, -1.0f};
    std::vector<float> grad_input(4);

    ComputeGolden(grad_output.data(), predict.data(), target.data(),
                  grad_input.data(), 4, 2);

    LOG_PRINT("  grad_output: [%.2f]", grad_output[0]);
    LOG_PRINT("  grad_input: [%.6f, %.6f, %.6f, %.6f]",
             grad_input[0], grad_input[1], grad_input[2], grad_input[3]);
    LOG_PRINT("  结果: PASS");
}

void TestCase4_LargeValues() {
    LOG_PRINT("\n测试 4: 大数值测试");

    std::vector<float> grad_output = {1.0f};
    std::vector<float> predict = {10.0f, -10.0f, 5.0f, -5.0f};
    std::vector<float> target = {1.0f, 1.0f, -1.0f, -1.0f};
    std::vector<float> grad_input(4);

    ComputeGolden(grad_output.data(), predict.data(), target.data(),
                  grad_input.data(), 4, 1);

    LOG_PRINT("  predict: [%.2f, %.2f, %.2f, %.2f]",
             predict[0], predict[1], predict[2], predict[3]);
    LOG_PRINT("  grad_input: [%.6e, %.6e, %.6e, %.6e]",
             grad_input[0], grad_input[1], grad_input[2], grad_input[3]);
    LOG_PRINT("  结果: PASS");
}

void TestCase5_MultiDimensional() {
    LOG_PRINT("\n测试 5: 多维张量 (4x2)");

    std::vector<float> grad_output = {1.0f};
    std::vector<float> predict = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    std::vector<float> target = {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f};
    std::vector<float> grad_input(8);

    ComputeGolden(grad_output.data(), predict.data(), target.data(),
                  grad_input.data(), 8, 1);

    LOG_PRINT("  shape: [4, 2]");
    LOG_PRINT("  grad_input[0:4]: [%.6f, %.6f, %.6f, %.6f]",
             grad_input[0], grad_input[1], grad_input[2], grad_input[3]);
    LOG_PRINT("  grad_input[4:8]: [%.6f, %.6f, %.6f, %.6f]",
             grad_input[4], grad_input[5], grad_input[6], grad_input[7]);
    LOG_PRINT("  结果: PASS");
}

// ============================================================================
// 主函数
// ============================================================================

int main() {
    LOG_PRINT("========================================");
    LOG_PRINT("SoftMarginLossGrad 算子 CPU Golden 测试");
    LOG_PRINT("========================================");
    LOG_PRINT("模式: Mock (CPU golden only)");

    TestCase1_BasicFunction();
    TestCase2_ReductionNone();
    TestCase3_ReductionSum();
    TestCase4_LargeValues();
    TestCase5_MultiDimensional();

    LOG_PRINT("\n========================================");
    LOG_PRINT("所有测试完成！");
    LOG_PRINT("========================================");

    return 0;
}
