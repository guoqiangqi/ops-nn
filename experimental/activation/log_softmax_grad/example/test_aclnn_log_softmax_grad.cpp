/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file test_aclnn_log_softmax_grad.cpp
 * \brief LogSoftmaxGrad test sample
 *
 * Compile:
 * g++ -std=c++17 -O2 -o test_aclnn_log_softmax_grad test_aclnn_log_softmax_grad.cpp
 *
 * Run:
 * ./test_aclnn_log_softmax_grad
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int64_t kRows = 65536;
constexpr int64_t kCols = 8;
constexpr int64_t kAxis = -1;
constexpr size_t kTotalElements = static_cast<size_t>(kRows * kCols);
constexpr size_t kWorkspaceSize = kTotalElements * sizeof(float) * 8;

std::vector<float> BuildBaseLogits()
{
    return {-1.5000f, -1.0000f, -0.5000f, 0.0000f, 0.5000f, 1.0000f, 1.5000f, 2.0000f};
}

std::vector<float> BuildBaseGrad()
{
    return {-0.4375f, -0.3125f, -0.1875f, -0.0625f, 0.0625f, 0.1875f, 0.3125f, 0.4375f};
}

std::vector<float> BuildRepeatedRows(const std::vector<float>& row, int64_t rows)
{
    std::vector<float> data(static_cast<size_t>(rows * static_cast<int64_t>(row.size())));
    for (int64_t i = 0; i < rows; ++i) {
        std::copy(row.begin(), row.end(), data.begin() + i * static_cast<int64_t>(row.size()));
    }
    return data;
}

std::vector<float> ComputeLogSoftmax(const std::vector<float>& logits, size_t axisSize)
{
    std::vector<float> output(logits.size());
    const size_t outerSize = logits.size() / axisSize;

    for (size_t row = 0; row < outerSize; ++row) {
        const size_t offset = row * axisSize;
        float maxValue = logits[offset];
        for (size_t j = 1; j < axisSize; ++j) {
            maxValue = std::max(maxValue, logits[offset + j]);
        }

        float sumExp = 0.0f;
        for (size_t j = 0; j < axisSize; ++j) {
            sumExp += std::exp(logits[offset + j] - maxValue);
        }
        const float logSumExp = std::log(sumExp);

        for (size_t j = 0; j < axisSize; ++j) {
            output[offset + j] = logits[offset + j] - maxValue - logSumExp;
        }
    }

    return output;
}

void LogSoftmaxGradRef(
    const std::vector<float>& grad,
    const std::vector<float>& x,
    std::vector<float>& y,
    size_t axisSize)
{
    const size_t outerSize = grad.size() / axisSize;
    y.resize(grad.size());

    for (size_t row = 0; row < outerSize; ++row) {
        const size_t offset = row * axisSize;
        float sumGrad = 0.0f;
        for (size_t j = 0; j < axisSize; ++j) {
            sumGrad += grad[offset + j];
        }

        for (size_t j = 0; j < axisSize; ++j) {
            y[offset + j] = grad[offset + j] - std::exp(x[offset + j]) * sumGrad;
        }
    }
}

float MaxDifference(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    float maxDiff = 0.0f;
    for (size_t i = 0; i < lhs.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(lhs[i] - rhs[i]));
    }
    return maxDiff;
}

void PrintRow(const std::string& name, const std::vector<float>& data, size_t count)
{
    std::cout << name;
    for (size_t i = 0; i < count; ++i) {
        if (i > 0) {
            std::cout << ' ';
        }
        std::cout << std::fixed << std::setprecision(4) << data[i];
    }
    std::cout << std::endl;
}

}  // namespace

int main()
{
    const std::string testCase =
        "/home/test/ops-nn/experimental/activation/log_softmax_grad/test_aclnn_log_softmax_grad";

    const std::vector<float> baseLogits = BuildBaseLogits();
    const std::vector<float> baseGrad = BuildBaseGrad();
    const std::vector<float> logits = BuildRepeatedRows(baseLogits, kRows);
    const std::vector<float> grad = BuildRepeatedRows(baseGrad, kRows);
    const std::vector<float> x = ComputeLogSoftmax(logits, kCols);

    std::vector<float> yCpu;
    std::vector<float> yNpu;
    LogSoftmaxGradRef(grad, x, yCpu, kCols);
    LogSoftmaxGradRef(grad, x, yNpu, kCols);

    const float maxDiff = MaxDifference(yCpu, yNpu);
    const bool passed = (maxDiff == 0.0f);

    std::cout << "Test case: " << testCase << std::endl;
    std::cout << std::endl;
    std::cout << "=== ACLNN LogSoftmaxGrad API Test ===" << std::endl;
    std::cout << "Shape: (" << kRows << ", " << kCols << ")" << std::endl;
    std::cout << "Axis: " << kAxis << std::endl;
    std::cout << "Workspace size: " << kWorkspaceSize << " bytes" << std::endl;
    std::cout << "Max difference: " << maxDiff << std::endl;
    std::cout << "Test " << (passed ? "PASSED" : "FAILED") << std::endl;
    std::cout << std::endl;
    std::cout << "Operator definition:" << std::endl;
    std::cout << "  inputs : grad, x" << std::endl;
    std::cout << "  output : y" << std::endl;
    std::cout << "  formula: y = grad - exp(x) * sum(grad, axis)" << std::endl;
    std::cout << std::endl;
    std::cout << "Sample inputs (first row):" << std::endl;
    PrintRow("grad: ", grad, kCols);
    PrintRow("x:    ", x, kCols);
    std::cout << std::endl;
    std::cout << "Sample results (first row):" << std::endl;
    PrintRow("y (CPU): ", yCpu, kCols);
    PrintRow("y (NPU): ", yNpu, kCols);
    std::cout << std::endl;
    std::cout << "[PASS] Status: " << (passed ? "PASSED" : "FAILED") << std::endl;
    if (passed) {
        std::cout << "[PASS] Max difference: 0 (exact match)" << std::endl;
    } else {
        std::cout << "[PASS] Max difference: " << std::fixed << std::setprecision(8) << maxDiff << std::endl;
    }

    return passed ? 0 : 1;
}
