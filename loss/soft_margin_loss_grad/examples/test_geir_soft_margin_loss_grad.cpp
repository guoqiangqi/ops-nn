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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "graph/ge_attr_calc.h"
#include "graph/graph.h"
#include "graph/operator_reg.h"
#include "graph/types.h"
#include "soft_margin_loss_grad_proto.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

template<typename T>
void ComputeGolden(const T* grad_out, const T* x, const T* y, T* output,
                   size_t size, int64_t reduction) {
    double cof = 1.0;
    if (reduction == 1) {
        cof = 1.0 / static_cast<double>(size);
    }
    for (size_t i = 0; i < size; ++i) {
        double xi = static_cast<double>(x[i]);
        double yi = static_cast<double>(y[i]);
        double gi = static_cast<double>(grad_out[i]);
        double neg_xy = -xi * yi;
        double exp_val = std::exp(neg_xy);
        double sigmoid_val = exp_val / (1.0 + exp_val);
        double result = cof * (-yi) * sigmoid_val * gi;
        output[i] = static_cast<T>(result);
    }
}

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size,
                    double threshold = 1.220703125e-4) {
    if (golden == nullptr || actual == nullptr) {
        LOG_PRINT("  [ERROR] null pointer input");
        return false;
    }
    if (size == 0) return true;

    double mere = 0.0;
    double mare = 0.0;

    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);
        double rel_err = std::abs(a - g) / (std::abs(g) + 1e-7);
        mere += rel_err;
        if (rel_err > mare) mare = rel_err;
    }
    mere /= static_cast<double>(size);
    double mare_threshold = 10.0 * threshold;

    bool pass = (mere < threshold) && (mare < mare_threshold);

    if (pass) {
        LOG_PRINT("  [PASS] MERE=%.2e, MARE=%.2e (threshold=%.2e, %zu elems)",
                  mere, mare, threshold, size);
    } else {
        LOG_PRINT("  [FAIL] MERE=%.2e (>= %.2e), MARE=%.2e (>= %.2e)",
                  mere, threshold, mare, mare_threshold);
        int shown = 0;
        for (size_t i = 0; i < size && shown < 5; ++i) {
            double g = static_cast<double>(golden[i]);
            double a = static_cast<double>(actual[i]);
            double rel_err = std::abs(a - g) / (std::abs(g) + 1e-7);
            if (rel_err > threshold) {
                LOG_PRINT("  mismatch [%zu]: expected=%.6f, actual=%.6f, rel_err=%.2e",
                          i, g, a, rel_err);
                shown++;
            }
        }
    }
    return pass;
}

#ifndef USE_MOCK_ACLNN

struct GeirTestCase {
    const char* name;
    std::vector<int64_t> shape;
    int64_t reduction;
    std::vector<float> grad_out;
    std::vector<float> x;
    std::vector<float> y;
};

std::vector<GeirTestCase> GetGeirTestCases() {
    return {
        {"GEIR FP32 reduction=Mean", {4}, 1,
         {1.0f, 1.0f, 1.0f, 1.0f},
         {0.0f, 1.0f, -1.0f, 2.0f},
         {1.0f, 1.0f, -1.0f, -1.0f}},

        {"GEIR FP32 reduction=None", {4}, 0,
         {1.0f, 1.0f, 1.0f, 1.0f},
         {0.0f, 1.0f, -1.0f, 2.0f},
         {1.0f, 1.0f, -1.0f, -1.0f}},

        {"GEIR FP32 reduction=Sum", {4}, 2,
         {1.0f, 1.0f, 1.0f, 1.0f},
         {0.0f, 1.0f, -1.0f, 2.0f},
         {1.0f, 1.0f, -1.0f, -1.0f}},

        {"GEIR FP32 2D reduction=Mean", {2, 3}, 1,
         {1.0f, 2.0f, 0.5f, 1.5f, 0.8f, 1.2f},
         {0.5f, -0.3f, 1.2f, -0.8f, 0.1f, 2.0f},
         {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f}},
    };
}

bool RunGeirTest(const GeirTestCase& tc, aclrtStream stream) {
    LOG_PRINT("\n[GEIR] Test: %s", tc.name);

    size_t size = GetShapeSize(tc.shape);
    ge::DataType ge_dtype = ge::DT_FLOAT;
    size_t dtype_size = sizeof(float);

    ge::Graph graph("soft_margin_loss_grad_graph");
    ge::TensorDesc grad_out_desc(ge::Shape(tc.shape), ge::FORMAT_ND, ge_dtype);
    ge::TensorDesc x_desc(ge::Shape(tc.shape), ge::FORMAT_ND, ge_dtype);
    ge::TensorDesc y_desc(ge::Shape(tc.shape), ge::FORMAT_ND, ge_dtype);
    ge::TensorDesc out_desc(ge::Shape(tc.shape), ge::FORMAT_ND, ge_dtype);

    auto grad_out_op = ge::Operator("gradOutput");
    grad_out_op.update_input_desc_gradOutput(grad_out_desc);
    grad_out_op.update_output_desc_gradOutput(grad_out_desc);

    auto x_op = ge::Operator("self");
    x_op.update_input_desc_self(x_desc);
    x_op.update_output_desc_self(x_desc);

    auto y_op = ge::Operator("target");
    y_op.update_input_desc_target(y_desc);
    y_op.update_output_desc_target(y_desc);

    auto smlg_op = ge::Operator("SoftMarginLossGrad");
    smlg_op.set_attr_reduction(tc.reduction);
    smlg_op.set_input_gradOutput(grad_out_op);
    smlg_op.set_input_self(x_op);
    smlg_op.set_input_target(y_op);
    smlg_op.update_output_desc_out(out_desc);

    graph.SetInputs({&grad_out_op, &x_op, &y_op});
    graph.SetOutputs({&smlg_op});

    ge::Status build_ret = ge::BuildGraph(graph, "ge_local");
    if (build_ret != ge::SUCCESS) {
        LOG_PRINT("  BuildGraph failed: %d", static_cast<int>(build_ret));
        return false;
    }

    void* grad_out_dev = nullptr;
    void* x_dev = nullptr;
    void* y_dev = nullptr;
    void* out_dev = nullptr;
    size_t buf_size = size * dtype_size;

    aclrtMalloc(&grad_out_dev, buf_size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&x_dev, buf_size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&y_dev, buf_size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&out_dev, buf_size, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(grad_out_dev, buf_size, tc.grad_out.data(), buf_size, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(x_dev, buf_size, tc.x.data(), buf_size, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(y_dev, buf_size, tc.y.data(), buf_size, ACL_MEMCPY_HOST_TO_DEVICE);

    ge::Tensor grad_out_tensor(grad_out_desc, grad_out_dev, buf_size);
    ge::Tensor x_tensor(x_desc, x_dev, buf_size);
    ge::Tensor y_tensor(y_desc, y_dev, buf_size);
    ge::Tensor out_tensor(out_desc, out_dev, buf_size);

    ge::Status run_ret = ge::RunGraph(graph,
        {grad_out_tensor, x_tensor, y_tensor},
        {out_tensor});
    if (run_ret != ge::SUCCESS) {
        LOG_PRINT("  RunGraph failed: %d", static_cast<int>(run_ret));
        aclrtFree(grad_out_dev);
        aclrtFree(x_dev);
        aclrtFree(y_dev);
        aclrtFree(out_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<float> npu_output(size);
    aclrtMemcpy(npu_output.data(), buf_size, out_dev, buf_size, ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<float> golden(size);
    ComputeGolden(tc.grad_out.data(), tc.x.data(), tc.y.data(), golden.data(), size, tc.reduction);

    bool passed = CompareResults(golden.data(), npu_output.data(), size);

    aclrtFree(grad_out_dev);
    aclrtFree(x_dev);
    aclrtFree(y_dev);
    aclrtFree(out_dev);

    return passed;
}

#endif

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("soft_margin_loss_grad GEIR test");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden only, GEIR requires NPU)");
    LOG_PRINT("Skipping GEIR tests in mock mode.");
    return 0;
#else
    LOG_PRINT("Mode: Real (NPU GE graph)");

    int32_t deviceId = 0;
    aclrtStream stream;

    auto initRet = aclInit(nullptr);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclInit failed: %d", initRet);
        return 1;
    }
    initRet = aclrtSetDevice(deviceId);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtSetDevice(%d) failed: %d", deviceId, initRet);
        aclFinalize();
        return 1;
    }
    initRet = aclrtCreateStream(&stream);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("[FATAL] aclrtCreateStream failed: %d", initRet);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }

    int passed = 0, failed = 0;
    auto test_cases = GetGeirTestCases();

    for (const auto& tc : test_cases) {
        if (RunGeirTest(tc, stream)) passed++; else failed++;
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\n========================================");
    LOG_PRINT("Test Report");
    LOG_PRINT("========================================");
    LOG_PRINT("Total: %d", passed + failed);
    LOG_PRINT("Passed: %d", passed);
    LOG_PRINT("Failed: %d", failed);
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
#endif
}
