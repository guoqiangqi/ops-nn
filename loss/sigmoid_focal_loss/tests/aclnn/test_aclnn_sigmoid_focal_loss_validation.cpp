/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "aclnn_sigmoid_focal_loss.h"

namespace {

struct ValidationCase {
    const char* name = nullptr;
    std::vector<int64_t> predShape{2, 3};
    std::vector<int64_t> targetShape{2, 3};
    std::vector<int64_t> weightShape{2, 3};
    std::vector<int64_t> outShape;
    aclDataType predType = ACL_FLOAT;
    aclDataType targetType = ACL_INT32;
    aclDataType weightType = ACL_FLOAT;
    aclDataType outType = ACL_FLOAT;
    aclFormat predFormat = ACL_FORMAT_ND;
    aclFormat targetFormat = ACL_FORMAT_ND;
    aclFormat weightFormat = ACL_FORMAT_ND;
    aclFormat outFormat = ACL_FORMAT_ND;
    bool nullPred = false;
    bool nullTarget = false;
    bool nullOut = false;
    double gamma = 2.0;
    double alpha = 0.25;
    const char* reduction = "mean";
};

struct TensorSet {
    aclTensor* pred = nullptr;
    aclTensor* target = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* out = nullptr;

    void Destroy()
    {
        if (pred != nullptr)
            aclDestroyTensor(pred);
        if (target != nullptr)
            aclDestroyTensor(target);
        if (weight != nullptr)
            aclDestroyTensor(weight);
        if (out != nullptr)
            aclDestroyTensor(out);
        pred = nullptr;
        target = nullptr;
        weight = nullptr;
        out = nullptr;
    }

    ~TensorSet() { Destroy(); }
};

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    }
    return strides;
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, aclFormat format, void* data = nullptr)
{
    const auto strides = ContiguousStrides(shape);
    const int64_t* dims = shape.empty() ? nullptr : shape.data();
    const int64_t* strideData = strides.empty() ? nullptr : strides.data();
    return aclCreateTensor(dims, shape.size(), dtype, strideData, 0, format, dims, shape.size(), data);
}

std::vector<ValidationCase> BuildNegativeCases()
{
    std::vector<ValidationCase> cases;
    auto add = [&](const char* name, auto mutate) {
        ValidationCase testCase;
        testCase.name = name;
        mutate(testCase);
        cases.push_back(std::move(testCase));
    };

    add("required_pred_null", [](auto& c) { c.nullPred = true; });
    add("required_target_null", [](auto& c) { c.nullTarget = true; });
    add("required_out_null", [](auto& c) { c.nullOut = true; });

    add("pred_dtype_invalid", [](auto& c) { c.predType = ACL_DOUBLE; });
    add("target_dtype_invalid", [](auto& c) { c.targetType = ACL_FLOAT; });
    add("weight_dtype_invalid", [](auto& c) { c.weightType = ACL_FLOAT16; });
    add("out_dtype_invalid", [](auto& c) { c.outType = ACL_FLOAT16; });

    add("pred_format_invalid", [](auto& c) { c.predFormat = ACL_FORMAT_FRACTAL_NZ; });
    add("target_format_invalid", [](auto& c) { c.targetFormat = ACL_FORMAT_FRACTAL_NZ; });
    add("weight_format_invalid", [](auto& c) { c.weightFormat = ACL_FORMAT_FRACTAL_NZ; });
    add("out_format_invalid", [](auto& c) { c.outFormat = ACL_FORMAT_FRACTAL_NZ; });

    add("pred_rank_invalid", [](auto& c) { c.predShape = {6}; });
    add("target_rank_invalid", [](auto& c) { c.targetShape = {6}; });
    add("weight_rank_invalid", [](auto& c) { c.weightShape = {6}; });
    add("out_rank_invalid", [](auto& c) { c.outShape = {1}; });

    add("pred_shape_invalid", [](auto& c) { c.predShape = {2, 4}; });
    add("target_shape_invalid", [](auto& c) { c.targetShape = {2, 4}; });
    add("weight_shape_invalid", [](auto& c) { c.weightShape = {2, 4}; });
    add("out_shape_invalid", [](auto& c) { c.outShape = {2, 3}; });

    add("gamma_nan", [](auto& c) { c.gamma = std::numeric_limits<double>::quiet_NaN(); });
    add("gamma_pos_inf", [](auto& c) { c.gamma = std::numeric_limits<double>::infinity(); });
    add("gamma_neg_inf", [](auto& c) { c.gamma = -std::numeric_limits<double>::infinity(); });
    add("gamma_below_min", [](auto& c) { c.gamma = -std::numeric_limits<double>::epsilon(); });
    add("gamma_above_max", [](auto& c) { c.gamma = 5.001; });

    add("alpha_nan", [](auto& c) { c.alpha = std::numeric_limits<double>::quiet_NaN(); });
    add("alpha_pos_inf", [](auto& c) { c.alpha = std::numeric_limits<double>::infinity(); });
    add("alpha_neg_inf", [](auto& c) { c.alpha = -std::numeric_limits<double>::infinity(); });
    add("alpha_below_min", [](auto& c) { c.alpha = -std::numeric_limits<double>::epsilon(); });
    add("alpha_above_max", [](auto& c) { c.alpha = 1.001; });

    add("reduction_invalid", [](auto& c) { c.reduction = "invalid"; });
    add("reduction_empty", [](auto& c) { c.reduction = ""; });
    return cases;
}

bool RunNegativeCase(const ValidationCase& testCase)
{
    TensorSet tensors;
    tensors.pred = MakeTensor(testCase.predShape, testCase.predType, testCase.predFormat);
    tensors.target = MakeTensor(testCase.targetShape, testCase.targetType, testCase.targetFormat);
    tensors.weight = MakeTensor(testCase.weightShape, testCase.weightType, testCase.weightFormat);
    tensors.out = MakeTensor(testCase.outShape, testCase.outType, testCase.outFormat);
    if (tensors.pred == nullptr || tensors.target == nullptr || tensors.weight == nullptr || tensors.out == nullptr) {
        std::fprintf(stderr, "FAILED: %-28s tensor metadata construction failed before ACLNN\n", testCase.name);
        return false;
    }
    aclFormat predFormat = ACL_FORMAT_UNDEFINED;
    aclFormat targetFormat = ACL_FORMAT_UNDEFINED;
    aclFormat weightFormat = ACL_FORMAT_UNDEFINED;
    aclFormat outFormat = ACL_FORMAT_UNDEFINED;
    if (aclGetFormat(tensors.pred, &predFormat) != 0 || aclGetFormat(tensors.target, &targetFormat) != 0 ||
        aclGetFormat(tensors.weight, &weightFormat) != 0 || aclGetFormat(tensors.out, &outFormat) != 0 ||
        predFormat != testCase.predFormat || targetFormat != testCase.targetFormat ||
        weightFormat != testCase.weightFormat || outFormat != testCase.outFormat) {
        std::fprintf(stderr, "FAILED: %-28s requested tensor format was not preserved\n", testCase.name);
        return false;
    }

    std::vector<char> reduction(testCase.reduction, testCase.reduction + std::strlen(testCase.reduction) + 1);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclTensor* pred = testCase.nullPred ? nullptr : tensors.pred;
    const aclTensor* target = testCase.nullTarget ? nullptr : tensors.target;
    const aclTensor* out = testCase.nullOut ? nullptr : tensors.out;
    const aclnnStatus status = aclnnSigmoidFocalLossGetWorkspaceSize(
        pred, target, tensors.weight, testCase.gamma, testCase.alpha, reduction.data(), out, &workspaceSize, &executor);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    const bool passed = status != 0;
    std::printf("NEGATIVE %-28s %s (status=%d)\n", testCase.name, passed ? "PASSED" : "FAILED", status);
    return passed;
}

float FocalLoss(float pred, int32_t target, float weight)
{
    constexpr float kGamma = 2.0F;
    constexpr float kAlpha = 0.25F;
    constexpr float kMin = std::numeric_limits<float>::min();
    const float probability = 1.0F / (1.0F + std::exp(-pred));
    const float t = static_cast<float>(target);
    const float bce = -t * std::log(std::max(probability, kMin)) -
                      (1.0F - t) * std::log(std::max(1.0F - probability, kMin));
    const float pt = (1.0F - probability) * t + probability * (1.0F - t);
    const float alphaFactor = kAlpha * t + (1.0F - kAlpha) * (1.0F - t);
    return bce * alphaFactor * std::pow(std::max(pt, kMin), kGamma) * weight;
}

bool RunPositiveDefault(const char* name, bool provideWeight, bool provideReduction)
{
    constexpr std::array<int64_t, 2> shape{2, 3};
    constexpr std::array<int64_t, 2> strides{3, 1};
    const std::array<float, 6> predHost{-2.0F, -0.5F, 0.0F, 0.5F, 1.0F, 2.0F};
    const std::array<int32_t, 6> targetHost{0, 1, 0, 1, 0, 1};
    const std::array<float, 6> weightHost{0.5F, 0.75F, 1.0F, 1.25F, 1.5F, 2.0F};
    float expected = 0.0F;
    for (size_t i = 0; i < predHost.size(); ++i) {
        expected += FocalLoss(predHost[i], targetHost[i], provideWeight ? weightHost[i] : 1.0F);
    }
    expected /= static_cast<float>(predHost.size());

    void* predData = nullptr;
    void* targetData = nullptr;
    void* weightData = nullptr;
    void* outData = nullptr;
    void* workspace = nullptr;
    aclrtStream stream = nullptr;
    aclOpExecutor* executor = nullptr;
    TensorSet tensors;
    uint64_t workspaceSize = 0;
    float actual = 0.0F;
    bool passed = false;
    aclnnStatus getWorkspaceStatus = -1;
    aclnnStatus executeStatus = -1;
    aclError synchronizeStatus = ACL_ERROR_FAILURE;
    aclError copyOutputStatus = ACL_ERROR_FAILURE;

    auto cleanup = [&]() {
        if (executor != nullptr)
            aclDestroyAclOpExecutor(executor);
        if (stream != nullptr)
            aclrtDestroyStream(stream);
        if (workspace != nullptr)
            aclrtFree(workspace);
        tensors.Destroy();
        if (predData != nullptr)
            aclrtFree(predData);
        if (targetData != nullptr)
            aclrtFree(targetData);
        if (weightData != nullptr)
            aclrtFree(weightData);
        if (outData != nullptr)
            aclrtFree(outData);
    };

    do {
        if (aclrtMalloc(&predData, sizeof(predHost), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(&targetData, sizeof(targetHost), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(&outData, sizeof(actual), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            (provideWeight && aclrtMalloc(&weightData, sizeof(weightHost), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)) {
            break;
        }
        if (aclrtMemcpy(predData, sizeof(predHost), predHost.data(), sizeof(predHost), ACL_MEMCPY_HOST_TO_DEVICE) !=
                ACL_SUCCESS ||
            aclrtMemcpy(targetData, sizeof(targetHost), targetHost.data(), sizeof(targetHost),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            (provideWeight && aclrtMemcpy(weightData, sizeof(weightHost), weightHost.data(), sizeof(weightHost),
                                          ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)) {
            break;
        }

        tensors.pred = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND,
                                       shape.data(), shape.size(), predData);
        tensors.target = aclCreateTensor(shape.data(), shape.size(), ACL_INT32, strides.data(), 0, ACL_FORMAT_ND,
                                         shape.data(), shape.size(), targetData);
        if (provideWeight) {
            tensors.weight = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND,
                                             shape.data(), shape.size(), weightData);
        }
        tensors.out = aclCreateTensor(nullptr, 0, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, nullptr, 0, outData);
        if (tensors.pred == nullptr || tensors.target == nullptr || tensors.out == nullptr ||
            (provideWeight && tensors.weight == nullptr) || aclrtCreateStream(&stream) != ACL_SUCCESS) {
            break;
        }

        char reduction[] = "mean";
        char* reductionOptional = provideReduction ? reduction : nullptr;
        getWorkspaceStatus = aclnnSigmoidFocalLossGetWorkspaceSize(
            tensors.pred, tensors.target, provideWeight ? tensors.weight : nullptr, 2.0, 0.25, reductionOptional,
            tensors.out, &workspaceSize, &executor);
        if (getWorkspaceStatus != 0 ||
            (workspaceSize > 0 && aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)) {
            break;
        }
        executeStatus = aclnnSigmoidFocalLoss(workspace, workspaceSize, executor, stream);
        if (executeStatus != 0) {
            break;
        }
        synchronizeStatus = aclrtSynchronizeStream(stream);
        if (synchronizeStatus != ACL_SUCCESS) {
            break;
        }
        copyOutputStatus = aclrtMemcpy(&actual, sizeof(actual), outData, sizeof(actual), ACL_MEMCPY_DEVICE_TO_HOST);
        if (copyOutputStatus != ACL_SUCCESS) {
            break;
        }
        passed = std::isfinite(actual) && std::fabs(actual - expected) <= 1.0e-5F + 1.0e-5F * std::fabs(expected);
    } while (false);

    cleanup();
    std::printf("POSITIVE %-28s %s (get=%d execute=%d sync=%d copy=%d workspace=%llu actual=%.9g expected=%.9g)\n",
                name, passed ? "PASSED" : "FAILED", getWorkspaceStatus, executeStatus, synchronizeStatus,
                copyOutputStatus, static_cast<unsigned long long>(workspaceSize), actual, expected);
    return passed;
}

int ListCases()
{
    const auto negativeCases = BuildNegativeCases();
    std::puts("api_name=aclnnSigmoidFocalLoss");
    std::puts("positive_weight_optional_null");
    std::puts("positive_reduction_optional_null");
    for (const auto& testCase : negativeCases) {
        std::puts(testCase.name);
    }
    std::printf("positive=2 negative=%zu api_name=aclnnSigmoidFocalLoss\n", negativeCases.size());
    return negativeCases.size() == 31 ? 0 : 1;
}

int RunPositiveSuite()
{
    size_t passed = 0;
    passed += RunPositiveDefault("weight_optional_null", false, true) ? 1U : 0U;
    passed += RunPositiveDefault("reduction_optional_null", true, false) ? 1U : 0U;
    std::printf("Positive default summary: %zu/2 passed\n", passed);
    return passed == 2 ? 0 : 1;
}

int RunNegativeSuite()
{
    const auto cases = BuildNegativeCases();
    size_t passed = 0;
    for (const auto& testCase : cases) {
        passed += RunNegativeCase(testCase) ? 1U : 0U;
    }
    std::printf("Negative validation summary: %zu/%zu passed\n", passed, cases.size());
    return passed == cases.size() ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s --list|--positive|--negative\n", argv[0]);
        return 2;
    }
    if (std::strcmp(argv[1], "--list") == 0) {
        return ListCases();
    }
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "FAILED: ACL initialization\n");
        return 1;
    }
    int result = 2;
    if (std::strcmp(argv[1], "--positive") == 0) {
        result = RunPositiveSuite();
    } else if (std::strcmp(argv[1], "--negative") == 0) {
        result = RunNegativeSuite();
    }
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    return result;
}
