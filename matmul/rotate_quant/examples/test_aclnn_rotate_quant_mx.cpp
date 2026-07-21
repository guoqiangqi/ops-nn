/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <acl/acl.h>
#include <aclnnop/aclnn_rotate_quant.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr size_t kGuardBytes = 256;
constexpr uint8_t kGuardValue = 0xa5;

struct CaseConfig {
    std::string name;
    std::vector<int64_t> xShape;
    int64_t k;
    bool multiRotation;
    aclDataType xType;
    aclDataType yType;
    const char* xTypeName;
    const char* yTypeName;
    int64_t axis;
    const char* roundMode;
    int64_t scaleAlg;
    double dstTypeMax;
    bool hasAlpha;
    float alpha;
    bool injectSpecialValues = false;
};

const std::vector<CaseConfig>& Cases()
{
    static const std::vector<CaseConfig> cases = {
        {"bf16_e4_alg0_k64_tail", {17, 128}, 64, false, ACL_BF16, ACL_FLOAT8_E4M3FN, "BF16",
         "FLOAT8_E4M3FN", -1, "rint", 0, 0.0, false, 0.0F},
        {"fp16_e4_alg1_k32_full_alpha", {32, 64}, 32, false, ACL_FLOAT16, ACL_FLOAT8_E4M3FN, "FLOAT16",
         "FLOAT8_E4M3FN", 1, "rint", 1, 0.0, true, 0.5F},
        {"bf16_e5_alg0_k128_rank1_min", {128}, 128, false, ACL_BF16, ACL_FLOAT8_E5M2, "BF16",
         "FLOAT8_E5M2", 0, "rint", 0, 0.0, false, 0.0F},
        {"fp16_e5_alg1_k128_multi_rank3", {3, 11, 256}, 128, true, ACL_FLOAT16, ACL_FLOAT8_E5M2, "FLOAT16",
         "FLOAT8_E5M2", -1, "rint", 1, 0.0, false, 0.0F},
        {"bf16_fp4_alg0_k32_n_tail_round", {16, 32}, 32, false, ACL_BF16, ACL_FLOAT4_E2M1, "BF16",
         "FLOAT4_E2M1", -1, "round", 0, 0.0, false, 0.0F},
        {"fp16_fp4_alg2_k64_multi_tail_alpha", {17, 128}, 64, true, ACL_FLOAT16, ACL_FLOAT4_E2M1, "FLOAT16",
         "FLOAT4_E2M1", -1, "rint", 2, 6.0, true, 0.5F},
        {"bf16_fp4_alg2_k128_rank7_floor", {1, 1, 1, 1, 1, 33, 256}, 128, true, ACL_BF16,
         ACL_FLOAT4_E2M1, "BF16", "FLOAT4_E2M1", 6, "floor", 2, 12.0, false, 0.0F},
        {"bf16_e4_invalid_alpha_special", {2, 64}, 64, false, ACL_BF16, ACL_FLOAT8_E4M3FN, "BF16",
         "FLOAT8_E4M3FN", -1, "rint", 0, 0.0, true, 1.0F, true},
        {"perf_bf16_e4_m1024_n256_k64", {1024, 256}, 64, false, ACL_BF16, ACL_FLOAT8_E4M3FN, "BF16",
         "FLOAT8_E4M3FN", -1, "rint", 0, 0.0, false, 0.0F},
        {"perf_fp16_e5_m1024_n1024_k128", {1024, 1024}, 128, true, ACL_FLOAT16, ACL_FLOAT8_E5M2, "FLOAT16",
         "FLOAT8_E5M2", -1, "rint", 1, 0.0, false, 0.0F},
        {"perf_bf16_fp4_m1024_n256_k128", {1024, 256}, 128, true, ACL_BF16, ACL_FLOAT4_E2M1, "BF16",
         "FLOAT4_E2M1", -1, "rint", 2, 12.0, true, 0.5F},
    };
    return cases;
}

const CaseConfig* FindCase(const std::string& name)
{
    for (const auto& config : Cases()) {
        if (config.name == name) {
            return &config;
        }
    }
    return nullptr;
}

bool Check(aclError actual, const char* operation)
{
    if (actual == ACL_SUCCESS) {
        return true;
    }
    std::cerr << operation << " failed: " << actual << '\n';
    return false;
}

int64_t ElementCount(const std::vector<int64_t>& shape)
{
    return std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

uint16_t FloatToBf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<uint16_t>(bits >> 16U);
}

uint16_t FloatToFp16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
    int32_t exponent = static_cast<int32_t>((bits >> 23U) & 0xffU) - 127 + 15;
    uint32_t mantissa = bits & 0x7fffffU;
    if (exponent <= 0) {
        if (exponent < -10) {
            return sign;
        }
        mantissa = (mantissa | 0x800000U) >> static_cast<uint32_t>(1 - exponent);
        mantissa += 0xfffU + ((mantissa >> 13U) & 1U);
        return static_cast<uint16_t>(sign | (mantissa >> 13U));
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00U);
    }
    mantissa += 0xfffU + ((mantissa >> 13U) & 1U);
    if ((mantissa & 0x800000U) != 0) {
        mantissa = 0;
        ++exponent;
        if (exponent >= 31) {
            return static_cast<uint16_t>(sign | 0x7c00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exponent) << 10U) | (mantissa >> 13U));
}

uint64_t Fnv1a(const uint8_t* data, size_t size)
{
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string HexHash(const std::vector<uint8_t>& bytes, size_t size)
{
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << Fnv1a(bytes.data(), size);
    return out.str();
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer()
    {
        if (data_ != nullptr) {
            aclrtFree(data_);
        }
    }

    bool Allocate(size_t size)
    {
        size_ = size;
        return Check(aclrtMalloc(&data_, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }

    bool CopyFrom(const void* source, size_t size)
    {
        return size <= size_ &&
               Check(aclrtMemcpy(data_, size_, source, size, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
    }

    bool CopyTo(void* destination, size_t size) const
    {
        return size <= size_ &&
               Check(aclrtMemcpy(destination, size, data_, size, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy D2H");
    }

    void* Get() const { return data_; }
    size_t Size() const { return size_; }

private:
    void* data_ = nullptr;
    size_t size_ = 0;
};

class Tensor {
public:
    Tensor() = default;
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
        }
    }

    bool Create(const std::vector<int64_t>& shape, aclDataType type, void* deviceAddress)
    {
        shape_ = shape;
        strides_ = ContiguousStrides(shape_);
        tensor_ = aclCreateTensor(shape_.data(), shape_.size(), type, strides_.data(), 0, ACL_FORMAT_ND,
                                  shape_.data(), shape_.size(), deviceAddress);
        if (tensor_ == nullptr) {
            std::cerr << "aclCreateTensor failed\n";
            return false;
        }
        return true;
    }

    aclTensor* Get() const { return tensor_; }

private:
    aclTensor* tensor_ = nullptr;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
};

bool WriteBinary(const std::filesystem::path& path, const std::vector<uint8_t>& bytes, size_t size)
{
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!output.good()) {
        std::cerr << "write failed: " << path << '\n';
        return false;
    }
    return true;
}

bool GuardIntact(const std::vector<uint8_t>& bytes, size_t validBytes)
{
    for (size_t i = validBytes; i < bytes.size(); ++i) {
        if (bytes[i] != kGuardValue) {
            std::cerr << "guard corruption at byte " << i - validBytes << ", value=0x" << std::hex
                      << static_cast<unsigned>(bytes[i]) << std::dec << '\n';
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: " << argv[0]
                  << " CASE_NAME [OUTPUT_DIR [WARMUPS [MEASURED_RUNS]]]\navailable cases:\n";
        for (const auto& config : Cases()) {
            std::cerr << "  " << config.name << '\n';
        }
        return 2;
    }
    const CaseConfig* config = FindCase(argv[1]);
    if (config == nullptr) {
        std::cerr << "unknown case: " << argv[1] << '\n';
        return 2;
    }
    const std::filesystem::path outputDir =
        argc > 2 ? argv[2] : std::filesystem::path("artifacts") / config->name;
    constexpr int32_t deviceId = 0;
    const int warmups = argc > 3 ? std::stoi(argv[3]) : 2;
    const int measuredRuns = argc > 4 ? std::stoi(argv[4]) : 5;
    if (warmups < 0 || measuredRuns <= 0) {
        std::cerr << "WARMUPS must be >= 0 and MEASURED_RUNS must be > 0\n";
        return 2;
    }

    const std::vector<int64_t>& xShape = config->xShape;
    const int64_t n = xShape.back();
    const int64_t m = ElementCount(xShape) / n;
    const int64_t k = config->k;
    const int64_t rotationCount = n / k;
    const std::vector<int64_t> rotationShape =
        config->multiRotation ? std::vector<int64_t>{rotationCount, k, k} : std::vector<int64_t>{k, k};
    const std::vector<int64_t> yShape = xShape;
    std::vector<int64_t> scaleShape(xShape.begin(), xShape.end() - 1);
    scaleShape.push_back((n + 63) / 64);
    scaleShape.push_back(2);
    const size_t xBytes = static_cast<size_t>(ElementCount(xShape)) * sizeof(uint16_t);
    const size_t rotationBytes = static_cast<size_t>(ElementCount(rotationShape)) * sizeof(uint16_t);
    const size_t yBytes = config->yType == ACL_FLOAT4_E2M1
                              ? static_cast<size_t>((ElementCount(yShape) + 1) / 2)
                              : static_cast<size_t>(ElementCount(yShape));
    const size_t scaleBytes = static_cast<size_t>(ElementCount(scaleShape));

    std::vector<uint16_t> xHost(ElementCount(xShape));
    for (size_t i = 0; i < xHost.size(); ++i) {
        const int centered = static_cast<int>((i * 37 + 11) % 257) - 128;
        const float value = static_cast<float>(centered) / 32.0F;
        xHost[i] = config->xType == ACL_BF16 ? FloatToBf16(value) : FloatToFp16(value);
    }
    if (config->injectSpecialValues && xHost.size() >= 3) {
        xHost[0] = config->xType == ACL_BF16 ? 0x7f80U : 0x7c00U;
        xHost[1] = config->xType == ACL_BF16 ? 0xff80U : 0xfc00U;
        xHost[2] = config->xType == ACL_BF16 ? 0x7fc1U : 0x7e01U;
    }
    const uint16_t zero = config->xType == ACL_BF16 ? FloatToBf16(0.0F) : FloatToFp16(0.0F);
    const uint16_t one = config->xType == ACL_BF16 ? FloatToBf16(1.0F) : FloatToFp16(1.0F);
    std::vector<uint16_t> rotationHost(ElementCount(rotationShape), zero);
    const int64_t storedRotations = config->multiRotation ? rotationCount : 1;
    for (int64_t rotation = 0; rotation < storedRotations; ++rotation) {
        for (int64_t i = 0; i < k; ++i) {
            rotationHost[(rotation * k + i) * k + i] = one;
        }
    }

    if (!Check(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    int exitCode = 1;
    {
        if (!Check(aclrtSetDevice(deviceId), "aclrtSetDevice")) {
            goto cleanup;
        }
        deviceSet = true;
        if (!Check(aclrtCreateStream(&stream), "aclrtCreateStream")) {
            goto cleanup;
        }

        {
            DeviceBuffer xDevice;
            DeviceBuffer rotationDevice;
            DeviceBuffer alphaDevice;
            DeviceBuffer yDevice;
            DeviceBuffer scaleDevice;
            if (!xDevice.Allocate(xBytes) || !rotationDevice.Allocate(rotationBytes) ||
                !yDevice.Allocate(yBytes + kGuardBytes) || !scaleDevice.Allocate(scaleBytes + kGuardBytes) ||
                !xDevice.CopyFrom(xHost.data(), xBytes) ||
                !rotationDevice.CopyFrom(rotationHost.data(), rotationBytes)) {
                goto cleanup;
            }

            Tensor xTensor;
            Tensor rotationTensor;
            Tensor alphaTensor;
            Tensor yTensor;
            Tensor scaleTensor;
            if (!xTensor.Create(xShape, config->xType, xDevice.Get()) ||
                !rotationTensor.Create(rotationShape, config->xType, rotationDevice.Get()) ||
                !yTensor.Create(yShape, config->yType, yDevice.Get()) ||
                !scaleTensor.Create(scaleShape, ACL_FLOAT8_E8M0, scaleDevice.Get())) {
                goto cleanup;
            }
            if (config->hasAlpha) {
                const uint16_t alphaValue = FloatToBf16(config->alpha);
                if (!alphaDevice.Allocate(sizeof(alphaValue)) ||
                    !alphaDevice.CopyFrom(&alphaValue, sizeof(alphaValue)) ||
                    !alphaTensor.Create({1}, ACL_BF16, alphaDevice.Get())) {
                    goto cleanup;
                }
            }

            std::vector<uint8_t> yOutput(yBytes + kGuardBytes);
            std::vector<uint8_t> scaleOutput(scaleBytes + kGuardBytes);
            std::vector<double> elapsedUs;
            std::string expectedYHash;
            std::string expectedScaleHash;
            uint64_t observedWorkspaceSize = 0;

            for (int run = 0; run < warmups + measuredRuns; ++run) {
                std::vector<uint8_t> yInitial(yBytes + kGuardBytes, kGuardValue);
                std::vector<uint8_t> scaleInitial(scaleBytes + kGuardBytes, kGuardValue);
                if (!yDevice.CopyFrom(yInitial.data(), yInitial.size()) ||
                    !scaleDevice.CopyFrom(scaleInitial.data(), scaleInitial.size())) {
                    goto cleanup;
                }

                uint64_t workspaceSize = 0;
                aclOpExecutor* executor = nullptr;
                char roundMode[16] = {};
                std::strncpy(roundMode, config->roundMode, sizeof(roundMode) - 1);
                aclnnStatus status = aclnnRotateQuantGetWorkspaceSize(
                    xTensor.Get(), rotationTensor.Get(), config->hasAlpha ? alphaTensor.Get() : nullptr, config->axis,
                    roundMode, config->scaleAlg, config->dstTypeMax, false, yTensor.Get(), scaleTensor.Get(),
                    &workspaceSize, &executor);
                if (status != ACL_SUCCESS || executor == nullptr) {
                    std::cerr << "aclnnRotateQuantGetWorkspaceSize failed: " << status << '\n';
                    goto cleanup;
                }
                if (run == 0) {
                    observedWorkspaceSize = workspaceSize;
                } else if (workspaceSize != observedWorkspaceSize) {
                    std::cerr << "workspace size changed across repeats\n";
                    goto cleanup;
                }

                DeviceBuffer workspace;
                if (workspaceSize > 0 && !workspace.Allocate(workspaceSize)) {
                    goto cleanup;
                }
                const auto start = std::chrono::steady_clock::now();
                status = aclnnRotateQuant(workspace.Get(), workspaceSize, executor, stream);
                if (status != ACL_SUCCESS) {
                    std::cerr << "aclnnRotateQuant failed: " << status << '\n';
                    goto cleanup;
                }
                const aclError syncStatus = aclrtSynchronizeStream(stream);
                if (syncStatus != ACL_SUCCESS) {
                    std::cerr << "aclrtSynchronizeStream failed after submission: " << syncStatus
                              << "; exiting without freeing potentially in-flight device buffers\n";
                    std::cerr.flush();
                    std::_Exit(70);
                }
                const auto stop = std::chrono::steady_clock::now();

                if (!yDevice.CopyTo(yOutput.data(), yOutput.size()) ||
                    !scaleDevice.CopyTo(scaleOutput.data(), scaleOutput.size()) ||
                    !GuardIntact(yOutput, yBytes) || !GuardIntact(scaleOutput, scaleBytes)) {
                    goto cleanup;
                }

                if (run >= warmups) {
                    elapsedUs.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
                    const std::string yHash = HexHash(yOutput, yBytes);
                    const std::string scaleHash = HexHash(scaleOutput, scaleBytes);
                    if (expectedYHash.empty()) {
                        expectedYHash = yHash;
                        expectedScaleHash = scaleHash;
                    } else if (yHash != expectedYHash || scaleHash != expectedScaleHash) {
                        std::cerr << "output mismatch across measured repeats\n";
                        goto cleanup;
                    }
                }
            }

            std::filesystem::create_directories(outputDir);
            if (!WriteBinary(outputDir / "y.bin", yOutput, yBytes) ||
                !WriteBinary(outputDir / "scale.bin", scaleOutput, scaleBytes)) {
                goto cleanup;
            }
            const double elapsedSum = std::accumulate(elapsedUs.begin(), elapsedUs.end(), 0.0);
            std::ofstream metadata(outputDir / "metadata.json");
            metadata << "{\n"
                     << "  \"case\": \"" << config->name << "\",\n"
                     << "  \"shape\": {\"m\": " << m << ", \"n\": " << n << ", \"k\": " << k << "},\n"
                     << "  \"x_rank\": " << xShape.size() << ",\n"
                     << "  \"rotation_rank\": " << rotationShape.size() << ",\n"
                     << "  \"x_dtype\": \"" << config->xTypeName << "\",\n"
                     << "  \"y_dtype\": \"" << config->yTypeName << "\",\n"
                     << "  \"scale_dtype\": \"FLOAT8_E8M0\",\n"
                     << "  \"axis\": " << config->axis << ",\n"
                     << "  \"round_mode\": \"" << config->roundMode << "\",\n"
                     << "  \"scale_alg\": " << config->scaleAlg << ",\n"
                     << "  \"dst_type_max\": " << config->dstTypeMax << ",\n"
                     << "  \"has_alpha\": " << (config->hasAlpha ? "true" : "false") << ",\n"
                     << "  \"inject_special_values\": " << (config->injectSpecialValues ? "true" : "false") << ",\n"
                     << "  \"warmups\": " << warmups << ",\n"
                     << "  \"measured_runs\": " << measuredRuns << ",\n"
                     << "  \"mean_launch_sync_us\": " << std::fixed << std::setprecision(3)
                     << elapsedSum / elapsedUs.size() << ",\n"
                     << "  \"workspace_bytes\": " << observedWorkspaceSize << ",\n"
                     << "  \"y_bytes\": " << yBytes << ",\n"
                     << "  \"scale_bytes\": " << scaleBytes << ",\n"
                     << "  \"y_fnv1a64\": \"" << expectedYHash << "\",\n"
                     << "  \"scale_fnv1a64\": \"" << expectedScaleHash << "\",\n"
                     << "  \"repeat_bitwise_equal\": true,\n"
                     << "  \"guards_intact\": true\n"
                     << "}\n";
            if (!metadata.good()) {
                std::cerr << "write failed: " << outputDir / "metadata.json" << '\n';
                goto cleanup;
            }
            std::cout << "PASS output=" << outputDir << " y_hash=" << expectedYHash
                      << " scale_hash=" << expectedScaleHash << " workspace=" << observedWorkspaceSize << '\n';
            exitCode = 0;
        }
    }

cleanup:
    if (stream != nullptr && !Check(aclrtDestroyStream(stream), "aclrtDestroyStream")) {
        exitCode = 1;
    }
    if (deviceSet && !Check(aclrtResetDevice(deviceId), "aclrtResetDevice")) {
        exitCode = 1;
    }
    if (!Check(aclFinalize(), "aclFinalize")) {
        exitCode = 1;
    }
    return exitCode;
}
