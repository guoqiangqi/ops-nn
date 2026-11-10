/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Standalone device acceptance test. Link the modified libcust_opapi and CANN libraries.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_index_fill.h"

namespace {
bool outOfPlace = false;
void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
    }
}
struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(size_t bytes) { Check(aclrtMalloc(&ptr, std::max<size_t>(bytes, 32), ACL_MEM_MALLOC_HUGE_FIRST), "malloc"); }
    ~Buffer() { if (ptr) { aclrtFree(ptr); } }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Tensor {
    aclTensor* ptr;
    Tensor(const std::vector<int64_t>& shape, aclDataType dtype, const std::vector<int64_t>& strides,
           int64_t storageElements, void* data)
        : ptr(aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                              &storageElements, 1, data))
    {
        if (!ptr) { throw std::runtime_error("aclCreateTensor"); }
    }
    ~Tensor() { aclDestroyTensor(ptr); }
};
struct Scalar {
    aclScalar* ptr;
    explicit Scalar(double value) : ptr(aclCreateScalar(&value, ACL_DOUBLE))
    {
        if (!ptr) { throw std::runtime_error("aclCreateScalar"); }
    }
    ~Scalar() { aclDestroyScalar(ptr); }
};

size_t Product(const std::vector<int64_t>& shape)
{
    size_t result = 1;
    for (auto n : shape) { result *= n; }
    return result;
}

// T holds the storage bits. In particular uint16_t holds IEEE fp16 bits.
template <typename T>
void RunCase(aclDataType dtype, aclDataType indexType, const std::vector<int64_t>& shape, int64_t dim,
             double scalar, T fillBits, bool strided, bool emptyIndex, aclrtStream stream)
{
    const size_t count = Product(shape);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    if (strided) { for (auto& stride : strides) { stride *= 2; } }
    const size_t storageCount = std::max<size_t>(count * (strided ? 2 : 1), 1);
    std::vector<T> input(storageCount);
    for (size_t i = 0; i < storageCount; ++i) {
        if (dtype == ACL_DOUBLE) {
            // Includes signed zero, infinities, subnormals and a NaN payload in untouched positions.
            const uint64_t bits[] = {0x8000000000000000ULL, 1, 0x7ff0000000000000ULL,
                                     0x7ff8000000001234ULL, 0x3ff0000000000001ULL};
            const uint64_t raw = bits[i % 5];
            std::memcpy(&input[i], &raw, sizeof(T));
        } else if (dtype == ACL_BOOL) {
            input[i] = static_cast<T>(i % 2);
        } else {
            input[i] = static_cast<T>(i * 37 + 3);
        }
    }
    auto expected = input;
    const int64_t axis = shape.empty() ? 0 : (dim < 0 ? dim + shape.size() : dim);
    const int64_t axisSize = shape.empty() ? 1 : shape[axis];
    std::vector<int64_t> indices = emptyIndex ? std::vector<int64_t>{} :
        std::vector<int64_t>{-axisSize, 0, -1, axisSize - 1, 0};
    if (count != 0 && !emptyIndex) {
        for (size_t linear = 0; linear < count; ++linear) {
            size_t remainder = linear;
            size_t offset = 0;
            int64_t coordinate = 0;
            for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
                const int64_t c = remainder % shape[d];
                remainder /= shape[d];
                offset += c * strides[d];
                if (d == axis) { coordinate = c; }
            }
            if (coordinate == 0 || coordinate == axisSize - 1) { expected[offset] = fillBits; }
        }
    }
    Buffer selfData(input.size() * sizeof(T));
    Buffer outData(input.size() * sizeof(T));
    Buffer indexData(std::max<size_t>(indices.size() * 2 * sizeof(int64_t), 32));
    Tensor self(shape, dtype, strides, storageCount, selfData.ptr);
    Tensor out(shape, dtype, strides, storageCount, outData.ptr);
    std::vector<int64_t> indexStorage64(std::max<size_t>(indices.size() * 2, 1));
    std::vector<int32_t> indexStorage32(indexStorage64.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        indexStorage64[2 * i] = indices[i];
        indexStorage32[2 * i] = indices[i];
    }
    const size_t indexBytes = indexType == ACL_INT32 ? indexStorage32.size() * sizeof(int32_t) :
                                                       indexStorage64.size() * sizeof(int64_t);
    const void* indexHost = indexType == ACL_INT32 ? static_cast<void*>(indexStorage32.data()) :
                                                   static_cast<void*>(indexStorage64.data());
    Check(aclrtMemcpy(indexData.ptr, indexBytes, indexHost, indexBytes, ACL_MEMCPY_HOST_TO_DEVICE), "index copy");
    Tensor index({static_cast<int64_t>(indices.size())}, indexType, {2}, indexStorage64.size(), indexData.ptr);
    Scalar value(scalar);
    std::vector<T> actual(storageCount);
    uint64_t workspaceSize = UINT64_MAX;
    // Rebuild executors and restore the same input to check repeatability, rather than idempotence alone.
    for (int repeat = 0; repeat < 3; ++repeat) {
        const size_t bytes = input.size() * sizeof(T);
        Check(aclrtMemcpy(selfData.ptr, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "self copy");
        aclOpExecutor* executor = nullptr;
        workspaceSize = UINT64_MAX;
        auto outInitial = input;
        for (size_t linear = 0; linear < count; ++linear) {
            size_t remainder = linear;
            size_t offset = 0;
            for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
                offset += (remainder % shape[d]) * strides[d];
                remainder /= shape[d];
            }
            outInitial[offset] = static_cast<T>(0);
        }
        Check(aclrtMemcpy(outData.ptr, bytes, outInitial.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "out copy");
        Check(outOfPlace ? aclnnIndexFillGetWorkspaceSize(self.ptr, dim, index.ptr, value.ptr, out.ptr,
                                                          &workspaceSize, &executor) :
                           aclnnInplaceIndexFillGetWorkspaceSize(self.ptr, dim, index.ptr, value.ptr,
                                                                 &workspaceSize, &executor), "workspace");
        aclDataType actualType;
        Check(aclGetDataType(self.ptr, &actualType), "query input dtype");
        if (actualType != dtype) { throw std::runtime_error("caller tensor dtype was modified"); }
        if (workspaceSize == UINT64_MAX) { throw std::runtime_error("workspace size was not initialized"); }
        Buffer workspace(workspaceSize);
        Check(outOfPlace ? aclnnIndexFill(workspaceSize ? workspace.ptr : nullptr, workspaceSize, executor, stream) :
                           aclnnInplaceIndexFill(workspaceSize ? workspace.ptr : nullptr, workspaceSize, executor, stream), "execute");
        Check(aclrtSynchronizeStream(stream), "synchronize");
        Check(aclrtMemcpy(actual.data(), bytes, outOfPlace ? outData.ptr : selfData.ptr, bytes,
                          ACL_MEMCPY_DEVICE_TO_HOST), "result copy");
        if (outOfPlace) {
            std::vector<T> unchanged(storageCount);
            Check(aclrtMemcpy(unchanged.data(), bytes, selfData.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "input check");
            if (std::memcmp(unchanged.data(), input.data(), bytes) != 0) {
                throw std::runtime_error("out-of-place call modified input");
            }
        }
        if (std::memcmp(actual.data(), expected.data(), bytes) != 0) {
            throw std::runtime_error("bitwise mismatch: dtype=" + std::to_string(dtype) +
                                     " dim=" + std::to_string(dim));
        }
    }
    std::cout << "PASS api=" << (outOfPlace ? "outplace" : "inplace") << " dtype=" << dtype << " index=" << indexType << " dim=" << dim
              << " count=" << count << " strided=" << strided << " emptyIndex=" << emptyIndex
              << " workspace=" << workspaceSize << std::endl;
}

template <typename T>
void RunType(aclDataType dtype, double scalar, T bits, aclrtStream stream)
{
    const std::vector<std::vector<int64_t>> shapes = {{}, {33}, {2, 3, 5}, {2, 64, 7},
                                                     {2, 3, 1025}, {2, 2048, 7}, {2, 3, 9000}};
    for (auto indexType : {ACL_INT32, ACL_INT64}) {
        for (const auto& shape : shapes) {
            const int64_t rank = std::max<size_t>(shape.size(), 1);
            for (int64_t dim = -rank; dim < rank; ++dim) {
                RunCase(dtype, indexType, shape, dim, scalar, bits, false, false, stream);
            }
        }
        RunCase(dtype, indexType, {2, 3, 5}, -1, scalar, bits, true, false, stream);
        RunCase(dtype, indexType, {2, 3, 5}, 0, scalar, bits, true, false, stream);
        RunCase(dtype, indexType, {2, 3, 5}, -1, scalar, bits, true, true, stream);
        RunCase(dtype, indexType, {0, 3}, 0, scalar, bits, false, true, stream);
    }
}

std::pair<double, uint64_t> Measure(aclDataType dtype, const std::vector<int64_t>& shape,
                                    int64_t dim, bool strided, aclrtStream stream)
{
    const size_t elementBytes = dtype == ACL_DOUBLE || dtype == ACL_INT64 ? 8 :
                                (dtype == ACL_FLOAT16 ? 2 : 1);
    const size_t storageCount = Product(shape) * (strided ? 2 : 1);
    const size_t bytes = storageCount * elementBytes;
    Buffer selfData(bytes);
    Check(aclrtMemset(selfData.ptr, bytes, 0, bytes), "initialize benchmark");
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t d = static_cast<int64_t>(shape.size()) - 2; d >= 0; --d) {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    if (strided) { for (auto& stride : strides) { stride *= 2; } }
    Tensor self(shape, dtype, strides, storageCount, selfData.ptr);
    const int64_t axis = dim < 0 ? dim + shape.size() : dim;
    std::vector<int64_t> indices = {0, shape[axis] / 2, shape[axis] - 1};
    Buffer indexData(indices.size() * sizeof(int64_t));
    Check(aclrtMemcpy(indexData.ptr, indices.size() * sizeof(int64_t), indices.data(),
                      indices.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE), "benchmark index");
    Tensor index({3}, ACL_INT64, {1}, 3, indexData.ptr);
    Scalar value(1.0);
    std::vector<double> samples;
    uint64_t maxWorkspace = 0;
    for (int iteration = 0; iteration < 50; ++iteration) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnInplaceIndexFillGetWorkspaceSize(self.ptr, dim, index.ptr, value.ptr,
                                                   &workspaceSize, &executor), "benchmark workspace");
        Buffer workspace(workspaceSize);
        maxWorkspace = std::max(maxWorkspace, workspaceSize);
        const auto start = std::chrono::steady_clock::now();
        Check(aclnnInplaceIndexFill(workspaceSize ? workspace.ptr : nullptr, workspaceSize, executor, stream),
              "benchmark execute");
        Check(aclrtSynchronizeStream(stream), "benchmark synchronize");
        const auto end = std::chrono::steady_clock::now();
        if (iteration >= 10) {
            samples.push_back(std::chrono::duration<double, std::micro>(end - start).count());
        }
    }
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], maxWorkspace};
}

void Benchmark(aclrtStream stream)
{
    for (const auto& shape : std::vector<std::vector<int64_t>>{{1024, 1024}, {32, 128, 128}}) {
        for (int64_t dim : {0L, 1L, -1L}) {
            for (const auto pair : {std::pair<aclDataType, aclDataType>{ACL_INT8, ACL_BOOL},
                                    {ACL_UINT8, ACL_BOOL}, {ACL_DOUBLE, ACL_INT64}, {ACL_FLOAT16, ACL_FLOAT16}}) {
                for (bool strided : {false, true}) {
                    const auto baseline = Measure(pair.second, shape, dim, strided, stream);
                    const auto target = Measure(pair.first, shape, dim, strided, stream);
                    std::cout << "BENCH dtype=" << pair.first << " baseline=" << pair.second
                              << " rank=" << shape.size() << " dim=" << dim << " strided=" << strided
                              << " target_us=" << target.first << " baseline_us=" << baseline.first
                              << " ratio=" << target.first / baseline.first
                              << " workspace=" << target.second << " baseline_workspace=" << baseline.second
                              << std::endl;
                    if (target.second > baseline.second) { throw std::runtime_error("workspace regression"); }
                }
            }
        }
    }
}
} // namespace

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    aclrtStream stream = nullptr;
    try {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(device), "setDevice");
        Check(aclrtCreateStream(&stream), "createStream");
        if (argc > 2 && std::string(argv[2]) == "--benchmark") {
            Benchmark(stream);
        } else if (argc > 2 && std::string(argv[2]) == "--regression950") {
            for (bool mode : {false, true}) {
                outOfPlace = mode;
                RunType<int8_t>(ACL_INT8, -128.0, -128, stream);
                RunType<uint8_t>(ACL_UINT8, 255.0, 255, stream);
                RunType<int16_t>(ACL_INT16, -32768.0, -32768, stream);
                RunType<int32_t>(ACL_INT32, -2147483648.0, INT32_MIN, stream);
                RunType<int64_t>(ACL_INT64, -2147483649.0, -2147483649LL, stream);
                RunType<uint8_t>(ACL_BOOL, 1.0, 1, stream);
                RunType<float>(ACL_FLOAT, 1.5, 1.5f, stream);
                RunType<uint16_t>(ACL_BF16, 1.5, 0x3fc0, stream);
                RunType<uint16_t>(ACL_FLOAT16, 1.5, 0x3e00, stream);
                RunType<double>(ACL_DOUBLE, 1.0000000000000002, 1.0000000000000002, stream);
                RunType<double>(ACL_DOUBLE, -0.0, -0.0, stream);
            }
        } else {
            outOfPlace = argc > 2 && std::string(argv[2]) == "--outplace";
            RunType<int8_t>(ACL_INT8, -128.0, -128, stream);
            RunType<int8_t>(ACL_INT8, 127.0, 127, stream);
            RunType<uint8_t>(ACL_UINT8, 255.0, 255, stream);
            RunType<uint8_t>(ACL_UINT8, 128.0, 128, stream);
            RunType<double>(ACL_DOUBLE, 1.0000000000000002, 1.0000000000000002, stream);
            RunType<double>(ACL_DOUBLE, -0.0, -0.0, stream);
            RunType<double>(ACL_DOUBLE, std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::infinity(), stream);
            RunType<uint16_t>(ACL_FLOAT16, 1.5, 0x3e00, stream);
            RunType<uint16_t>(ACL_FLOAT16, -0.0, 0x8000, stream);
        }
        Check(aclrtDestroyStream(stream), "destroyStream");
        Check(aclrtResetDevice(device), "resetDevice");
        Check(aclFinalize(), "aclFinalize");
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
