/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * Formal ACLNN adapter. This file performs no quantization or reference calculation.
 */
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <unistd.h>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_mx_quant_v3.h"

namespace {
constexpr size_t GUARD = 32;
constexpr uint8_t SENTINEL = 0xA5;
using Bytes = std::vector<uint8_t>;
using Dims = std::vector<int64_t>;

void Check(aclError status)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error("ACL runtime error " + std::to_string(status));
    }
}

Dims ReadDims(std::istream& input)
{
    size_t count = 0;
    input >> count;
    if (count > 16) {
        throw std::runtime_error("Invalid descriptor rank");
    }
    Dims dims(count);
    for (auto& value : dims) {
        input >> value;
    }
    return dims;
}

Dims Strides(const Dims& shape)
{
    Dims result(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        result[i - 2] = result[i - 1] * shape[i - 1];
    }
    return result;
}

void Save(const std::string& path, const Bytes& bytes)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (!out) {
        throw std::runtime_error("Cannot write " + path);
    }
}

struct Buffer {
    void* base = nullptr;
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size)
    {
        Check(aclrtMalloc(&base, bytes + 2 * GUARD, ACL_MEM_MALLOC_HUGE_FIRST));
        Check(aclrtMemset(base, bytes + 2 * GUARD, SENTINEL, bytes + 2 * GUARD));
    }
    ~Buffer()
    {
        if (base != nullptr) {
            aclrtFree(base);
        }
    }
    void* Data() const { return static_cast<uint8_t*>(base) + GUARD; }
    Bytes Read() const
    {
        Bytes data(bytes + 2 * GUARD);
        Check(aclrtMemcpy(data.data(), data.size(), base, data.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        return data;
    }
    void Dump(const std::string& directory, const std::string& name) const
    {
        auto all = Read();
        Save(directory + "/" + name + ".bin", Bytes(all.begin() + GUARD, all.end() - GUARD));
        Bytes guards(all.begin(), all.begin() + GUARD);
        guards.insert(guards.end(), all.end() - GUARD, all.end());
        Save(directory + "/" + name + "_guards.bin", guards);
    }
};

using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
Tensor MakeTensor(const Dims& shape, const Dims& stride, int type, int format, void* data, bool null,
                  const Dims& storageShape = {})
{
    if (null) {
        return Tensor(nullptr, aclDestroyTensor);
    }
    const auto& storage = storageShape.empty() ? shape : storageShape;
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), static_cast<aclDataType>(type), stride.data(), 0,
                                        static_cast<aclFormat>(format), storage.data(), storage.size(), data);
    if (tensor == nullptr) {
        throw std::runtime_error("aclCreateTensor failed before operator validation");
    }
    return Tensor(tensor, aclDestroyTensor);
}

void Describe(std::ostream& out, const aclTensor* tensor, const std::string& name)
{
    if (tensor == nullptr) {
        return;
    }
    int64_t* dims = nullptr;
    uint64_t count = 0;
    aclDataType type;
    Check(aclGetViewShape(tensor, &dims, &count));
    Check(aclGetDataType(tensor, &type));
    out << ",\"" << name << "_shape\":[";
    for (uint64_t i = 0; i < count; ++i) {
        out << (i == 0 ? "" : ",") << dims[i];
    }
    out << "],\"" << name << "_dtype_code\":" << static_cast<int>(type);
    // Follow the repository non_zero ACLNN example for returned shape ownership.
    delete[] dims;
}

void Run(const std::string& config, const std::string& directory, const std::string& library, int device)
{
    std::ifstream input(config);
    Dims xShape = ReadDims(input), yShape = ReadDims(input), sShape = ReadDims(input), stride = ReadDims(input);
    int xType, yType, sType, xFormat, yFormat, sFormat, nullTensor;
    int64_t axis, dstType, blockSize, scaleAlg;
    double maximum, low;
    size_t xBytes, yBytes, sBytes;
    int64_t expectedStatus;
    std::string mode;
    input >> xType >> yType >> sType >> xFormat >> yFormat >> sFormat >> nullTensor;
    input >> axis >> dstType >> blockSize >> scaleAlg >> maximum >> low >> mode;
    input >> xBytes >> yBytes >> sBytes >> expectedStatus;
    if (!input) {
        throw std::runtime_error("Malformed runner configuration");
    }
    void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        throw std::runtime_error(dlerror());
    }
    auto query = reinterpret_cast<decltype(&aclnnDynamicMxQuantV3GetWorkspaceSize)>(
        dlsym(handle, "aclnnDynamicMxQuantV3GetWorkspaceSize"));
    auto execute = reinterpret_cast<decltype(&aclnnDynamicMxQuantV3)>(dlsym(handle, "aclnnDynamicMxQuantV3"));
    if (query == nullptr || execute == nullptr) {
        throw std::runtime_error("Formal V3 symbols unavailable in explicit opapi library");
    }
    Dl_info symbolInfo{};
    if (dladdr(reinterpret_cast<void*>(query), &symbolInfo) == 0) {
        throw std::runtime_error("Cannot resolve loaded V3 symbol origin");
    }
    std::ofstream(directory + "/symbol-library.txt") << symbolInfo.dli_fname;
    (void)device; // Device lifetime is shared by the batch in main().
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream));
    {
        Buffer x(xBytes), y(yBytes), scale(sBytes);
        std::ifstream source(directory + "/input_storage.bin", std::ios::binary);
        Bytes data((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
        if (data.size() != xBytes) {
            throw std::runtime_error("Input storage length");
        }
        if (xBytes != 0) {
            Check(aclrtMemcpy(x.Data(), xBytes, data.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }
        // Strided views may contain physical gaps beyond the logical element count.
        // Describe the complete backing storage so ACLNN can validate and copy it.
        const size_t itemBytes = xType == ACL_FLOAT ? sizeof(float) : sizeof(uint16_t);
        const Dims storageShape = stride == Strides(xShape) ? xShape : Dims{static_cast<int64_t>(xBytes / itemBytes)};
        auto xt = MakeTensor(xShape, stride, xType, xFormat, x.Data(), nullTensor == 1, storageShape);
        auto yt = MakeTensor(yShape, Strides(yShape), yType, yFormat, y.Data(), nullTensor == 2);
        auto st = MakeTensor(sShape, Strides(sShape), sType, sFormat, scale.Data(), nullTensor == 3);
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        char* roundMode = mode == "NULL" ? nullptr : (mode == "EMPTY" ? const_cast<char*>("") : mode.data());
        auto queryStatus = query(xt.get(), axis, roundMode, dstType, blockSize, scaleAlg, maximum, low, yt.get(),
                                 st.get(), &workspaceSize, &executor);
        int64_t executeStatus = -1, syncStatus = -1;
        int launches = 0;
        std::unique_ptr<void, decltype(&aclrtFree)> workspace(nullptr, aclrtFree);
        if (queryStatus == 0 && expectedStatus == 0) {
            void* address = nullptr;
            if (workspaceSize != 0) {
                Check(aclrtMalloc(&address, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
                workspace.reset(address);
            }
            ++launches;
            executeStatus = execute(workspace.get(), workspaceSize, executor, stream);
            syncStatus = aclrtSynchronizeStream(stream);
        }
        x.Dump(directory, "input_storage_after");
        y.Dump(directory, "y");
        scale.Dump(directory, "scale");
        auto yAll = y.Read(), sAll = scale.Read();
        bool unchanged = std::all_of(yAll.begin(), yAll.end(), [](uint8_t b) { return b == SENTINEL; }) &&
                         std::all_of(sAll.begin(), sAll.end(), [](uint8_t b) { return b == SENTINEL; });
        std::ofstream result(directory + "/native.json");
        result << "{\"get_workspace_status\":" << queryStatus << ",\"execute_status\":" << executeStatus
               << ",\"synchronize_status\":" << syncStatus << ",\"launch_count\":" << launches
               << ",\"output_unchanged\":" << (unchanged ? "true" : "false");
        Describe(result, yt.get(), "y");
        Describe(result, st.get(), "scale");
        result << "}\n";
        std::ifstream maps("/proc/self/maps");
        std::ofstream(directory + "/loaded-maps.txt") << maps.rdbuf();
    }
    Check(aclrtDestroyStream(stream));
    dlclose(handle); // main holds the library through the entire device lifetime.
}
} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--self-check") {
        std::cout << "formal ACLNN adapter ready; device executions=0\n";
        return 0;
    }
    if (argc != 5) {
        std::cerr << "Usage: runner CONFIG OUTPUT_DIRECTORY OPAPI_LIBRARY DEVICE\n";
        return 2;
    }
    try {
        const int device = std::stoi(argv[4]);
        void* library = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            throw std::runtime_error(dlerror());
        }
        Check(aclInit(nullptr));
        Check(aclrtSetDevice(device));
        int failures = 0;
        if (std::string(argv[1]) == "--batch") {
            std::ifstream batch(argv[2]);
            if (!batch) {
                throw std::runtime_error("Cannot read batch manifest");
            }
            std::string config, directory;
            while (batch >> std::quoted(config) >> std::quoted(directory)) {
                std::cout.flush();
                std::cerr.flush();
                std::fflush(nullptr);
                int savedOut = dup(STDOUT_FILENO), savedErr = dup(STDERR_FILENO);
                FILE* log = std::fopen((directory + "/device.log").c_str(), "w");
                if (!log) {
                    throw std::runtime_error("Cannot create case log");
                }
                dup2(fileno(log), STDOUT_FILENO);
                dup2(fileno(log), STDERR_FILENO);
                try {
                    Run(config, directory, argv[3], device);
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                    ++failures;
                }
                std::cout.flush();
                std::cerr.flush();
                std::fflush(nullptr);
                dup2(savedOut, STDOUT_FILENO);
                dup2(savedErr, STDERR_FILENO);
                close(savedOut);
                close(savedErr);
                std::fclose(log);
                std::cout << "completed " << directory << std::endl;
            }
        } else {
            Run(argv[1], argv[2], argv[3], device);
        }
        Check(aclFinalize());
        dlclose(library);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
