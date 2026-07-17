#define CASE_N 8192
#define CASE_C 4096
#define CASE_ACL_DTYPE ACL_FLOAT16
#define CASE_ELEMENT_BYTES 2

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_softmax_cross_entropy_with_logits.h"

#ifndef CASE_N
#error CASE_N must be defined by the example main.cpp
#endif
#ifndef CASE_C
#error CASE_C must be defined by the example main.cpp
#endif
#ifndef CASE_ACL_DTYPE
#error CASE_ACL_DTYPE must be defined by the example main.cpp
#endif
#ifndef CASE_ELEMENT_BYTES
#error CASE_ELEMENT_BYTES must be defined by the example main.cpp
#endif

namespace {

class AclResources {
public:
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::vector<aclTensor *> tensors;
    std::vector<void *> deviceBuffers;

    ~AclResources()
    {
        for (auto *tensor : tensors) {
            if (tensor != nullptr) {
                aclDestroyTensor(tensor);
            }
        }
        for (void *buffer : deviceBuffers) {
            if (buffer != nullptr) {
                aclrtFree(buffer);
            }
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

bool CheckedMultiply(size_t lhs, size_t rhs, size_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool ReadFileExact(const std::filesystem::path &path, size_t expectedSize, std::vector<uint8_t> &data)
{
    std::error_code error;
    const auto actualSize = std::filesystem::file_size(path, error);
    if (error || actualSize != expectedSize) {
        std::cerr << "[ERROR] input size mismatch: " << path << ", expected=" << expectedSize
                  << ", actual=" << (error ? -1 : static_cast<int64_t>(actualSize)) << '\n';
        return false;
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        std::cerr << "[ERROR] cannot open input: " << path << '\n';
        return false;
    }
    data.resize(expectedSize);
    stream.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(expectedSize));
    if (!stream || stream.gcount() != static_cast<std::streamsize>(expectedSize)) {
        std::cerr << "[ERROR] short read: " << path << '\n';
        return false;
    }
    return true;
}

bool WriteFileExact(const std::filesystem::path &path, const std::vector<uint8_t> &data)
{
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        std::cerr << "[ERROR] cannot open output: " << path << '\n';
        return false;
    }
    stream.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!stream) {
        std::cerr << "[ERROR] write failed: " << path << '\n';
        return false;
    }
    return true;
}

int ParseDeviceId()
{
    const char *value = std::getenv("DEVICE_ID");
    if (value == nullptr || *value == '\0') {
        return 0;
    }
    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed < 0 || parsed > std::numeric_limits<int32_t>::max()) {
        std::cerr << "[ERROR] invalid DEVICE_ID: " << value << '\n';
        return -1;
    }
    return static_cast<int>(parsed);
}

bool CheckAcl(aclError status, const char *operation)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    const char *recent = aclGetRecentErrMsg();
    std::cerr << "[ERROR] " << operation << " failed, status=" << status;
    if (recent != nullptr) {
        std::cerr << ", detail=" << recent;
    }
    std::cerr << '\n';
    return false;
}

aclTensor *CreateTensor(AclResources &resources, const std::vector<int64_t> &shape, aclDataType dataType,
                        const std::vector<uint8_t> *hostData, size_t byteSize)
{
    void *deviceAddress = nullptr;
    if (!CheckAcl(aclrtMalloc(&deviceAddress, byteSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return nullptr;
    }
    resources.deviceBuffers.push_back(deviceAddress);
    if (hostData != nullptr &&
        !CheckAcl(aclrtMemcpy(deviceAddress, byteSize, hostData->data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE),
                  "aclrtMemcpy H2D")) {
        return nullptr;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t index = shape.size(); index > 1; --index) {
        strides[index - 2] = strides[index - 1] * shape[index - 1];
    }
    aclTensor *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddress);
    if (tensor == nullptr) {
        std::cerr << "[ERROR] aclCreateTensor returned nullptr\n";
        return nullptr;
    }
    resources.tensors.push_back(tensor);
    return tensor;
}

}  // namespace

int main()
{
    constexpr int64_t rowCount = CASE_N;
    constexpr int64_t classCount = CASE_C;
    constexpr size_t elementBytes = CASE_ELEMENT_BYTES;
    static_assert(rowCount > 0 && classCount > 0, "shape must be positive");

    size_t inputElements = 0;
    size_t inputBytes = 0;
    size_t lossBytes = 0;
    if (!CheckedMultiply(static_cast<size_t>(rowCount), static_cast<size_t>(classCount), inputElements) ||
        !CheckedMultiply(inputElements, elementBytes, inputBytes) ||
        !CheckedMultiply(static_cast<size_t>(rowCount), elementBytes, lossBytes)) {
        std::cerr << "[ERROR] tensor size overflow\n";
        return 1;
    }

    std::vector<uint8_t> featuresHost;
    std::vector<uint8_t> labelsHost;
    if (!ReadFileExact("../input/features.bin", inputBytes, featuresHost) ||
        !ReadFileExact("../input/labels.bin", inputBytes, labelsHost)) {
        return 1;
    }

    AclResources resources;
    const int deviceId = ParseDeviceId();
    if (deviceId < 0) {
        return 1;
    }
    resources.deviceId = deviceId;
    if (!CheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!CheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!CheckAcl(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    const std::vector<int64_t> inputShape{rowCount, classCount};
    const std::vector<int64_t> lossShape{rowCount};
    auto *features = CreateTensor(resources, inputShape, CASE_ACL_DTYPE, &featuresHost, inputBytes);
    auto *labels = CreateTensor(resources, inputShape, CASE_ACL_DTYPE, &labelsHost, inputBytes);
    auto *loss = CreateTensor(resources, lossShape, CASE_ACL_DTYPE, nullptr, lossBytes);
    auto *backprop = CreateTensor(resources, inputShape, CASE_ACL_DTYPE, nullptr, inputBytes);
    if (features == nullptr || labels == nullptr || loss == nullptr || backprop == nullptr) {
        return 1;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    if (!CheckAcl(aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(
                      features, labels, loss, backprop, &workspaceSize, &executor),
                  "aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize") || executor == nullptr) {
        if (executor == nullptr) {
            std::cerr << "[ERROR] ACLNN executor is nullptr\n";
        }
        return 1;
    }

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        if (!CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace aclrtMalloc")) {
            return 1;
        }
        resources.deviceBuffers.push_back(workspace);
    }
    if (!CheckAcl(aclnnSoftmaxCrossEntropyWithLogits(workspace, workspaceSize, executor, resources.stream),
                  "aclnnSoftmaxCrossEntropyWithLogits") ||
        !CheckAcl(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }

    std::vector<uint8_t> lossResult(lossBytes);
    std::vector<uint8_t> backpropResult(inputBytes);
    if (!CheckAcl(aclrtMemcpy(lossResult.data(), lossBytes, resources.deviceBuffers[2], lossBytes,
                              ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy loss D2H") ||
        !CheckAcl(aclrtMemcpy(backpropResult.data(), inputBytes, resources.deviceBuffers[3], inputBytes,
                              ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy backprop D2H")) {
        return 1;
    }
    std::filesystem::create_directories("../output");
    if (!WriteFileExact("../output/npu_loss.bin", lossResult) ||
        !WriteFileExact("../output/npu_backprop.bin", backpropResult)) {
        return 1;
    }
    std::cout << "[PASS] ACLNN execution completed: shape=[" << rowCount << ',' << classCount << "]\n";
    return 0;
}
