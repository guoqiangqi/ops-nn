#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <fcntl.h>
#include <cstring>
#include <map>
#include <regex>


#include "acl/acl.h"
#include "aclnn_silu_grad.h"

#define SUCCESS 0
#define FAILED 1

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR]  " fmt "\n", ##args)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)



// --- Utility functions for file I/O and tensor creation ---

bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize)
{
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        ERROR_LOG("Failed to open file: %s", filePath.c_str());
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    fileSize = static_cast<size_t>(size);

    if (fileSize > bufferSize) {
        ERROR_LOG("File size (%zu) is larger than buffer size (%zu). If the use case file has been modified, please add '--build' in your command", fileSize, bufferSize);
        file.close();
        return false;
    }

    if (!file.read(static_cast<char *>(buffer), size)) {
        ERROR_LOG("Failed to read the entire file: %s", filePath.c_str());
        file.close();
        return false;
    }

    file.close();
    return true;
}


bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed, buffer is nullptr.");
        return false;
    }

    size_t lastSlash = filePath.find_last_of('/');
    if (lastSlash != std::string::npos) {
        std::string dirPath = filePath.substr(0, lastSlash);
        std::string cmd = "mkdir -p " + dirPath;
        int ret = system(cmd.c_str());
        if (ret != 0) {
            ERROR_LOG("Failed to create directory: %s", dirPath.c_str());
            return false;
        }
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        ERROR_LOG("Failed to open file: %s", filePath.c_str());
        return false;
    }

    const char *data = static_cast<const char *>(buffer);
    size_t bytesWritten = 0;
    const size_t chunkSize = 1024 * 1024 * 1024; // 1GB chunk size

    while (bytesWritten < size) {
        size_t bytesToWrite = std::min(chunkSize, size - bytesWritten);
        ssize_t writeResult = write(fd, data + bytesWritten, bytesToWrite);

        if (writeResult < 0) {
            ERROR_LOG("Write file failed with error.");
            close(fd);
            return false;
        }
        
        bytesWritten += static_cast<size_t>(writeResult);

        if (static_cast<size_t>(writeResult) != bytesToWrite) {
            ERROR_LOG("Partial write occurred. Wrote %zu of %zu bytes.", static_cast<size_t>(writeResult), bytesToWrite);
            break;
        }
    }

    close(fd);

    if (bytesWritten != size) {
        ERROR_LOG("Write file size mismatch. Expected %zu, but wrote %zu.", size, bytesWritten);
        return false;
    }

    return true;
}

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return FAILED);
    return SUCCESS;
}

template <typename T>
int CreateInputTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);
    
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return FAILED);
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return FAILED);
    return SUCCESS;
}

int CreateOutputTensor(const std::vector<int64_t> &shape, size_t type_size, void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * type_size;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);
    
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return FAILED);
    return SUCCESS;
}

// --- Helper: Parse Python-style shape dict string: {'name': [(d1, d2)], ...} ---
std::map<std::string, std::vector<int64_t>> ParseOutputShapesStr(const std::string& input) {
    std::map<std::string, std::vector<int64_t>> shapeMap;
    if (input.empty()) return shapeMap;

    // Regex to match: 'name': [(dim1, dim2, ...)]
    std::regex re(R"('(\w+)':\s*\[\(([\d,\s]+)\)\])");
    std::sregex_iterator next(input.begin(), input.end(), re);
    std::sregex_iterator end;

    while (next != end) {
        std::smatch match = *next;
        std::string name = match[1].str();
        std::string dims_str = match[2].str();

        std::vector<int64_t> dims;
        std::regex num_re(R"(\d+)");
        std::sregex_iterator num_next(dims_str.begin(), dims_str.end(), num_re);
        std::sregex_iterator num_end;

        while (num_next != num_end) {
            dims.push_back(std::stoll(num_next->str()));
            num_next++;
        }
        shapeMap[name] = dims;
        next++;
    }
    return shapeMap;
}


int run_case_float16_aligned_mixed_sign_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_mixed_sign_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_mixed_sign_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_mixed_sign_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_mixed_sign_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_mixed_sign_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_positive_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_positive_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_positive_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_positive_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_positive_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_positive_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_negative_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_negative_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_negative_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_negative_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_aligned_negative_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_aligned_negative_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_mixed_sign_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_mixed_sign_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_mixed_sign_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_mixed_sign_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_mixed_sign_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_mixed_sign_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_positive_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_positive_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_positive_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_positive_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_positive_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_positive_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_negative_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_negative_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_negative_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_negative_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_unaligned_negative_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float16_unaligned_negative_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<aclFloat16> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<aclFloat16> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<aclFloat16> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_mixed_sign_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_mixed_sign_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_mixed_sign_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_mixed_sign_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_mixed_sign_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_mixed_sign_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_positive_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_positive_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_positive_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_positive_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_positive_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_positive_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_negative_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_negative_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_negative_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_negative_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_aligned_negative_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_aligned_negative_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_mixed_sign_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_mixed_sign_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_mixed_sign_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_mixed_sign_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_mixed_sign_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_mixed_sign_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_positive_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_positive_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_positive_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_positive_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_positive_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_positive_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_negative_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_negative_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_negative_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_negative_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_unaligned_negative_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_float32_unaligned_negative_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<float> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(float));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<float> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(float));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(float), &dxDeviceAddr, aclDataType::ACL_FLOAT, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<float> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(float), dxDeviceAddr, dxSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_mixed_sign_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_mixed_sign_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_mixed_sign_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_mixed_sign_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_mixed_sign_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_mixed_sign_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_positive_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_positive_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_positive_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_positive_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_positive_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_positive_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_negative_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_negative_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {256};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {256};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {256};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_negative_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_negative_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20480};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20480};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20480};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_aligned_negative_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_aligned_negative_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262144};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262144};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262144};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_mixed_sign_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_mixed_sign_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_mixed_sign_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_mixed_sign_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_mixed_sign_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_mixed_sign_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_positive_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_positive_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_positive_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_positive_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_positive_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_positive_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_negative_small(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_negative_small_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {257};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {257};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {257};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_negative_medium(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_negative_medium_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {20481};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {20481};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {20481};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_unaligned_negative_large(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS

    // Scalar Inputs

    // Tensor Pointers
    void* dxDeviceAddr = nullptr;
    aclTensor* dxTensor = nullptr;
    void* dyDeviceAddr = nullptr;
    aclTensor* dyTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad";
    std::string defaultDataDir = casePath + "/op_test/silugrad_bfloat16_unaligned_negative_large_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'dy'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/dy.bin";
        std::vector<int64_t> dyShape = {262145};
        if (outputShapes.count("dy") > 0) {
            dyShape = outputShapes.at("dy");
            INFO_LOG("Output Shape Override applied for input dy");
        }
        size_t dySize = GetShapeSize(dyShape);
        std::vector<int16_t> dyHostData(dySize);
        size_t dyFileSize = 0;
        ReadFile(finalDataPath, dyFileSize, dyHostData.data(), dySize * sizeof(uint16_t));
        ret = CreateInputTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_BF16, &dyTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {262145};
        if (outputShapes.count("x") > 0) {
            xShape = outputShapes.at("x");
            INFO_LOG("Output Shape Override applied for input x");
        }
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'dx'
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) {
            dxShape = outputShapes.at("dx");
            INFO_LOG("Output Shape Override applied for output dx");
        }
        ret = CreateOutputTensor(dxShape, sizeof(uint16_t), &dxDeviceAddr, aclDataType::ACL_BF16, &dxTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSiluGradGetWorkspaceSize(dyTensor, xTensor, dxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSiluGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'dx'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/dx.bin";
        std::vector<int64_t> dxShape = {262145};
        if (outputShapes.count("dx") > 0) { dxShape = outputShapes.at("dx"); }
        size_t dxSize = GetShapeSize(dxShape);
        std::vector<int16_t> dxResultData(dxSize);
        ret = aclrtMemcpy(dxResultData.data(), dxSize * sizeof(uint16_t), dxDeviceAddr, dxSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, dxResultData.data(), dxSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (dxTensor) aclDestroyTensor(dxTensor);
    if (dxDeviceAddr) aclrtFree(dxDeviceAddr);
    if (dyTensor) aclDestroyTensor(dyTensor);
    if (dyDeviceAddr) aclrtFree(dyDeviceAddr);
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    std::string case_name;
    std::string timestamp;
    std::string output_shapes_str;

    // Robust argument parsing
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case_name") == 0 && i + 1 < argc) {
            case_name = argv[++i];
        } else if (strcmp(argv[i], "--timestamp") == 0 && i + 1 < argc) {
            timestamp = argv[++i];
        } else if (strcmp(argv[i], "--output_shapes") == 0 && i + 1 < argc) {
            output_shapes_str = argv[++i];
        }
    }

    if (case_name.empty() || timestamp.empty()) {
        std::cout << "Usage: " << argv[0] << " --case_name <case> --timestamp <ts> [--output_shapes <dict_str>]" << std::endl;
        return FAILED;
    }

    // Parse Output Shapes
    auto outputShapes = ParseOutputShapesStr(output_shapes_str);
    auto ret = FAILED;

    if (case_name == "float16_aligned_mixed_sign_small") {
        INFO_LOG("Running case: float16_aligned_mixed_sign_small");
        ret = run_case_float16_aligned_mixed_sign_small(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_mixed_sign_medium") {
        INFO_LOG("Running case: float16_aligned_mixed_sign_medium");
        ret = run_case_float16_aligned_mixed_sign_medium(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_mixed_sign_large") {
        INFO_LOG("Running case: float16_aligned_mixed_sign_large");
        ret = run_case_float16_aligned_mixed_sign_large(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_positive_small") {
        INFO_LOG("Running case: float16_aligned_positive_small");
        ret = run_case_float16_aligned_positive_small(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_positive_medium") {
        INFO_LOG("Running case: float16_aligned_positive_medium");
        ret = run_case_float16_aligned_positive_medium(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_positive_large") {
        INFO_LOG("Running case: float16_aligned_positive_large");
        ret = run_case_float16_aligned_positive_large(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_negative_small") {
        INFO_LOG("Running case: float16_aligned_negative_small");
        ret = run_case_float16_aligned_negative_small(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_negative_medium") {
        INFO_LOG("Running case: float16_aligned_negative_medium");
        ret = run_case_float16_aligned_negative_medium(timestamp, outputShapes);
    }
    else if (case_name == "float16_aligned_negative_large") {
        INFO_LOG("Running case: float16_aligned_negative_large");
        ret = run_case_float16_aligned_negative_large(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_mixed_sign_small") {
        INFO_LOG("Running case: float16_unaligned_mixed_sign_small");
        ret = run_case_float16_unaligned_mixed_sign_small(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_mixed_sign_medium") {
        INFO_LOG("Running case: float16_unaligned_mixed_sign_medium");
        ret = run_case_float16_unaligned_mixed_sign_medium(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_mixed_sign_large") {
        INFO_LOG("Running case: float16_unaligned_mixed_sign_large");
        ret = run_case_float16_unaligned_mixed_sign_large(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_positive_small") {
        INFO_LOG("Running case: float16_unaligned_positive_small");
        ret = run_case_float16_unaligned_positive_small(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_positive_medium") {
        INFO_LOG("Running case: float16_unaligned_positive_medium");
        ret = run_case_float16_unaligned_positive_medium(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_positive_large") {
        INFO_LOG("Running case: float16_unaligned_positive_large");
        ret = run_case_float16_unaligned_positive_large(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_negative_small") {
        INFO_LOG("Running case: float16_unaligned_negative_small");
        ret = run_case_float16_unaligned_negative_small(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_negative_medium") {
        INFO_LOG("Running case: float16_unaligned_negative_medium");
        ret = run_case_float16_unaligned_negative_medium(timestamp, outputShapes);
    }
    else if (case_name == "float16_unaligned_negative_large") {
        INFO_LOG("Running case: float16_unaligned_negative_large");
        ret = run_case_float16_unaligned_negative_large(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_mixed_sign_small") {
        INFO_LOG("Running case: float32_aligned_mixed_sign_small");
        ret = run_case_float32_aligned_mixed_sign_small(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_mixed_sign_medium") {
        INFO_LOG("Running case: float32_aligned_mixed_sign_medium");
        ret = run_case_float32_aligned_mixed_sign_medium(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_mixed_sign_large") {
        INFO_LOG("Running case: float32_aligned_mixed_sign_large");
        ret = run_case_float32_aligned_mixed_sign_large(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_positive_small") {
        INFO_LOG("Running case: float32_aligned_positive_small");
        ret = run_case_float32_aligned_positive_small(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_positive_medium") {
        INFO_LOG("Running case: float32_aligned_positive_medium");
        ret = run_case_float32_aligned_positive_medium(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_positive_large") {
        INFO_LOG("Running case: float32_aligned_positive_large");
        ret = run_case_float32_aligned_positive_large(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_negative_small") {
        INFO_LOG("Running case: float32_aligned_negative_small");
        ret = run_case_float32_aligned_negative_small(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_negative_medium") {
        INFO_LOG("Running case: float32_aligned_negative_medium");
        ret = run_case_float32_aligned_negative_medium(timestamp, outputShapes);
    }
    else if (case_name == "float32_aligned_negative_large") {
        INFO_LOG("Running case: float32_aligned_negative_large");
        ret = run_case_float32_aligned_negative_large(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_mixed_sign_small") {
        INFO_LOG("Running case: float32_unaligned_mixed_sign_small");
        ret = run_case_float32_unaligned_mixed_sign_small(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_mixed_sign_medium") {
        INFO_LOG("Running case: float32_unaligned_mixed_sign_medium");
        ret = run_case_float32_unaligned_mixed_sign_medium(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_mixed_sign_large") {
        INFO_LOG("Running case: float32_unaligned_mixed_sign_large");
        ret = run_case_float32_unaligned_mixed_sign_large(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_positive_small") {
        INFO_LOG("Running case: float32_unaligned_positive_small");
        ret = run_case_float32_unaligned_positive_small(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_positive_medium") {
        INFO_LOG("Running case: float32_unaligned_positive_medium");
        ret = run_case_float32_unaligned_positive_medium(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_positive_large") {
        INFO_LOG("Running case: float32_unaligned_positive_large");
        ret = run_case_float32_unaligned_positive_large(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_negative_small") {
        INFO_LOG("Running case: float32_unaligned_negative_small");
        ret = run_case_float32_unaligned_negative_small(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_negative_medium") {
        INFO_LOG("Running case: float32_unaligned_negative_medium");
        ret = run_case_float32_unaligned_negative_medium(timestamp, outputShapes);
    }
    else if (case_name == "float32_unaligned_negative_large") {
        INFO_LOG("Running case: float32_unaligned_negative_large");
        ret = run_case_float32_unaligned_negative_large(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_mixed_sign_small") {
        INFO_LOG("Running case: bfloat16_aligned_mixed_sign_small");
        ret = run_case_bfloat16_aligned_mixed_sign_small(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_mixed_sign_medium") {
        INFO_LOG("Running case: bfloat16_aligned_mixed_sign_medium");
        ret = run_case_bfloat16_aligned_mixed_sign_medium(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_mixed_sign_large") {
        INFO_LOG("Running case: bfloat16_aligned_mixed_sign_large");
        ret = run_case_bfloat16_aligned_mixed_sign_large(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_positive_small") {
        INFO_LOG("Running case: bfloat16_aligned_positive_small");
        ret = run_case_bfloat16_aligned_positive_small(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_positive_medium") {
        INFO_LOG("Running case: bfloat16_aligned_positive_medium");
        ret = run_case_bfloat16_aligned_positive_medium(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_positive_large") {
        INFO_LOG("Running case: bfloat16_aligned_positive_large");
        ret = run_case_bfloat16_aligned_positive_large(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_negative_small") {
        INFO_LOG("Running case: bfloat16_aligned_negative_small");
        ret = run_case_bfloat16_aligned_negative_small(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_negative_medium") {
        INFO_LOG("Running case: bfloat16_aligned_negative_medium");
        ret = run_case_bfloat16_aligned_negative_medium(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_aligned_negative_large") {
        INFO_LOG("Running case: bfloat16_aligned_negative_large");
        ret = run_case_bfloat16_aligned_negative_large(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_mixed_sign_small") {
        INFO_LOG("Running case: bfloat16_unaligned_mixed_sign_small");
        ret = run_case_bfloat16_unaligned_mixed_sign_small(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_mixed_sign_medium") {
        INFO_LOG("Running case: bfloat16_unaligned_mixed_sign_medium");
        ret = run_case_bfloat16_unaligned_mixed_sign_medium(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_mixed_sign_large") {
        INFO_LOG("Running case: bfloat16_unaligned_mixed_sign_large");
        ret = run_case_bfloat16_unaligned_mixed_sign_large(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_positive_small") {
        INFO_LOG("Running case: bfloat16_unaligned_positive_small");
        ret = run_case_bfloat16_unaligned_positive_small(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_positive_medium") {
        INFO_LOG("Running case: bfloat16_unaligned_positive_medium");
        ret = run_case_bfloat16_unaligned_positive_medium(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_positive_large") {
        INFO_LOG("Running case: bfloat16_unaligned_positive_large");
        ret = run_case_bfloat16_unaligned_positive_large(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_negative_small") {
        INFO_LOG("Running case: bfloat16_unaligned_negative_small");
        ret = run_case_bfloat16_unaligned_negative_small(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_negative_medium") {
        INFO_LOG("Running case: bfloat16_unaligned_negative_medium");
        ret = run_case_bfloat16_unaligned_negative_medium(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_unaligned_negative_large") {
        INFO_LOG("Running case: bfloat16_unaligned_negative_large");
        ret = run_case_bfloat16_unaligned_negative_large(timestamp, outputShapes);
    }
    else {
        ERROR_LOG("Unknown case name: %s", case_name.c_str());
    }

    // 3. PRINT FINAL STATUS
    if (ret == SUCCESS) {
        INFO_LOG("Successfully generated output for '%s' !", case_name.c_str());
    } else {
        ERROR_LOG("Failed to generate output for '%s' !", case_name.c_str());
    }
    return ret;
}