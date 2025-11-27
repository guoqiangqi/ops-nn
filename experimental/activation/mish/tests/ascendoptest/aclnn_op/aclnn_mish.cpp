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


#include "acl/acl.h"
#include "aclnn_mish.h"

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


int run_case_Test_007(const std::string& timestamp)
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
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/home/ma-user/work/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/mish_test_007_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'x'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/x.bin";
        std::vector<int64_t> xShape = {993, 1247, 100};
        size_t xSize = GetShapeSize(xShape);
        std::vector<int16_t> xHostData(xSize);
        size_t xFileSize = 0;
        ReadFile(finalDataPath, xFileSize, xHostData.data(), xSize * sizeof(uint16_t));
        ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &xTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'y'
        std::vector<int64_t> yShape = {993, 1247, 100};
        ret = CreateOutputTensor(yShape, sizeof(uint16_t), &yDeviceAddr, aclDataType::ACL_BF16, &yTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnMishGetWorkspaceSize(xTensor, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnMish(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'y'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/y.bin";
        std::vector<int64_t> yShape = {993, 1247, 100};
        size_t ySize = GetShapeSize(yShape);
        std::vector<int16_t> yResultData(ySize);
        ret = aclrtMemcpy(yResultData.data(), ySize * sizeof(uint16_t), yDeviceAddr, ySize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, yResultData.data(), ySize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (xTensor) aclDestroyTensor(xTensor);
    if (xDeviceAddr) aclrtFree(xDeviceAddr);
    if (yTensor) aclDestroyTensor(yTensor);
    if (yDeviceAddr) aclrtFree(yDeviceAddr);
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

    // Robust argument parsing
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--case_name") == 0 && i + 1 < argc) {
            case_name = argv[++i];
        } else if (strcmp(argv[i], "--timestamp") == 0 && i + 1 < argc) {
            timestamp = argv[++i];
        }
    }

    if (case_name.empty() || timestamp.empty()) {
        std::cout << "Usage: " << argv[0] << " --case_name <case_name> --timestamp <timestamp>" << std::endl;
        std::cout << "Available cases:" << std::endl;
        std::cout << "  - Test_007" << std::endl;
        return FAILED;
    }
    auto ret = FAILED;

    if (case_name == "Test_007") {
        INFO_LOG("Running case: Test_007");
        ret = run_case_Test_007(timestamp);
    }
    else {
        ERROR_LOG("Unknown case name: %s", case_name.c_str());
        // ret remains FAILED
    }

    // 3. PRINT FINAL STATUS
    if (ret == SUCCESS) {
        INFO_LOG("Successfully generated output for '%s' !", case_name.c_str());
    } else {
        ERROR_LOG("Failed to generate output for '%s' !", case_name.c_str());
    }
    return ret;
}