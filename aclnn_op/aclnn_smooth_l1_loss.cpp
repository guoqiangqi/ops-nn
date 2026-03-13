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
#include "aclnn_smooth_l1_loss.h"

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


int run_case_float16_none(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 0;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_float16_none_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<aclFloat16> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(uint16_t));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT16, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {128, 64};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<aclFloat16> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(uint16_t));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT16, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {128, 64};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(uint16_t), &lossDeviceAddr, aclDataType::ACL_FLOAT16, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {128, 64};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<aclFloat16> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(uint16_t), lossDeviceAddr, lossSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_sum(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 2;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_float16_sum_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128, 32};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<aclFloat16> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(uint16_t));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT16, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {128, 32};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<aclFloat16> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(uint16_t));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT16, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(uint16_t), &lossDeviceAddr, aclDataType::ACL_FLOAT16, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<aclFloat16> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(uint16_t), lossDeviceAddr, lossSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float16_mean(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 1;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_float16_mean_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {64, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<aclFloat16> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(uint16_t));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT16, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {64, 64};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<aclFloat16> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(uint16_t));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT16, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(uint16_t), &lossDeviceAddr, aclDataType::ACL_FLOAT16, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<aclFloat16> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(uint16_t), lossDeviceAddr, lossSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(uint16_t));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_none(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 0;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_float32_none_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {128, 64};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<float> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(float));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {128, 64};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(float), &lossDeviceAddr, aclDataType::ACL_FLOAT, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {128, 64};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<float> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(float), lossDeviceAddr, lossSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_sum(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 2;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_float32_sum_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128, 32};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {128, 32};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<float> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(float));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(float), &lossDeviceAddr, aclDataType::ACL_FLOAT, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<float> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(float), lossDeviceAddr, lossSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_float32_mean(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 1;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_float32_mean_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {64, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {64, 64};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<float> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(float));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(float), &lossDeviceAddr, aclDataType::ACL_FLOAT, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<float> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(float), lossDeviceAddr, lossSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_none(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 0;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_bfloat16_none_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {128, 64};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<float> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(float));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {128, 64};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(float), &lossDeviceAddr, aclDataType::ACL_FLOAT, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {128, 64};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<float> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(float), lossDeviceAddr, lossSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_sum(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 2;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_bfloat16_sum_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {128, 32};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {128, 32};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<float> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(float));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(float), &lossDeviceAddr, aclDataType::ACL_FLOAT, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<float> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(float), lossDeviceAddr, lossSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}

int run_case_bfloat16_mean(const std::string& timestamp, const std::map<std::string, std::vector<int64_t>>& outputShapes)
{
    auto ret = 0;

    // 0. INITIALIZATION
    int32_t deviceId = 0;
    aclrtStream stream;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == SUCCESS, return FAILED);

    // 1. DECLARATIONS
    // Attributes
    int64_t reduction = 1;
    float beta = 1.0;

    // Scalar Inputs

    // Tensor Pointers
    void* labelDeviceAddr = nullptr;
    aclTensor* labelTensor = nullptr;
    void* lossDeviceAddr = nullptr;
    aclTensor* lossTensor = nullptr;
    void* predictDeviceAddr = nullptr;
    aclTensor* predictTensor = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;

    // 2. PREPARATION & EXECUTION
    // Construct the default data path for this run using the timestamp
    std::string casePath = "/root/zwj/ascendoptest";
    std::string defaultDataDir = casePath + "/op_test/smoothl1loss_bfloat16_mean_" + timestamp;

    // Prepare ACL Objects from Attributes

    // Prepare Scalar Inputs

    // Prepare Tensor Inputs
    { // Scope for input 'predict'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/predict.bin";
        std::vector<int64_t> predictShape = {64, 64};
        if (outputShapes.count("predict") > 0) {
            predictShape = outputShapes.at("predict");
            INFO_LOG("Output Shape Override applied for input predict");
        }
        size_t predictSize = GetShapeSize(predictShape);
        std::vector<float> predictHostData(predictSize);
        size_t predictFileSize = 0;
        ReadFile(finalDataPath, predictFileSize, predictHostData.data(), predictSize * sizeof(float));
        ret = CreateInputTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predictTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    { // Scope for input 'label'
        std::string finalDataPath;
        finalDataPath = defaultDataDir + "/input/label.bin";
        std::vector<int64_t> labelShape = {64, 64};
        if (outputShapes.count("label") > 0) {
            labelShape = outputShapes.at("label");
            INFO_LOG("Output Shape Override applied for input label");
        }
        size_t labelSize = GetShapeSize(labelShape);
        std::vector<float> labelHostData(labelSize);
        size_t labelFileSize = 0;
        ReadFile(finalDataPath, labelFileSize, labelHostData.data(), labelSize * sizeof(float));
        ret = CreateInputTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &labelTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Input preparation success.");

    // Prepare Outputs
    { // Scope for output 'loss'
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) {
            lossShape = outputShapes.at("loss");
            INFO_LOG("Output Shape Override applied for output loss");
        }
        ret = CreateOutputTensor(lossShape, sizeof(float), &lossDeviceAddr, aclDataType::ACL_FLOAT, &lossTensor);
        CHECK_RET(ret == SUCCESS, return FAILED);
    }
    INFO_LOG("Output preparation success.");

    // Execute Operator
    aclOpExecutor* executor;
    ret = aclnnSmoothL1LossGetWorkspaceSize(predictTensor, labelTensor, reduction, beta, lossTensor, &workspaceSize, &executor);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("GetWorkspaceSize failed.\n"); return FAILED);
    if (workspaceSize > 0) {{ ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); CHECK_RET(ret == SUCCESS, LOG_PRINT("Malloc workspace failed.\n"); return FAILED); }}
    ret = aclnnSmoothL1Loss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Execution failed.\n"); return FAILED);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == SUCCESS, LOG_PRINT("Synchronize stream failed.\n"); return FAILED);

    // Get and Write Outputs
    { // Scope for retrieving output 'loss'
        std::string finalOutputPath;
        finalOutputPath = defaultDataDir + "/output/loss.bin";
        std::vector<int64_t> lossShape = {1};
        if (outputShapes.count("loss") > 0) { lossShape = outputShapes.at("loss"); }
        size_t lossSize = GetShapeSize(lossShape);
        std::vector<float> lossResultData(lossSize);
        ret = aclrtMemcpy(lossResultData.data(), lossSize * sizeof(float), lossDeviceAddr, lossSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == SUCCESS, LOG_PRINT("Copy result failed.\n"); return FAILED);
        WriteFile(finalOutputPath, lossResultData.data(), lossSize * sizeof(float));
    }
    INFO_LOG("Write output success.");

    // 3. CLEANUP
    if (labelTensor) aclDestroyTensor(labelTensor);
    if (labelDeviceAddr) aclrtFree(labelDeviceAddr);
    if (lossTensor) aclDestroyTensor(lossTensor);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (predictTensor) aclDestroyTensor(predictTensor);
    if (predictDeviceAddr) aclrtFree(predictDeviceAddr);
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

    if (case_name == "float16_none") {
        INFO_LOG("Running case: float16_none");
        ret = run_case_float16_none(timestamp, outputShapes);
    }
    else if (case_name == "float16_sum") {
        INFO_LOG("Running case: float16_sum");
        ret = run_case_float16_sum(timestamp, outputShapes);
    }
    else if (case_name == "float16_mean") {
        INFO_LOG("Running case: float16_mean");
        ret = run_case_float16_mean(timestamp, outputShapes);
    }
    else if (case_name == "float32_none") {
        INFO_LOG("Running case: float32_none");
        ret = run_case_float32_none(timestamp, outputShapes);
    }
    else if (case_name == "float32_sum") {
        INFO_LOG("Running case: float32_sum");
        ret = run_case_float32_sum(timestamp, outputShapes);
    }
    else if (case_name == "float32_mean") {
        INFO_LOG("Running case: float32_mean");
        ret = run_case_float32_mean(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_none") {
        INFO_LOG("Running case: bfloat16_none");
        ret = run_case_bfloat16_none(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_sum") {
        INFO_LOG("Running case: bfloat16_sum");
        ret = run_case_bfloat16_sum(timestamp, outputShapes);
    }
    else if (case_name == "bfloat16_mean") {
        INFO_LOG("Running case: bfloat16_mean");
        ret = run_case_bfloat16_mean(timestamp, outputShapes);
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