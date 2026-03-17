// Auto-generated test for Case 8 (scale_alg=1 cuBLAS)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <string>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_mx_quant.h"

#define CHECK_RET(cond, return_expr) do { if (!(cond)) { return_expr; } } while (0)
#define LOG_PRINT(message, ...) do { printf(message, ##__VA_ARGS__); } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1; for (auto d : shape) s *= d; return s;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateOutputAclTensor(int64_t byteSize, const std::vector<int64_t>& shape,
                          void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed %d\n", ret); return ret);
    ret = aclrtMemset(*deviceAddr, byteSize, 0, byteSize);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void SaveBinFile(const std::string& fn, const void* data, size_t bytes) {
    std::ofstream ofs(fn, std::ios::binary);
    if (ofs.is_open()) { ofs.write((const char*)data, bytes); ofs.close();
        LOG_PRINT("Saved %s (%zu bytes)\n", fn.c_str(), bytes); }
}

void Finalize(int32_t deviceId, aclrtStream stream) {
    aclrtDestroyStream(stream); aclrtResetDevice(deviceId); aclFinalize();
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> xShape = {2, 128};
    std::vector<int64_t> yShape = {2, 64};
    std::vector<int64_t> mxscaleShape = {2, 1, 2};

    int64_t xElements = 256;
    int64_t yByteSize = 128;
    int64_t mxscaleByteSize = 4;

    std::vector<uint16_t> xHostData(xElements);
    {
        std::ifstream ifs("input_x.bin", std::ios::binary);
        if (ifs.is_open()) {
            ifs.read((char*)xHostData.data(), xElements * sizeof(uint16_t));
            ifs.close();
            LOG_PRINT("Loaded input_x.bin\n");
        } else {
            LOG_PRINT("ERROR: input_x.bin not found!\n");
            Finalize(deviceId, stream);
            return 1;
        }
    }

    void* xDeviceAddr = nullptr; void* yDeviceAddr = nullptr; void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr; aclTensor* yOut = nullptr; aclTensor* mxscaleOut = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateOutputAclTensor(yByteSize, yShape, &yDeviceAddr, static_cast<aclDataType>(36), &yOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateOutputAclTensor(mxscaleByteSize, mxscaleShape, &mxscaleDeviceAddr,
                                aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    bool activateLeft = false;
    int64_t activateDim = -1;
    int64_t swigluMode = 0;
    double clampLimit = 7.0;
    double gluAlpha = 1.702;
    double gluBias = 1.0;
    int64_t groupMode = 0;
    int64_t axis = -1;
    int64_t dstType = 36;
    char roundMode[] = "rint";
    int64_t scaleAlg = 1;
    double maxDtypeValue = 0.0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Case 8: GetWorkspaceSize (scale_alg=%ld)...\n", scaleAlg);
    ret = aclnnSwigluMxQuantGetWorkspaceSize(
        x, nullptr, activateLeft, activateDim, swigluMode,
        clampLimit, gluAlpha, gluBias, groupMode, axis, dstType,
        roundMode, scaleAlg, maxDtypeValue, yOut, mxscaleOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("GetWorkspaceSize failed %d\n", ret); Finalize(deviceId, stream); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    }

    LOG_PRINT("Case 8: Execute...\n");
    ret = aclnnSwigluMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Execute failed %d\n", ret); Finalize(deviceId, stream); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    LOG_PRINT("Case 8: OK\n");

    std::vector<uint8_t> yHostData(yByteSize, 0);
    aclrtMemcpy(yHostData.data(), yByteSize, yDeviceAddr, yByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<uint8_t> mxscaleHostData(mxscaleByteSize, 0);
    aclrtMemcpy(mxscaleHostData.data(), mxscaleByteSize, mxscaleDeviceAddr,
                mxscaleByteSize, ACL_MEMCPY_DEVICE_TO_HOST);

    SaveBinFile("output_y.bin", yHostData.data(), yByteSize);
    SaveBinFile("output_mxscale.bin", mxscaleHostData.data(), mxscaleByteSize);

    aclDestroyTensor(x); aclDestroyTensor(yOut); aclDestroyTensor(mxscaleOut);
    aclrtFree(xDeviceAddr); aclrtFree(yDeviceAddr); aclrtFree(mxscaleDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    Finalize(deviceId, stream);
    return 0;
}
