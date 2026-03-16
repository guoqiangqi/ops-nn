/**
 * Parameterized cannsim test for SwigluMxQuant operator.
 * Usage: ./test_swiglu_mx_quant_param <dst_type>
 *   dst_type: 40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2
 * Input: bf16 [4, 256], seed=42, random[-1,1]
 */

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

static uint16_t float_to_bf16(float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    uint32_t roundBit = 1u << 15;
    uint32_t lsb = (bits >> 16) & 1;
    bits += roundBit - (lsb == 0 ? 1 : 0);
    return static_cast<uint16_t>(bits >> 16);
}

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto i : shape) s *= i;
    return s;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateOutputAclTensor(int64_t byteSize, const std::vector<int64_t>& shape,
                          void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemset(*deviceAddr, byteSize, 0, byteSize);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void SaveBinFile(const std::string& filename, const void* data, size_t bytes) {
    std::ofstream ofs(filename, std::ios::binary);
    if (ofs.is_open()) { ofs.write(reinterpret_cast<const char*>(data), bytes); ofs.close(); }
}

void Finalize(int32_t deviceId, aclrtStream stream) {
    aclrtDestroyStream(stream); aclrtResetDevice(deviceId); aclFinalize();
}

int main(int argc, char* argv[])
{
    if (argc < 2) {
        LOG_PRINT("Usage: %s <dst_type>\n  40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2\n", argv[0]);
        return 1;
    }
    int64_t dstType = atoi(argv[1]);
    bool isFp4 = (dstType == 40 || dstType == 41);

    const char* dstName = "unknown";
    aclDataType yAclType;
    if (dstType == 40) { dstName = "FP4_E2M1"; yAclType = static_cast<aclDataType>(40); }
    else if (dstType == 41) { dstName = "FP4_E1M2"; yAclType = static_cast<aclDataType>(41); }
    else if (dstType == 36) { dstName = "FP8_E4M3FN"; yAclType = static_cast<aclDataType>(36); }
    else if (dstType == 35) { dstName = "FP8_E5M2"; yAclType = static_cast<aclDataType>(35); }
    else { LOG_PRINT("Invalid dst_type: %ld\n", dstType); return 1; }

    LOG_PRINT("=== SwigluMxQuant Test: bf16 -> %s (dst_type=%ld) ===\n", dstName, dstType);

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> xShape = {4, 256};
    std::vector<int64_t> yShape = {4, 128};
    std::vector<int64_t> mxscaleShape = {4, 2, 2};
    int64_t yElements = GetShapeSize(yShape);
    int64_t mxscaleElements = GetShapeSize(mxscaleShape);

    // Input: bf16 random [-1, 1], seed=42
    int64_t xElements = GetShapeSize(xShape);
    std::vector<uint16_t> xHostData(xElements);
    srand(42);
    for (int64_t i = 0; i < xElements; i++) {
        float val = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
        xHostData[i] = float_to_bf16(val);
    }
    SaveBinFile("input_x.bin", xHostData.data(), xHostData.size() * sizeof(uint16_t));

    void *xDev = nullptr, *yDev = nullptr, *mxDev = nullptr;
    aclTensor *x = nullptr, *yOut = nullptr, *mxOut = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDev, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    // y byte size: FP4 = yElements/2, FP8 = yElements
    int64_t yByteSize = isFp4 ? (yElements + 1) / 2 : yElements;
    ret = CreateOutputAclTensor(yByteSize, yShape, &yDev, yAclType, &yOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    int64_t mxByteSize = mxscaleElements;
    ret = CreateOutputAclTensor(mxByteSize, mxscaleShape, &mxDev, aclDataType::ACL_FLOAT8_E8M0, &mxOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    // Attributes
    bool activateLeft = false;
    int64_t activateDim = -1, swigluMode = 0, groupMode = 0, axis = -1, scaleAlg = 0;
    double clampLimit = 7.0, gluAlpha = 1.702, gluBias = 1.0, maxDtypeValue = 0.0;
    char roundMode[] = "rint";

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSwigluMxQuantGetWorkspaceSize(
        x, nullptr, activateLeft, activateDim, swigluMode, clampLimit, gluAlpha, gluBias,
        groupMode, axis, dstType, roundMode, scaleAlg, maxDtypeValue,
        yOut, mxOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); Finalize(deviceId, stream); return ret);
    LOG_PRINT("workspaceSize = %lu\n", workspaceSize);

    void* wsAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&wsAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    }

    ret = aclnnSwigluMxQuant(wsAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("Execute failed. ERROR: %d\n", ret); Finalize(deviceId, stream); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    LOG_PRINT("Operator execution completed successfully.\n");

    // Copy results
    std::vector<uint8_t> yHost(yByteSize, 0);
    ret = aclrtMemcpy(yHost.data(), yByteSize, yDev, yByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    std::vector<uint8_t> mxHost(mxByteSize, 0);
    ret = aclrtMemcpy(mxHost.data(), mxByteSize, mxDev, mxByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    // Print first 16 bytes
    LOG_PRINT("y output (%ld bytes, first 16):\n", yByteSize);
    for (int64_t i = 0; i < yByteSize && i < 16; i++)
        LOG_PRINT("  y[%ld] = 0x%02x\n", i, yHost[i]);

    LOG_PRINT("mxscale output (%ld bytes):\n", mxByteSize);
    for (int64_t i = 0; i < mxByteSize; i++)
        LOG_PRINT("  mxscale[%ld] = 0x%02x (exp=%d)\n", i, mxHost[i], mxHost[i]);

    // Save with dst_type suffix
    char yFile[64], mxFile[64];
    snprintf(yFile, sizeof(yFile), "output_y_%ld.bin", dstType);
    snprintf(mxFile, sizeof(mxFile), "output_mxscale_%ld.bin", dstType);
    SaveBinFile(yFile, yHost.data(), yByteSize);
    SaveBinFile(mxFile, mxHost.data(), mxByteSize);
    LOG_PRINT("Saved %s (%ld bytes)\n", yFile, yByteSize);
    LOG_PRINT("Saved %s (%ld bytes)\n", mxFile, mxByteSize);

    aclDestroyTensor(x); aclDestroyTensor(yOut); aclDestroyTensor(mxOut);
    aclrtFree(xDev); aclrtFree(yDev); aclrtFree(mxDev);
    if (wsAddr) aclrtFree(wsAddr);
    Finalize(deviceId, stream);
    return 0;
}
