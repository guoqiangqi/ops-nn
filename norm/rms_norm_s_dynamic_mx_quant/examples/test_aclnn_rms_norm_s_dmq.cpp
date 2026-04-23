/**
 * Minimal cannsim test for RmsNormSDynamicMxQuant (mxfp8).
 *
 * NEW mxscale shape contract (rank = x.rank):
 *   x.shape          = (..., headNum, headDim)
 *   mxscale.shape    = x.shape[:-2] + [ceil(nMxBlock / 2), 2]
 *   where nMxBlock   = ceil(headNum * headDim / 32)
 *
 * Example in this test: x=[1,2,64] bf16, gamma=[64] bf16
 *   quantRowLen = 128, nMxBlock = 4 (even), ceil(4/2) = 2
 *   -> y=[1,2,64] fp8_e4m3fn, mxscale=[1,2,2] fp8_e8m0 (4 bytes per row)
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnn_rms_norm_s_dynamic_mx_quant.h"

#define CHECK_RET(cond, return_expr) \
    do { if (!(cond)) { return_expr; } } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMemcpy failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclInit failed: %d\n", ret); return 1);
    ret = aclrtSetDevice(0);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtSetDevice failed: %d\n", ret); return 1);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtCreateStream failed: %d\n", ret); return 1);

    // BF16 input to match kernel's Cast path (bf16->fp32)
    // Shape: x=[1, 2, 64] bf16, gamma=[64] bf16 -> y=[1, 2, 64] fp8_e4m3fn
    // mxscale: NEW contract = x.shape[:-2] + [ceil(nMxBlock/2), 2]
    //   nMxBlock=4 (even), nMxBlockHalf=2 -> mxscale=[1, 2, 2] fp8_e8m0 (4 bytes per row)
    const int64_t batch = 1, headNum = 2, headDim = 64;
    const int64_t quantRowLen = headNum * headDim;  // 128
    const int64_t nMxBlock = (quantRowLen + 31) / 32;  // 4
    const int64_t nMxBlockHalf = (nMxBlock + 1) / 2;  // ceil(nMxBlock / 2) = 2
    const int64_t mxScaleBytesPerRow = nMxBlockHalf * 2;  // == 4 (even-padded nMxBlock)

    std::vector<int64_t> xShape = {batch, headNum, headDim};
    std::vector<int64_t> gammaShape = {headDim};
    std::vector<int64_t> yShape = {batch, headNum, headDim};
    // New mxscale contract: rank = x.rank (= 3 here), last dim fixed at 2.
    std::vector<int64_t> mxScaleShape = {batch, nMxBlockHalf, 2};

    // Host data
    std::vector<uint16_t> xHost(batch * quantRowLen, 0x3F80);          // bf16 1.0
    std::vector<uint16_t> gammaHost(headDim, 0x3F80);                   // bf16 1.0
    std::vector<uint8_t> yHost(batch * quantRowLen, 0);                  // fp8 output
    std::vector<uint8_t> mxScaleHost(batch * mxScaleBytesPerRow, 0);    // fp8_e8m0 output

    // Create tensors
    void *xDev = nullptr, *gammaDev = nullptr, *yDev = nullptr, *mxScaleDev = nullptr;
    aclTensor *xT = nullptr, *gammaT = nullptr, *yT = nullptr, *mxScaleT = nullptr;

    ret = CreateAclTensor(xHost, xShape, &xDev, ACL_BF16, &xT);
    CHECK_RET(ret == 0, printf("Create x failed\n"); return 1);

    ret = CreateAclTensor(gammaHost, gammaShape, &gammaDev, ACL_BF16, &gammaT);
    CHECK_RET(ret == 0, printf("Create gamma failed\n"); return 1);

    ret = CreateAclTensor(yHost, yShape, &yDev, ACL_FLOAT8_E4M3FN, &yT);
    CHECK_RET(ret == 0, printf("Create y failed\n"); return 1);

    ret = CreateAclTensor(mxScaleHost, mxScaleShape, &mxScaleDev, ACL_FLOAT8_E8M0, &mxScaleT);
    CHECK_RET(ret == 0, printf("Create mxscale failed\n"); return 1);

    // Attrs
    double epsilon = 1e-6;
    int64_t scaleAlg = 0;  // OCP
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = 36;  // FP8_E4M3FN

    // GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    printf("Calling GetWorkspaceSize...\n");
    ret = aclnnRmsNormSDynamicMxQuantGetWorkspaceSize(
        xT, gammaT, nullptr,
        epsilon, scaleAlg, roundMode, dstType,
        yT, mxScaleT,
        &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        printf("[FAIL] GetWorkspaceSize returned %d\n", ret);
        aclDestroyTensor(xT); aclDestroyTensor(gammaT); aclDestroyTensor(yT); aclDestroyTensor(mxScaleT);
        aclrtFree(xDev); aclrtFree(gammaDev); aclrtFree(yDev); aclrtFree(mxScaleDev);
        aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
        return 1;
    }
    printf("workspaceSize = %lu\n", workspaceSize);

    // Workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // Execute
    printf("Executing operator...\n");
    ret = aclnnRmsNormSDynamicMxQuant(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("Execute failed: %d\n", ret); return 1);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("SyncStream failed: %d\n", ret); return 1);
    printf("Operator execution completed successfully.\n");

    // Copy output
    aclrtMemcpy(yHost.data(), yHost.size(), yDev, yHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(mxScaleHost.data(), mxScaleHost.size(), mxScaleDev, mxScaleHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);

    printf("y[0:16] = ");
    for (int i = 0; i < 16; i++) printf("0x%02x ", yHost[i]);
    printf("\n");
    printf("mxscale[0:8] = ");
    for (int i = 0; i < 8; i++) printf("0x%02x ", mxScaleHost[i]);
    printf("\n");

    FILE* f;
    f = fopen("output_y.bin", "wb"); fwrite(yHost.data(), 1, yHost.size(), f); fclose(f);
    f = fopen("output_mxscale.bin", "wb"); fwrite(mxScaleHost.data(), 1, mxScaleHost.size(), f); fclose(f);
    printf("Outputs saved.\n");

    // Cleanup
    aclDestroyTensor(xT); aclDestroyTensor(gammaT); aclDestroyTensor(yT); aclDestroyTensor(mxScaleT);
    aclrtFree(xDev); aclrtFree(gammaDev); aclrtFree(yDev); aclrtFree(mxScaleDev);
    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
    return 0;
}
