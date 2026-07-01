/**
 * GEIR/aclnn pathway verification for ApplyPowerSignD custom operator.
 *
 * Calls the custom kernel through the aclnn two-phase API:
 *   1. aclnnApplyPowerSignDGetWorkspaceSize
 *   2. aclnnApplyPowerSignD
 *
 * Input order matches built-in ApplyPowerSignD: var, m, lr, logbase, sign_decay, beta, grad.
 */

#include <iostream>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn_apply_power_sign_d.h"

#define CHECK_ACL(expr)                                                         \
    do {                                                                        \
        auto _ret = (expr);                                                     \
        if (_ret != 0) {                                                        \
            std::cerr << "ACL error at " << __FILE__ << ":" << __LINE__         \
                      << "  code=" << _ret << "  expr=" << #expr << std::endl;  \
            return -1;                                                          \
        }                                                                       \
    } while (0)

static aclTensor *CreateAclTensor(const std::vector<int64_t> &shape,
                                  aclDataType dtype, void *devPtr)
{
    int64_t ndim = static_cast<int64_t>(shape.size());
    std::vector<int64_t> strides(ndim, 1);
    for (int64_t i = ndim - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    int64_t offset = 0;
    aclFormat format = ACL_FORMAT_ND;
    return aclCreateTensor(shape.data(), ndim, dtype, strides.data(), offset,
                           format, shape.data(), ndim, devPtr);
}

static size_t GetBytes(const std::vector<int64_t> &shape, aclDataType dtype)
{
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    size_t elemSize = (dtype == ACL_FLOAT) ? 4 : (dtype == ACL_FLOAT16) ? 2 : 4;
    return n * elemSize;
}

int main()
{
    std::cout << "======================================" << std::endl;
    std::cout << "aclnn 通路验证 - ApplyPowerSignD" << std::endl;
    std::cout << "======================================" << std::endl;

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    aclDataType dtype = ACL_FLOAT;
    std::vector<int64_t> xShape = {8, 16};
    std::vector<int64_t> scalarShape = {1};

    size_t xBytes = GetBytes(xShape, dtype);
    size_t sBytes = GetBytes(scalarShape, dtype);

    // Allocate device memory
    void *dVar = nullptr, *dM = nullptr, *dGrad = nullptr;
    void *dLr = nullptr, *dLogbase = nullptr, *dSignDecay = nullptr, *dBeta = nullptr;
    void *dVarOut = nullptr, *dMOut = nullptr;
    CHECK_ACL(aclrtMalloc(&dVar, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dM, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dGrad, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dLr, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dLogbase, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dSignDecay, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dBeta, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dVarOut, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dMOut, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // Initialize with host data
    std::vector<float> hostX(8 * 16, 1.0f);
    std::vector<float> hostScalar(1, 0.5f);
    float lr_val = 0.01f, logbase_val = 1.0f, sign_decay_val = 0.1f, beta_val = 0.9f;

    CHECK_ACL(aclrtMemcpy(dVar, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dM, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dGrad, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dLr, sBytes, &lr_val, sBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dLogbase, sBytes, &logbase_val, sBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dSignDecay, sBytes, &sign_decay_val, sBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dBeta, sBytes, &beta_val, sBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // Copy var/m to output (inplace semantics)
    CHECK_ACL(aclrtMemcpy(dVarOut, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dMOut, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // Create aclTensors
    aclTensor *tVar = CreateAclTensor(xShape, dtype, dVar);
    aclTensor *tM = CreateAclTensor(xShape, dtype, dM);
    aclTensor *tGrad = CreateAclTensor(xShape, dtype, dGrad);
    aclTensor *tLr = CreateAclTensor(scalarShape, dtype, dLr);
    aclTensor *tLogbase = CreateAclTensor(scalarShape, dtype, dLogbase);
    aclTensor *tSignDecay = CreateAclTensor(scalarShape, dtype, dSignDecay);
    aclTensor *tBeta = CreateAclTensor(scalarShape, dtype, dBeta);
    aclTensor *tVarOut = CreateAclTensor(xShape, dtype, dVarOut);
    aclTensor *tMOut = CreateAclTensor(xShape, dtype, dMOut);

    // Phase 1: GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;

    std::cout << "Calling aclnnApplyPowerSignDGetWorkspaceSize..." << std::endl;
    auto ret = aclnnApplyPowerSignDGetWorkspaceSize(
        tVar, tM, tLr, tLogbase, tSignDecay, tBeta, tGrad,
        false,  // use_locking
        tVarOut, tMOut,
        &workspaceSize, &executor);
    if (ret != 0) {
        std::cerr << "aclnnApplyPowerSignDGetWorkspaceSize failed, ret=" << ret << std::endl;
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }
    std::cout << "GetWorkspaceSize success, workspaceSize=" << workspaceSize << std::endl;

    // Allocate workspace
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // Phase 2: Execute
    std::cout << "Calling aclnnApplyPowerSignD (execute)..." << std::endl;
    ret = aclnnApplyPowerSignD(workspace, workspaceSize, executor, stream);
    if (ret != 0) {
        std::cerr << "aclnnApplyPowerSignD failed, ret=" << ret << std::endl;
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    CHECK_ACL(aclrtSynchronizeStream(stream));
    std::cout << "aclnnApplyPowerSignD execute success!" << std::endl;

    // Read back results
    std::vector<float> resultVar(8 * 16);
    std::vector<float> resultM(8 * 16);
    CHECK_ACL(aclrtMemcpy(resultVar.data(), xBytes, dVarOut, xBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(resultM.data(), xBytes, dMOut, xBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    std::cout << "Output var[0..3]: " << resultVar[0] << " " << resultVar[1]
              << " " << resultVar[2] << " " << resultVar[3] << std::endl;
    std::cout << "Output m[0..3]: " << resultM[0] << " " << resultM[1]
              << " " << resultM[2] << " " << resultM[3] << std::endl;

    // Cleanup
    aclDestroyTensor(tVar); aclDestroyTensor(tM); aclDestroyTensor(tGrad);
    aclDestroyTensor(tLr); aclDestroyTensor(tLogbase);
    aclDestroyTensor(tSignDecay); aclDestroyTensor(tBeta);
    aclDestroyTensor(tVarOut); aclDestroyTensor(tMOut);

    if (workspace) aclrtFree(workspace);
    aclrtFree(dVar); aclrtFree(dM); aclrtFree(dGrad);
    aclrtFree(dLr); aclrtFree(dLogbase); aclrtFree(dSignDecay); aclrtFree(dBeta);
    aclrtFree(dVarOut); aclrtFree(dMOut);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::cout << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "GE IR 通路: PASS" << std::endl;
    std::cout << "========================================" << std::endl;
    return 0;
}
