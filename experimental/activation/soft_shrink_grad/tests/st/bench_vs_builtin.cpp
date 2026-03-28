#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstring>
#include <random>
#include <numeric>
#include <algorithm>

#include "acl/acl.h"
#include "aclnn_soft_shrink_grad.h"
#include "aclnnop/aclnn_softshrink_backward.h"

// ============================================================================
// Benchmark shapes: representative subset for perf comparison
// ============================================================================
struct BenchCase {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;
    float lambd;
};

static std::vector<BenchCase> BuildBenchCases() {
    std::vector<BenchCase> cases;
    auto add = [&](const char* name, std::vector<int64_t> shape,
                    aclDataType dtype, float lambd) {
        cases.push_back({name, std::move(shape), dtype, lambd});
    };

    // FP32 sizes
    for (int64_t n : {1, 8, 32, 64, 128, 256, 512, 1024,
                      2048, 4096, 8192, 16384, 65536, 131072}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "FP32 [%ld]", n);
        add(buf, {n}, ACL_FLOAT, 0.5f);
    }
    // FP16 sizes
    for (int64_t n : {1, 8, 32, 64, 128, 256, 512, 1024,
                      2048, 4096, 8192, 16384, 65536, 131072}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "FP16 [%ld]", n);
        add(buf, {n}, ACL_FLOAT16, 0.5f);
    }
    // Multi-dim
    add("FP32 [32,64]",    {32, 64},     ACL_FLOAT, 0.5f);
    add("FP32 [128,128]",  {128, 128},   ACL_FLOAT, 0.5f);
    add("FP16 [32,64]",    {32, 64},     ACL_FLOAT16, 0.5f);
    add("FP16 [128,128]",  {128, 128},   ACL_FLOAT16, 0.5f);

    return cases;
}

// ============================================================================
// Run custom operator
// ============================================================================
static void RunCustom(const BenchCase& bc, aclrtStream stream,
                      void* devGradOut, void* devSelf, void* devOut,
                      int64_t totalSize)
{
    int64_t ndim = bc.shape.size();
    std::vector<int64_t> strides(ndim);
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) strides[i] = strides[i + 1] * bc.shape[i + 1];

    auto* t1 = aclCreateTensor(bc.shape.data(), ndim, bc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, bc.shape.data(), ndim, devGradOut);
    auto* t2 = aclCreateTensor(bc.shape.data(), ndim, bc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, bc.shape.data(), ndim, devSelf);
    auto* t3 = aclCreateTensor(bc.shape.data(), ndim, bc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, bc.shape.data(), ndim, devOut);

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnSoftShrinkGradGetWorkspaceSize(
        t1, t2, static_cast<double>(bc.lambd), t3, &wsSize, &executor);

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclnnSoftShrinkGrad(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);

    if (ws) aclrtFree(ws);
    aclDestroyTensor(t1);
    aclDestroyTensor(t2);
    aclDestroyTensor(t3);
}

// ============================================================================
// Run built-in operator
// ============================================================================
static void RunBuiltin(const BenchCase& bc, aclrtStream stream,
                       void* devGradOut, void* devSelf, void* devOut,
                       int64_t totalSize)
{
    int64_t ndim = bc.shape.size();
    std::vector<int64_t> strides(ndim);
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) strides[i] = strides[i + 1] * bc.shape[i + 1];

    auto* t1 = aclCreateTensor(bc.shape.data(), ndim, bc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, bc.shape.data(), ndim, devGradOut);
    auto* t2 = aclCreateTensor(bc.shape.data(), ndim, bc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, bc.shape.data(), ndim, devSelf);
    auto* t3 = aclCreateTensor(bc.shape.data(), ndim, bc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, bc.shape.data(), ndim, devOut);

    float lambdVal = bc.lambd;
    auto* lambdScalar = aclCreateScalar(&lambdVal, ACL_FLOAT);

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSoftshrinkBackwardGetWorkspaceSize(
        t1, t2, lambdScalar, t3, &wsSize, &executor);
    if (ret != 0) {
        printf("  [SKIP] builtin GetWorkspaceSize failed ret=%d\n", ret);
        aclDestroyScalar(lambdScalar);
        aclDestroyTensor(t1);
        aclDestroyTensor(t2);
        aclDestroyTensor(t3);
        return;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclnnSoftshrinkBackward(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);

    if (ws) aclrtFree(ws);
    aclDestroyScalar(lambdScalar);
    aclDestroyTensor(t1);
    aclDestroyTensor(t2);
    aclDestroyTensor(t3);
}

// ============================================================================
// Main
// ============================================================================
int main() {
    printf("\n========================================\n");
    printf("Performance Benchmark: Custom vs Built-in\n");
    printf("========================================\n");

    aclInit(nullptr);
    aclrtSetDevice(0);

    auto cases = BuildBenchCases();
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // Phase 1: Run all CUSTOM cases
    printf("\n--- Phase 1: Custom operator (SoftShrinkGrad) ---\n");
    for (size_t i = 0; i < cases.size(); i++) {
        auto& bc = cases[i];
        int64_t totalSize = 1;
        for (auto d : bc.shape) totalSize *= d;
        int64_t elemSize = (bc.dtype == ACL_FLOAT) ? 4 : 2;
        int64_t bufSize = totalSize * elemSize;

        void *d1 = nullptr, *d2 = nullptr, *d3 = nullptr;
        aclrtMalloc(&d1, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d2, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d3, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemset(d1, bufSize, 1, bufSize);
        aclrtMemset(d2, bufSize, 1, bufSize);

        RunCustom(bc, stream, d1, d2, d3, totalSize);

        aclrtFree(d1); aclrtFree(d2); aclrtFree(d3);
        printf("[CUSTOM %zu/%zu] %s done\n", i + 1, cases.size(), bc.name.c_str());
    }

    // Phase 2: Run all BUILTIN cases
    printf("\n--- Phase 2: Built-in operator (SoftshrinkBackward) ---\n");
    for (size_t i = 0; i < cases.size(); i++) {
        auto& bc = cases[i];
        int64_t totalSize = 1;
        for (auto d : bc.shape) totalSize *= d;
        int64_t elemSize = (bc.dtype == ACL_FLOAT) ? 4 : 2;
        int64_t bufSize = totalSize * elemSize;

        void *d1 = nullptr, *d2 = nullptr, *d3 = nullptr;
        aclrtMalloc(&d1, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d2, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d3, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemset(d1, bufSize, 1, bufSize);
        aclrtMemset(d2, bufSize, 0, bufSize);

        RunBuiltin(bc, stream, d1, d2, d3, totalSize);

        aclrtFree(d1); aclrtFree(d2); aclrtFree(d3);
        printf("[BUILTIN %zu/%zu] %s done\n", i + 1, cases.size(), bc.name.c_str());
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    printf("\n========================================\n");
    printf("Benchmark complete. Use msprof to analyze.\n");
    printf("========================================\n");

    return 0;
}
