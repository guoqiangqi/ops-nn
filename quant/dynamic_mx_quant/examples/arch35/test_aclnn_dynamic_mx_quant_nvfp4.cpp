/** Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * Load the locally built op_api library explicitly; select an idle device via argv[1].
 */
#include <acl/acl.h>
#include <aclnnop/aclnn_dynamic_mx_quant_v3.h>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#define CHECK(call)                                           \
    do {                                                      \
        auto rc = (call);                                     \
        if (rc != 0) {                                        \
            std::fprintf(stderr, "%s: %d\n", #call, int(rc)); \
            return 1;                                         \
        }                                                     \
    } while (0)
int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "Usage: nvfp4_example DEVICE OPAPI_LIBRARY\n");
        return 2;
    }
    // Resolve the original V3 symbols from the explicit local opapi library.
    // Keep its handle until operations and ACL finalization have completed.
    void* library = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    auto query = reinterpret_cast<decltype(&aclnnDynamicMxQuantV3GetWorkspaceSize)>(
        dlsym(library, "aclnnDynamicMxQuantV3GetWorkspaceSize"));
    auto execute = reinterpret_cast<decltype(&aclnnDynamicMxQuantV3)>(dlsym(library, "aclnnDynamicMxQuantV3"));
    if (!query || !execute) {
        std::fprintf(stderr, "V3 symbols missing\n");
        return 1;
    }
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(std::atoi(argv[1])));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    // FP16 [6,-6], a valid short block. Expected packed y=0xf7, scale=[0x38,0].
    uint16_t input[] = {0x4600, 0xc600};
    uint8_t output = 0, scales[2] = {};
    void *x = nullptr, *y = nullptr, *s = nullptr, *workspace = nullptr;
    CHECK(aclrtMalloc(&x, sizeof(input), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&y, sizeof(output), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&s, sizeof(scales), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(x, sizeof(input), input, sizeof(input), ACL_MEMCPY_HOST_TO_DEVICE));
    int64_t shape[] = {2}, stride[] = {1}, scaleShape[] = {1, 2}, scaleStride[] = {2, 1};
    auto xt = aclCreateTensor(shape, 1, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shape, 1, x);
    auto yt = aclCreateTensor(shape, 1, ACL_FLOAT4_E2M1, stride, 0, ACL_FORMAT_ND, shape, 1, y);
    auto st = aclCreateTensor(scaleShape, 2, ACL_FLOAT8_E4M3FN, scaleStride, 0, ACL_FORMAT_ND, scaleShape, 2, s);
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    char mode[] = "rint";
    CHECK(query(xt, -1, mode, 40, 16, 3, 0.0, 0.0, yt, st, &bytes, &executor));
    if (bytes) {
        CHECK(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK(execute(workspace, bytes, executor, stream));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(&output, 1, y, 1, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(scales, 2, s, 2, ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << std::hex << "packed y=" << int(output) << " scale=" << int(scales[0]) << "," << int(scales[1])
              << std::endl;
    aclDestroyTensor(xt);
    aclDestroyTensor(yt);
    aclDestroyTensor(st);
    aclrtFree(x);
    aclrtFree(y);
    aclrtFree(s);
    if (workspace) {
        aclrtFree(workspace);
    }
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclFinalize());
    dlclose(library);
    return output == 0xf7 && scales[0] == 0x38 && scales[1] == 0 ? 0 : 1;
}
