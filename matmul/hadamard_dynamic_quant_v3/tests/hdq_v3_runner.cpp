#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn_hadamard_dynamic_quant_v3.h"

#define CHECK_RET(cond, msg)          \
    do {                              \
        if (!(cond)) {                \
            printf("FAIL: %s\n", msg); \
            return 1;                 \
        }                             \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) {
        size *= d;
    }
    return size;
}

static std::vector<uint8_t> ReadFile(const char* path, int64_t expectBytes)
{
    std::vector<uint8_t> data(static_cast<size_t>(expectBytes), 0);
    FILE* f = fopen(path, "rb");
    if (f == nullptr) {
        printf("FAIL: cannot open %s\n", path);
        exit(2);
    }
    size_t readBytes = fread(data.data(), 1, static_cast<size_t>(expectBytes), f);
    fclose(f);
    if (static_cast<int64_t>(readBytes) != expectBytes) {
        printf("FAIL: %s size %zu != %ld\n", path, readBytes, expectBytes);
        exit(2);
    }
    return data;
}

static void WriteFile(const char* path, const std::vector<uint8_t>& data)
{
    FILE* f = fopen(path, "wb");
    if (f == nullptr) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fwrite(data.data(), 1, data.size(), f);
    fclose(f);
}

int main(int argc, char** argv)
{
    if (argc != 11 && argc != 12) {
        printf("usage: %s x.bin signh.bin y.bin scale.bin M N K dst_type is_sign_h_nz device_id [repeat]\n", argv[0]);
        return 2;
    }
    const char* xPath = argv[1];
    const char* signHPath = argv[2];
    const char* yPath = argv[3];
    const char* scalePath = argv[4];
    int64_t M = atoll(argv[5]);
    int64_t N = atoll(argv[6]);
    int64_t K = atoll(argv[7]);
    int64_t dstType = atoll(argv[8]);
    bool isSignHNz = (atoll(argv[9]) != 0);
    int32_t deviceId = static_cast<int32_t>(atoll(argv[10]));

    const bool isFp4 = (dstType == 40); // ge::DT_FLOAT4_E2M1
    const int64_t yBytes = isFp4 ? (M * N / 2) : (M * N);
    const int64_t scaleBytes = M * ((N + 63) / 64) * 2;

    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, "aclInit");
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, "aclrtCreateStream");

    std::vector<uint8_t> xHost = ReadFile(xPath, M * N * 2);
    std::vector<uint8_t> signHHost = ReadFile(signHPath, (N / K) * K * K * 2);

    void* xDev = nullptr;
    void* signHDev = nullptr;
    void* yDev = nullptr;
    void* scaleDev = nullptr;
    void* wsDev = nullptr;
    CHECK_RET(aclrtMalloc(&xDev, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc x");
    CHECK_RET(aclrtMalloc(&signHDev, (N / K) * K * K * 2, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc signH");
    CHECK_RET(aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc y");
    CHECK_RET(aclrtMalloc(&scaleDev, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc scale");

    CHECK_RET(aclrtMemcpy(xDev, M * N * 2, xHost.data(), M * N * 2, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "memcpy x");
    CHECK_RET(aclrtMemcpy(signHDev, (N / K) * K * K * 2, signHHost.data(), (N / K) * K * K * 2,
                          ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "memcpy signH");

    std::vector<int64_t> xShape = {M, N};
    std::vector<int64_t> signHShape = isSignHNz ? std::vector<int64_t>{N / K, K / 16, K / 16, 16, 16} :
                                                 std::vector<int64_t>{N / K, K, K};
    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> scaleShape = {M, (N + 63) / 64, 2};

    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_BF16, nullptr, 0, ACL_FORMAT_ND,
                                         xShape.data(), xShape.size(), xDev);
    aclTensor* signHTensor = aclCreateTensor(signHShape.data(), signHShape.size(), ACL_BF16, nullptr, 0, ACL_FORMAT_ND,
                                            signHShape.data(), signHShape.size(), signHDev);
    aclDataType yDtype = isFp4 ? ACL_FLOAT4_E2M1 : ACL_FLOAT8_E4M3FN;
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), yDtype, nullptr, 0, ACL_FORMAT_ND,
                                         yShape.data(), yShape.size(), yDev);
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT8_E8M0, nullptr, 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDev);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnHadamardDynamicQuantV3GetWorkspaceSize(xTensor, signHTensor, K, dstType, isSignHNz, yTensor, scaleTensor,
                                                      &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        printf("FAIL: GetWorkspaceSize ret=%d\n", ret);
        return 1;
    }
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&wsDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc ws");
    }
    // aclnn执行时会销毁executor，每次执行都需要重新获取
    auto runOnce = [&]() -> int {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        int r = aclnnHadamardDynamicQuantV3GetWorkspaceSize(xTensor, signHTensor, K, dstType, isSignHNz, yTensor,
                                                           scaleTensor, &ws, &ex);
        if (r != ACL_SUCCESS) {
            return r;
        }
        return aclnnHadamardDynamicQuantV3(wsDev, ws, ex, stream);
    };
    ret = aclnnHadamardDynamicQuantV3(wsDev, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        printf("FAIL: execute ret=%d\n", ret);
        return 1;
    }
    int repeat = (argc == 12) ? std::atoi(argv[11]) : 1;
    if (repeat < 1) {
        repeat = 1;
    }
    const int warmup = 3;
    for (int i = 0; i < warmup; ++i) {
        ret = runOnce();
        if (ret != ACL_SUCCESS) {
            printf("FAIL: warmup execute ret=%d\n", ret);
            return 1;
        }
    }
    aclrtEvent startEv = nullptr;
    aclrtEvent endEv = nullptr;
    aclrtCreateEvent(&startEv);
    aclrtCreateEvent(&endEv);
    aclrtRecordEvent(startEv, stream);
    for (int i = 0; i < repeat; ++i) {
        ret = runOnce();
        if (ret != ACL_SUCCESS) {
            printf("FAIL: execute ret=%d\n", ret);
            return 1;
        }
    }
    aclrtRecordEvent(endEv, stream);
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        printf("FAIL: sync ret=%d\n", ret);
        return 1;
    }
    float totalMs = 0.0f;
    aclrtEventElapsedTime(&totalMs, startEv, endEv);
    printf("perf M=%d N=%d K=%d is_sign_h_nz=%d repeat=%d total_ms=%.4f avg_ms=%.4f\n", M, N, K, isSignHNz, repeat,
           totalMs, totalMs / repeat);
    aclrtDestroyEvent(startEv);
    aclrtDestroyEvent(endEv);

    std::vector<uint8_t> yHost(static_cast<size_t>(yBytes), 0);
    std::vector<uint8_t> scaleHost(static_cast<size_t>(scaleBytes), 0);
    CHECK_RET(aclrtMemcpy(yHost.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "copy y");
    CHECK_RET(aclrtMemcpy(scaleHost.data(), scaleBytes, scaleDev, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              "copy scale");
    WriteFile(yPath, yHost);
    WriteFile(scalePath, scaleHost);

    aclDestroyTensor(xTensor);
    aclDestroyTensor(signHTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(scaleTensor);
    aclrtFree(xDev);
    aclrtFree(signHDev);
    aclrtFree(yDev);
    aclrtFree(scaleDev);
    if (wsDev != nullptr) {
        aclrtFree(wsDev);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    printf("OK\n");
    return 0;
}
