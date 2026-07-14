/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Bin-driven device runner for aclnnApplyTopKTopP (ops-nn ApplyTopKTopPWithSorted).
 *
 * Reads logits.bin / p.bin / k.bin from CWD, calls the op on device, writes out.bin.
 * argv: <batch> <vocab> <dtype: fp32|fp16> <hasP:0|1> <hasK:0|1>
 * p/k are OPTIONAL inputs; when absent we pass a null aclTensor.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_top_k_top_p.h"

#define CHECK_RET(cond, expr)                          \
    do {                                               \
        if (!(cond)) {                                 \
            expr;                                      \
        }                                              \
    } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static std::vector<char> ReadBin(const std::string& path, size_t bytes)
{
    std::vector<char> buf(bytes);
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { printf("cannot open %s\n", path.c_str()); exit(1); }
    size_t got = fread(buf.data(), 1, bytes, f);
    fclose(f);
    if (got != bytes) { printf("short read %s: %zu/%zu\n", path.c_str(), got, bytes); exit(1); }
    return buf;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclInit %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtSetDevice %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtCreateStream %d\n", ret); return ret);
    return 0;
}

static int MakeTensor(const std::vector<char>& host, const std::vector<int64_t>& shape, aclDataType dt,
                      void** devAddr, aclTensor** tensor)
{
    size_t bytes = host.size();
    auto ret = aclrtMalloc(devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, printf("malloc %d\n", ret); return ret);
    ret = aclrtMemcpy(*devAddr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, printf("memcpyH2D %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; i--) strides[i] = shape[i + 1] * strides[i + 1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND,
                              shape.data(), shape.size(), *devAddr);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 6) { printf("usage: %s batch vocab fp32|fp16 hasP hasK\n", argv[0]); return 1; }
    int64_t batch = atoll(argv[1]);
    int64_t vocab = atoll(argv[2]);
    std::string dtype = argv[3];
    bool hasP = atoi(argv[4]) != 0;
    bool hasK = atoi(argv[5]) != 0;
    bool isFp16 = (dtype == "fp16");
    size_t elemBytes = isFp16 ? 2 : 4;
    aclDataType dt = isFp16 ? ACL_FLOAT16 : ACL_FLOAT;

    int32_t deviceId = 0;
    aclrtStream stream;
    if (Init(deviceId, &stream) != 0) return 1;

    std::vector<int64_t> logitsShape = {batch, vocab};
    std::vector<int64_t> pShape = {batch};
    std::vector<int64_t> kShape = {batch};
    std::vector<int64_t> outShape = {batch, vocab};

    void *logitsDev = nullptr, *pDev = nullptr, *kDev = nullptr, *outDev = nullptr;
    aclTensor *logits = nullptr, *p = nullptr, *k = nullptr, *out = nullptr;

    auto logitsHost = ReadBin("logits.bin", batch * vocab * elemBytes);
    MakeTensor(logitsHost, logitsShape, dt, &logitsDev, &logits);

    if (hasP) {
        auto pHost = ReadBin("p.bin", batch * elemBytes);
        MakeTensor(pHost, pShape, dt, &pDev, &p);
    }
    if (hasK) {
        auto kHost = ReadBin("k.bin", batch * 4);
        MakeTensor(kHost, kShape, ACL_INT32, &kDev, &k);
    }
    std::vector<char> outHost(batch * vocab * elemBytes, 0);
    MakeTensor(outHost, outShape, dt, &outDev, &out);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnApplyTopKTopPGetWorkspaceSize(logits, p, k, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("GetWorkspaceSize FAILED %d\n", ret); return 2);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, printf("ws malloc %d\n", ret); return 2);
    }
    ret = aclnnApplyTopKTopP(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnApplyTopKTopP FAILED %d\n", ret); return 3);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("sync %d\n", ret); return 3);

    ret = aclrtMemcpy(outHost.data(), outHost.size(), outDev, outHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, printf("memcpyD2H %d\n", ret); return 3);
    FILE* fo = fopen("out.bin", "wb");
    fwrite(outHost.data(), 1, outHost.size(), fo);
    fclose(fo);
    printf("OK ws=%llu\n", (unsigned long long)workspaceSize);

    aclDestroyTensor(logits);
    if (p) aclDestroyTensor(p);
    if (k) aclDestroyTensor(k);
    aclDestroyTensor(out);
    aclrtFree(logitsDev);
    if (pDev) aclrtFree(pDev);
    if (kDev) aclrtFree(kDev);
    aclrtFree(outDev);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
