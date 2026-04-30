/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * NOTE: AI-generated test program, technically reviewed.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_multilabel_margin_loss.h"

#define CHECK_RET(cond, action) do { if (!(cond)) { action; } } while (0)
#define LOG_PRINT(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

static int gPass = 0;
static int gTotal = 0;
static float gMaxErr = 0.0f;

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    if (size == 0) size = sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(),
                          hostData.size() * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed: %d\n", ret); return ret);
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// Reference: PyTorch torch.nn.MultiLabelMarginLoss
// Per-row loss = sum_{p in pos} sum_{n in neg} max(0, 1 - x[p] + x[n]) / C
static float RefRow(const std::vector<float>& x, const std::vector<int32_t>& tgt) {
    int64_t C = static_cast<int64_t>(x.size());
    std::vector<bool> isPos(C, false);
    for (auto t : tgt) {
        if (t < 0) break;
        if (t >= 0 && t < C) isPos[t] = true;
    }
    float loss = 0.0f;
    for (auto t : tgt) {
        if (t < 0) break;
        for (int64_t k = 0; k < C; k++) {
            if (!isPos[k]) {
                float v = 1.0f - x[t] + x[k];
                if (v > 0.0f) loss += v;
            }
        }
    }
    return loss / static_cast<float>(C);
}

struct Case {
    const char* name;
    int64_t N, C;
    int64_t reduction;  // 0=none 1=mean 2=sum
};

int RunCase(aclrtStream stream, const Case& c) {
    gTotal++;
    LOG_PRINT("[Case %d] %s  N=%ld C=%ld red=%ld\n", gTotal, c.name, c.N, c.C, c.reduction);

    int64_t total = c.N * c.C;
    std::vector<float> xH(total);
    std::vector<int32_t> tgtH(total);
    for (int64_t i = 0; i < total; i++) {
        xH[i] = static_cast<float>(((i * 13) % 11) - 5) * 0.1f;
        // populate target row: first few valid, then -1 padding
        int64_t row = i / c.C;
        int64_t col = i % c.C;
        int64_t valid = std::min<int64_t>(2, c.C);
        tgtH[i] = (col < valid) ? static_cast<int32_t>((row + col) % c.C) : -1;
    }

    std::vector<int64_t> shape = {c.N, c.C};
    std::vector<int64_t> yShape = (c.reduction == 0) ? std::vector<int64_t>{c.N} : std::vector<int64_t>{};
    int64_t yElems = (c.reduction == 0) ? c.N : 1;

    void *xDev = nullptr, *tgtDev = nullptr, *yDev = nullptr, *isTgtDev = nullptr;
    aclTensor *xT = nullptr, *tgtT = nullptr, *yT = nullptr, *isTgtT = nullptr;

    std::vector<float> yHostInit(yElems, 0.0f);
    std::vector<int32_t> isTgtHostInit(total, 0);

    CreateAclTensor(xH, shape, &xDev, ACL_FLOAT, &xT);
    CreateAclTensor(tgtH, shape, &tgtDev, ACL_INT32, &tgtT);
    CreateAclTensor(yHostInit, yShape, &yDev, ACL_FLOAT, &yT);
    CreateAclTensor(isTgtHostInit, shape, &isTgtDev, ACL_INT32, &isTgtT);

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMultilabelMarginLossGetWorkspaceSize(xT, tgtT, c.reduction, yT, isTgtT, &wsSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  GetWS failed: %d\n", ret); return -1);

    void* wsAddr = nullptr;
    if (wsSize > 0) aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnMultilabelMarginLoss(wsAddr, wsSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  Execute failed: %d\n", ret); return -1);

    aclrtSynchronizeStream(stream);

    std::vector<float> yResult(yElems);
    aclrtMemcpy(yResult.data(), yElems * sizeof(float), yDev, yElems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // compute reference
    std::vector<float> rowLoss(c.N);
    for (int64_t r = 0; r < c.N; r++) {
        std::vector<float> xr(xH.begin() + r * c.C, xH.begin() + (r + 1) * c.C);
        std::vector<int32_t> tr(tgtH.begin() + r * c.C, tgtH.begin() + (r + 1) * c.C);
        rowLoss[r] = RefRow(xr, tr);
    }
    std::vector<float> yRef(yElems, 0.0f);
    if (c.reduction == 0) {
        yRef = rowLoss;
    } else if (c.reduction == 1) {
        float s = 0.0f;
        for (auto v : rowLoss) s += v;
        yRef[0] = (c.N == 0) ? 0.0f : s / static_cast<float>(c.N);
    } else {
        float s = 0.0f;
        for (auto v : rowLoss) s += v;
        yRef[0] = s;
    }

    float maxErr = 0.0f;
    for (int64_t i = 0; i < yElems; i++) {
        float e = std::fabs(yResult[i] - yRef[i]);
        if (e > maxErr) maxErr = e;
    }
    if (maxErr > gMaxErr) gMaxErr = maxErr;

    bool pass = (maxErr < 1e-4f);
    LOG_PRINT("  result[0]=%.6f  ref[0]=%.6f  max_err=%.2e  %s\n",
              yResult[0], yRef[0], maxErr, pass ? "PASS" : "FAIL");
    if (pass) gPass++;

    aclDestroyTensor(xT); aclDestroyTensor(tgtT); aclDestroyTensor(yT); aclDestroyTensor(isTgtT);
    aclrtFree(xDev); aclrtFree(tgtDev); aclrtFree(yDev); aclrtFree(isTgtDev);
    if (wsAddr) aclrtFree(wsAddr);

    return 0;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, return ret);

    std::vector<Case> cases = {
        {"none-small",  4, 5, 0},
        {"mean-small",  4, 5, 1},
        {"sum-small",   4, 5, 2},
        {"mean-med",    8, 16, 1},
        {"sum-multi",   16, 8, 2},
    };
    for (auto& c : cases) RunCase(stream, c);

    LOG_PRINT("\n=== SUMMARY: %d/%d PASSED, max_err=%.2e ===\n", gPass, gTotal, gMaxErr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (gPass == gTotal) ? 0 : 1;
}
