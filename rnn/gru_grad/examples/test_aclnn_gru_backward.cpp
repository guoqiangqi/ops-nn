/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "acl/acl.h"
#include "aclnnop/aclnn_gru_backward.h"

#define CHECK_ACL(msg, expr)                                                                                      \
    do {                                                                                                          \
        aclError _ret = (expr);                                                                                   \
        if (_ret != ACL_SUCCESS) {                                                                                \
            std::cerr << "[ERROR] " << msg << " ret=" << _ret << " " << __FILE__ << ":" << __LINE__ << std::endl; \
            return -1;                                                                                            \
        }                                                                                                         \
    } while (0)

#define CHECK_RET(msg, expr)                                                                   \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            std::cerr << "[ERROR] " << msg << " " << __FILE__ << ":" << __LINE__ << std::endl; \
            return -1;                                                                         \
        }                                                                                      \
    } while (0)

static constexpr int64_t GATES = 3;
static constexpr float EPS = 1e-4f;

static int64_t ShapeSize(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s)
        n *= d;
    return n;
}

static int CreateTensor(const std::vector<float>& data, const std::vector<int64_t>& shape, aclDataType dtype,
                        void** addr, aclTensor** tensor)
{
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    auto ret = aclrtMalloc(addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS)
        return -1;
    ret = aclrtMemcpy(*addr, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        aclrtFree(*addr);
        return -1;
    }

    std::vector<int64_t> strides(shape.size());
    strides[shape.size() - 1] = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];

    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *addr);
    return (*tensor != nullptr) ? 0 : -1;
}

static int CreateZeros(const std::vector<int64_t>& shape, aclDataType dtype, void** addr, aclTensor** tensor)
{
    return CreateTensor(std::vector<float>(ShapeSize(shape), 0.0f), shape, dtype, addr, tensor);
}

static void PrintResult(const char* name, void* addr, const std::vector<int64_t>& shape)
{
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> host(n);
    aclrtMemcpy(host.data(), bytes, addr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << name << " shape=(";
    for (size_t i = 0; i < shape.size(); i++)
        std::cout << shape[i] << (i + 1 < shape.size() ? "," : "");
    std::cout << ") =[";
    for (int64_t i = 0; i < std::min(n, (int64_t)10); ++i)
        std::cout << host[i] << (i + 1 < std::min(n, (int64_t)10) ? "," : "");
    if (n > 10)
        std::cout << ",...";
    std::cout << "]" << std::endl;
}

static std::vector<float> arange(int64_t n, float start = 0.0f)
{
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++)
        v[i] = start + static_cast<float>(i) * 0.1f;
    return v;
}

static std::vector<float> ones(int64_t n) { return std::vector<float>(n, 1.0f); }

static std::vector<float> zeros(int64_t n) { return std::vector<float>(n, 0.0f); }

static std::vector<float> sigmoidVec(int64_t n)
{
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) {
        float x = (static_cast<float>(i % 10) - 5.0f) * 0.5f;
        v[i] = 1.0f / (1.0f + std::exp(-x));
    }
    return v;
}

struct TL {
    void* addr;
    aclTensor* t;
    aclTensorList* l;
};

static int MakeTL(const std::vector<float>& data, const std::vector<int64_t>& shape, aclDataType dtype, TL& out)
{
    if (CreateTensor(data, shape, dtype, &out.addr, &out.t) != 0)
        return -1;
    aclTensor* a[] = {out.t};
    out.l = aclCreateTensorList(a, 1);
    return (out.l != nullptr) ? 0 : -1;
}

int main(int argc, char** argv)
{
    int64_t T = 3, B = 2, I = 4, H = 5;
    bool batchFirst = false;
    if (argc >= 5) {
        T = std::atoll(argv[1]);
        B = std::atoll(argv[2]);
        I = std::atoll(argv[3]);
        H = std::atoll(argv[4]);
    }
    if (argc >= 6)
        batchFirst = (std::atoi(argv[5]) != 0);

    std::cout << "===== GRU Backward Test T=" << T << " B=" << B << " I=" << I << " H=" << H
              << " batchFirst=" << batchFirst << " =====" << std::endl;

    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS && ret != ACL_ERROR_REPEAT_INITIALIZE) {
        std::cerr << "aclInit failed " << ret << std::endl;
        return -1;
    }
    int32_t dev = 0;
    CHECK_ACL("aclrtSetDevice", aclrtSetDevice(dev));
    aclrtStream stream = nullptr;
    CHECK_ACL("aclrtCreateStream", aclrtCreateStream(&stream));

    aclDataType dt = ACL_FLOAT;
    int64_t G3H = GATES * H;

    // ===== Fixed test data =====
    auto xData = arange(T * B * I, 0.1f);   // input: sequential values
    auto h0Data = arange(B * H, 0.2f);      // initial hidden
    auto wIhData = arange(G3H * I, 0.3f);   // w_ih [3H,I]
    auto wHhData = arange(G3H * H, 0.4f);   // w_hh [3H,H]
    auto rData = sigmoidVec(T * B * H);     // reset gate ~ sigmoid
    auto zData = sigmoidVec(T * B * H);     // update gate ~ sigmoid
    auto nData = sigmoidVec(T * B * H);     // new gate ~ sigmoid
    auto hnData = arange(T * B * H, 0.1f);  // hidden-side pre-activation
    auto hOutData = sigmoidVec(T * B * H);  // output hidden
    auto dyData = arange(T * B * H, 0.01f); // output grad
    auto dhData = arange(B * H, 0.02f);     // final grad

    // ---- inputs ----
    void* xAddr;
    aclTensor* xT;
    CHECK_RET("create x", CreateTensor(xData, {T, B, I}, dt, &xAddr, &xT) == 0);

    void* hxA;
    aclTensor* hxT;
    CHECK_RET("create hx", CreateTensor(h0Data, {1, B, H}, dt, &hxA, &hxT) == 0);

    void *wIhA, *wHhA, *bIhA, *bHhA;
    aclTensor *wIhT, *wHhT, *bIhT, *bHhT;
    CHECK_RET("w_ih", CreateTensor(wIhData, {G3H, I}, dt, &wIhA, &wIhT) == 0);
    CHECK_RET("w_hh", CreateTensor(wHhData, {G3H, H}, dt, &wHhA, &wHhT) == 0);
    CHECK_RET("b_ih", CreateTensor(zeros(G3H), {G3H}, dt, &bIhA, &bIhT) == 0);
    CHECK_RET("b_hh", CreateTensor(zeros(G3H), {G3H}, dt, &bHhA, &bHhT) == 0);
    aclTensor* pArr[] = {wIhT, wHhT, bIhT, bHhT};
    auto* paramsL = aclCreateTensorList(pArr, 4);
    CHECK_RET("params list", paramsL != nullptr);

    void* dyA;
    aclTensor* dyT;
    CHECK_RET("dy", CreateTensor(dyData, {T, B, H}, dt, &dyA, &dyT) == 0);

    void* dhA;
    aclTensor* dhT;
    CHECK_RET("dh", CreateTensor(dhData, {1, B, H}, dt, &dhA, &dhT) == 0);

    auto makeGateTL = [&](const std::vector<float>& d) -> TL {
        TL tl;
        if (MakeTL(d, {T, B, H}, dt, tl) != 0) {
            std::cerr << "gateTL failed" << std::endl;
        }
        return tl;
    };
    TL rTL = makeGateTL(rData), zTL = makeGateTL(zData), nTL = makeGateTL(nData);
    TL hnTL = makeGateTL(hnData), hTL = makeGateTL(hOutData);

    // ---- outputs ----
    void* dxOA;
    aclTensor* dxOT;
    CHECK_RET("dxOut", CreateZeros({T, B, I}, dt, &dxOA, &dxOT) == 0);
    void* dhPOA;
    aclTensor* dhPOT;
    CHECK_RET("dhPrevOut", CreateZeros({1, B, H}, dt, &dhPOA, &dhPOT) == 0);
    void *dwIOA, *dwHOA, *dbIOA, *dbHOA;
    aclTensor *dwIOT, *dwHOT, *dbIOT, *dbHOT;
    CHECK_RET("dw_ih_o", CreateZeros({G3H, I}, dt, &dwIOA, &dwIOT) == 0);
    CHECK_RET("dw_hh_o", CreateZeros({G3H, H}, dt, &dwHOA, &dwHOT) == 0);
    CHECK_RET("db_ih_o", CreateZeros({G3H}, dt, &dbIOA, &dbIOT) == 0);
    CHECK_RET("db_hh_o", CreateZeros({G3H}, dt, &dbHOA, &dbHOT) == 0);
    aclTensor* dpArr[] = {dwIOT, dwHOT, dbIOT, dbHOT};
    auto* dpL = aclCreateTensorList(dpArr, 4);
    CHECK_RET("dparamsOut list", dpL != nullptr);

    // ===== Run =====
    std::cout << "[INFO] aclnnGRUBackwardGetWorkspaceSize..." << std::endl;
    uint64_t ws = 0;
    aclOpExecutor* exec = nullptr;
    auto status = aclnnGRUBackwardGetWorkspaceSize(xT, paramsL, hxT, dyT, dhT, rTL.l, zTL.l, nTL.l, hnTL.l, hTL.l,
                                                   nullptr, true, 1, false, batchFirst, dxOT, dhPOT, dpL, &ws, &exec);
    if (status != 0) {
        std::cerr << "[ERROR] GetWorkspaceSize status=" << status << std::endl;
        return -1;
    }
    std::cout << "[INFO] ws=" << ws << std::endl;

    void* wsAddr = nullptr;
    if (ws > 0)
        CHECK_ACL("aclrtMalloc ws", aclrtMalloc(&wsAddr, ws, ACL_MEM_MALLOC_HUGE_FIRST));

    std::cout << "[INFO] aclnnGRUBackward..." << std::endl;
    status = aclnnGRUBackward(wsAddr, ws, exec, stream);
    if (status != 0) {
        std::cerr << "[ERROR] aclnnGRUBackward status=" << status << std::endl;
        return -1;
    }
    CHECK_ACL("aclrtSynchronizeStream", aclrtSynchronizeStream(stream));
    std::cout << "[INFO] OK!" << std::endl;

    // ===== Results =====
    std::cout << "\n===== Results =====" << std::endl;
    PrintResult("dxOut", dxOA, {T, B, I});
    PrintResult("dhPrevOut", dhPOA, {1, B, H});
    PrintResult("dwIhOut", dwIOA, {G3H, I});
    PrintResult("dwHhOut", dwHOA, {G3H, H});
    PrintResult("dbIhOut", dbIOA, {G3H});
    PrintResult("dbHhOut", dbHOA, {G3H});

    // ===== Cleanup =====
    if (wsAddr)
        aclrtFree(wsAddr);
    aclDestroyTensorList(dpL);
    aclrtFree(dxOA);
    aclDestroyTensor(dxOT);
    aclrtFree(dhPOA);
    aclDestroyTensor(dhPOT);
    aclrtFree(dwIOA);
    aclDestroyTensor(dwIOT);
    aclrtFree(dwHOA);
    aclDestroyTensor(dwHOT);
    aclrtFree(dbIOA);
    aclDestroyTensor(dbIOT);
    aclrtFree(dbHOA);
    aclDestroyTensor(dbHOT);
    auto freeTL = [](TL& tl) {
        aclDestroyTensorList(tl.l);
        aclrtFree(tl.addr);
        aclDestroyTensor(tl.t);
    };
    freeTL(rTL);
    freeTL(zTL);
    freeTL(nTL);
    freeTL(hnTL);
    freeTL(hTL);
    aclrtFree(dyA);
    aclDestroyTensor(dyT);
    aclrtFree(dhA);
    aclDestroyTensor(dhT);
    aclDestroyTensorList(paramsL);
    aclrtFree(wIhA);
    aclDestroyTensor(wIhT);
    aclrtFree(wHhA);
    aclDestroyTensor(wHhT);
    aclrtFree(bIhA);
    aclDestroyTensor(bIhT);
    aclrtFree(bHhA);
    aclDestroyTensor(bHhT);
    aclrtFree(hxA);
    aclDestroyTensor(hxT);
    aclrtFree(xAddr);
    aclDestroyTensor(xT);
    aclrtDestroyStream(stream);
    aclrtResetDevice(dev);
    aclFinalize();
    std::cout << "\n[INFO] TEST PASSED!" << std::endl;
    return 0;
}
