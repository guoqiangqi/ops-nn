/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_gru_backward.cpp
 * \brief GRU Backward 端到端测试 — 验证 host -> tiling -> kernel 流程打通
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <cmath>

#include "acl/acl.h"
#include "aclnnop/aclnn_gru_backward.h"

#define CHECK_ACL(msg, expr)                                              \
    do {                                                                   \
        aclError _ret = (expr);                                            \
        if (_ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ERROR] " << msg << " ret=" << _ret              \
                      << " " << __FILE__ << ":" << __LINE__ << std::endl;  \
            return -1;                                                     \
        }                                                                  \
    } while (0)

#define CHECK_RET(msg, expr)                                              \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::cerr << "[ERROR] " << msg                                 \
                      << " " << __FILE__ << ":" << __LINE__ << std::endl;  \
            return -1;                                                     \
        }                                                                  \
    } while (0)

// 维度 (默认与 gru.py: B,T,I,H = 2,3,4,5 对齐; 可由 argv 覆盖以测多组 shape)
static int64_t T = 3;
static int64_t B = 2;
static int64_t I = 4;
static int64_t H = 5;
static constexpr int64_t GATES = 3;

static int64_t ShapeSize(const std::vector<int64_t> &s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static int CreateTensor(const std::vector<float> &data,
                        const std::vector<int64_t> &shape,
                        aclDataType dtype, void **addr, aclTensor **tensor) {
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    auto ret = aclrtMalloc(addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return -1;
    ret = aclrtMemcpy(*addr, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { aclrtFree(*addr); return -1; }

    std::vector<int64_t> strides(shape.size());
    strides[shape.size() - 1] = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];

    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                               strides.data(), 0, ACL_FORMAT_ND,
                               shape.data(), shape.size(), *addr);
    return (*tensor != nullptr) ? 0 : -1;
}

static int CreateZeros(const std::vector<int64_t> &shape,
                       aclDataType dtype, void **addr, aclTensor **tensor) {
    return CreateTensor(std::vector<float>(ShapeSize(shape), 0.0f), shape, dtype, addr, tensor);
}

// Data from PyTorch torch.manual_seed(42), nn.GRU(4,5,1)
// Weights transposed to kernel layout: w_ih[I,3H], w_hh[H,3H]
static std::vector<float> ReadBin(const char *path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << std::endl; return {}; }
    f.seekg(0, std::ios::end);
    size_t len = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<float> data(len / sizeof(float));
    f.read(reinterpret_cast<char*>(data.data()), len);
    std::cout << "Read " << path << ": " << data.size() << " floats" << std::endl;
    return data;
}

static void PrintResult(const char *name, void *addr, const std::vector<int64_t> &shape) {
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> host(n);
    aclrtMemcpy(host.data(), bytes, addr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << name << "=[";
    for (int64_t i = 0; i < std::min(n, (int64_t)8); ++i)
        std::cout << host[i] << (i + 1 < std::min(n, (int64_t)8) ? "," : "");
    if (n > 8) std::cout << ",...";
    std::cout << "](" << n << " elems)" << std::endl;
}

// 单元素 TensorList
struct TL { void *addr; aclTensor *t; aclTensorList *l; };

static int MakeTL(const std::vector<float> &data, const std::vector<int64_t> &shape,
                  aclDataType dtype, TL &out) {
    if (CreateTensor(data, shape, dtype, &out.addr, &out.t) != 0) return -1;
    aclTensor *a[] = {out.t};
    out.l = aclCreateTensorList(a, 1);
    return (out.l != nullptr) ? 0 : -1;
}

int main(int argc, char **argv) {
    std::cout << "===== GRU Backward ACLNN Test =====" << std::endl;

    // 可选: argv 覆盖 T B I H, 便于多组 shape 测试
    if (argc >= 5) {
        T = std::atol(argv[1]);
        B = std::atol(argv[2]);
        I = std::atol(argv[3]);
        H = std::atol(argv[4]);
    }
    std::cout << "[INFO] shape T=" << T << " B=" << B << " I=" << I << " H=" << H << std::endl;

    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS && ret != ACL_ERROR_REPEAT_INITIALIZE) {
        std::cerr << "aclInit failed " << ret << std::endl;
        return -1;
    }
    int32_t dev = 3;
    CHECK_ACL("aclrtSetDevice", aclrtSetDevice(dev));

    aclrtStream stream = nullptr;
    CHECK_ACL("aclrtCreateStream", aclrtCreateStream(&stream));

    aclDataType dt = ACL_FLOAT;

    // ===== Read test data from binary files =====
    auto xData = ReadBin("test_data/x.bin");
    auto h0Data = ReadBin("test_data/h0.bin");
    auto wIhData = ReadBin("test_data/w_ih.bin");
    auto wHhData = ReadBin("test_data/w_hh.bin");
    auto rData = ReadBin("test_data/r.bin");
    auto zData = ReadBin("test_data/z.bin");
    auto nData = ReadBin("test_data/n.bin");
    auto hnData = ReadBin("test_data/hn.bin");
    auto hOutData = ReadBin("test_data/h_out.bin");
    auto dyData = ReadBin("test_data/dy.bin");
    auto dhData = ReadBin("test_data/dh.bin");
    std::vector<float> zeroBias(GATES * H, 0.0f);  // bias 现为 [3H]

    // ---- inputs ----
    void *xAddr; aclTensor *xT;
    CHECK_RET("create x", CreateTensor(xData, {T,B,I}, dt, &xAddr, &xT) == 0);

    TL hxTL;
    CHECK_RET("create hx", MakeTL(h0Data, {B,H}, dt, hxTL) == 0);

    void *wIhA, *wHhA, *bIhA, *bHhA;
    aclTensor *wIhT, *wHhT, *bIhT, *bHhT;
    CHECK_RET("w_ih", CreateTensor(wIhData, {GATES*H,I}, dt, &wIhA, &wIhT) == 0);   // [3H,I]
    CHECK_RET("w_hh", CreateTensor(wHhData, {GATES*H,H}, dt, &wHhA, &wHhT) == 0);   // [3H,H]
    CHECK_RET("b_ih", CreateTensor(zeroBias, {GATES*H}, dt, &bIhA, &bIhT) == 0);    // [3H]
    CHECK_RET("b_hh", CreateTensor(zeroBias, {GATES*H}, dt, &bHhA, &bHhT) == 0);    // [3H]
    aclTensor *pArr[] = {wIhT, wHhT, bIhT, bHhT};
    auto *paramsL = aclCreateTensorList(pArr, 4);
    CHECK_RET("params list", paramsL != nullptr);

    void *dyA; aclTensor *dyT;
    CHECK_RET("dy", CreateTensor(dyData, {T,B,H}, dt, &dyA, &dyT) == 0);

    void *dhA; aclTensor *dhT;
    CHECK_RET("dh", CreateTensor(dhData, {1,B,H}, dt, &dhA, &dhT) == 0);

    // gates from forward pass
    auto makeGateTL = [&](const std::vector<float> &d) -> TL {
        TL tl;
        if (MakeTL(d, {T,B,H}, dt, tl) != 0) { std::cerr << "gateTL failed" << std::endl; }
        return tl;
    };
    TL rTL = makeGateTL(rData), zTL = makeGateTL(zData), nTL = makeGateTL(nData);
    TL hnTL = makeGateTL(hnData), hTL = makeGateTL(hOutData);

    // ---- outputs ----
    void *dxOA; aclTensor *dxOT;
    CHECK_RET("dxOut", CreateZeros({T,B,I}, dt, &dxOA, &dxOT) == 0);

    void *dhPOA; aclTensor *dhPOT;
    CHECK_RET("dhPrevOut", CreateZeros({1,B,H}, dt, &dhPOA, &dhPOT) == 0);

    void *dwIOA, *dwHOA, *dbIOA, *dbHOA;
    aclTensor *dwIOT, *dwHOT, *dbIOT, *dbHOT;
    CHECK_RET("dw_ih_o", CreateZeros({GATES*H,I}, dt, &dwIOA, &dwIOT) == 0);  // [3H,I] = w_ih 形 (grad=param)
    CHECK_RET("dw_hh_o", CreateZeros({GATES*H,H}, dt, &dwHOA, &dwHOT) == 0);
    CHECK_RET("db_ih_o", CreateZeros({GATES*H}, dt, &dbIOA, &dbIOT) == 0);   // [3H]
    CHECK_RET("db_hh_o", CreateZeros({GATES*H}, dt, &dbHOA, &dbHOT) == 0);   // [3H]
    aclTensor *dpArr[] = {dwIOT, dwHOT, dbIOT, dbHOT};
    auto *dpL = aclCreateTensorList(dpArr, 4);
    CHECK_RET("dparamsOut list", dpL != nullptr);

    // ---- call L2 API ----
    std::cout << "[INFO] aclnnGRUBackwardGetWorkspaceSize..." << std::endl;
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;

    auto status = aclnnGRUBackwardGetWorkspaceSize(
        xT, paramsL, hxTL.l, dyT, dhT,
        rTL.l, zTL.l, nTL.l, hnTL.l, hTL.l,
        nullptr,  // batchSizes
        true,     // hasBias
        1,        // numLayers
        false,    // bidirectional
        false,    // batchFirst
        dxOT, dhPOT, dpL,
        &ws, &exec);

    if (status != 0) {
        std::cerr << "[ERROR] GetWorkspaceSize failed, status=" << status << std::endl;
        return -1;
    }
    std::cout << "[INFO] GetWorkspaceSize OK, ws=" << ws << std::endl;

    void *wsAddr = nullptr;
    if (ws > 0) {
        CHECK_ACL("aclrtMalloc ws", aclrtMalloc(&wsAddr, ws, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    std::cout << "[INFO] aclnnGRUBackward..." << std::endl;
    status = aclnnGRUBackward(wsAddr, ws, exec, stream);
    if (status != 0) {
        std::cerr << "[ERROR] aclnnGRUBackward failed, status=" << status << std::endl;
        return -1;
    }
    CHECK_ACL("aclrtSynchronizeStream", aclrtSynchronizeStream(stream));
    std::cout << "[INFO] aclnnGRUBackward OK!" << std::endl;

    // ---- print results ----
    std::cout << "\n===== Results =====" << std::endl;
    PrintResult("dxOut",     dxOA,  {T,B,I});
    PrintResult("dhPrevOut", dhPOA, {1,B,H});
    PrintResult("dwIhOut",   dwIOA, {GATES*H,I});
    PrintResult("dwHhOut",   dwHOA, {GATES*H,H});
    PrintResult("dbIhOut",   dbIOA, {GATES*H});
    PrintResult("dbHhOut",   dbHOA, {GATES*H});

    // ---- dump full outputs for off-line (Python) comparison ----
    auto dumpBin = [](const char *path, void *addr, int64_t n) {
        std::vector<float> host(static_cast<size_t>(n));
        aclrtMemcpy(host.data(), static_cast<size_t>(n) * sizeof(float), addr,
                    static_cast<size_t>(n) * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<char *>(host.data()), static_cast<std::streamsize>(n) * sizeof(float));
        std::cout << "Dumped " << path << ": " << n << " floats" << std::endl;
    };
    dumpBin("out_dx.bin",     dxOA,  T * B * I);
    dumpBin("out_dhprev.bin", dhPOA, 1 * B * H);
    dumpBin("out_dbih.bin",   dbIOA, GATES * H);

    // ---- cleanup ----
    if (wsAddr) aclrtFree(wsAddr);
    aclDestroyTensorList(dpL);
    aclrtFree(dxOA); aclDestroyTensor(dxOT);
    aclrtFree(dhPOA); aclDestroyTensor(dhPOT);
    aclrtFree(dwIOA); aclDestroyTensor(dwIOT);
    aclrtFree(dwHOA); aclDestroyTensor(dwHOT);
    aclrtFree(dbIOA); aclDestroyTensor(dbIOT);
    aclrtFree(dbHOA); aclDestroyTensor(dbHOT);

    auto freeTL = [](TL &tl){ aclDestroyTensorList(tl.l); aclrtFree(tl.addr); aclDestroyTensor(tl.t); };
    freeTL(rTL); freeTL(zTL); freeTL(nTL); freeTL(hnTL); freeTL(hTL);
    aclrtFree(dyA); aclDestroyTensor(dyT);
    aclrtFree(dhA); aclDestroyTensor(dhT);
    aclDestroyTensorList(paramsL);
    aclrtFree(wIhA); aclDestroyTensor(wIhT);
    aclrtFree(wHhA); aclDestroyTensor(wHhT);
    aclrtFree(bIhA); aclDestroyTensor(bIhT);
    aclrtFree(bHhA); aclDestroyTensor(bHhT);
    freeTL(hxTL);
    aclrtFree(xAddr); aclDestroyTensor(xT);

    aclrtDestroyStream(stream);
    aclrtResetDevice(dev);
    aclFinalize();
    std::cout << "\n[INFO] TEST PASSED!" << std::endl;
    return 0;
}
