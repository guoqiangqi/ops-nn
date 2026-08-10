/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <fstream>
#include "acl/acl.h"
#include "aclnnop/aclnn_dequant_swiglu_quant_v2.h"

template <typename T>
void Mk(const std::vector<T>& d, const std::vector<int64_t>& shape, void** dev, aclDataType dt, aclTensor** t)
{
    int64_t n = 1;
    for (auto v : shape)
        n *= v;
    size_t sz = n * sizeof(T);
    aclrtMalloc(dev, sz, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(*dev, sz, d.data(), sz, ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<int64_t> st(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--)
        st[i] = shape[i + 1] * st[i + 1];
    *t = aclCreateTensor(shape.data(), shape.size(), dt, st.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), *dev);
}
int main(int argc, char** argv)
{
    int mode = atoi(argv[1]), qmode = atoi(argv[2]);
    int64_t M = atoll(argv[3]), H2 = atoll(argv[4]), H = H2 / 2;
    float clamp = (float)atof(argv[5]), alpha = (float)atof(argv[6]), gbias = (float)atof(argv[7]);
    int actleft = atoi(argv[8]), gn = atoi(argv[9]);
    std::vector<int64_t> gsz(gn);
    for (int i = 0; i < gn; i++)
        gsz[i] = atoll(argv[10 + i]);
    const char* inpath = argv[10 + gn];
    const char* outpath = argv[11 + gn];
    std::ifstream f(inpath, std::ios::binary);
    std::vector<int32_t> x(M * H2);
    f.read((char*)x.data(), M * H2 * sizeof(int32_t));
    std::vector<float> ws(gn * H2);
    f.read((char*)ws.data(), gn * H2 * sizeof(float));
    std::vector<float> as(M);
    f.read((char*)as.data(), M * sizeof(float));
    std::vector<float> qs(gn * H);
    f.read((char*)qs.data(), gn * H * sizeof(float));
    std::vector<float> qo(gn * H);
    f.read((char*)qo.data(), gn * H * sizeof(float));
    std::vector<int64_t> gi(gn);
    for (int i = 0; i < gn; i++)
        gi[i] = gsz[i];
    f.close();

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream s;
    aclrtCreateStream(&s);
    void *xD, *wsD, *asD, *qsD, *qoD = nullptr, *giD, *yD, *soD;
    aclTensor *xT, *wsT, *asT, *qsT, *qoT = nullptr, *giT, *yT, *soT;
    Mk(x, {M, H2}, &xD, ACL_INT32, &xT);
    Mk(ws, {gn, H2}, &wsD, ACL_FLOAT, &wsT);
    Mk(as, {M}, &asD, ACL_FLOAT, &asT);
    Mk(qs, {gn, H}, &qsD, ACL_FLOAT, &qsT);
    if (qmode == 0) {
        Mk(qo, {gn, H}, &qoD, ACL_FLOAT, &qoT);
    }
    Mk(gi, {gn}, &giD, ACL_INT64, &giT);
    std::vector<int8_t> yd(M * H, 0);
    Mk(yd, {M, H}, &yD, ACL_INT8, &yT);
    std::vector<float> sod(M, 0);
    Mk(sod, {M}, &soD, ACL_FLOAT, &soT);

    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    char qm[16];
    strcpy(qm, (qmode == 0) ? "static" : "dynamic");
    char rm[8];
    strcpy(rm, "rint");
    auto r = aclnnDequantSwigluQuantV2GetWorkspaceSize(xT, wsT, asT, nullptr, qsT, qoT, giT, (bool)actleft, qm, 2, rm,
                                                       -1, mode, clamp, alpha, gbias, yT, soT, &wsz, &ex);
    if (r != ACL_SUCCESS) {
        printf("plan fail mode=%d ret=%d\n", mode, r);
        return r;
    }
    void* wa = nullptr;
    if (wsz > 0)
        aclrtMalloc(&wa, wsz, ACL_MEM_MALLOC_HUGE_FIRST);
    r = aclnnDequantSwigluQuantV2(wa, wsz, ex, s);
    if (r != ACL_SUCCESS) {
        printf("run fail ret=%d\n", r);
        return r;
    }
    aclrtSynchronizeStream(s);
    std::vector<int8_t> yo(M * H, 0);
    aclrtMemcpy(yo.data(), M * H, yD, M * H, ACL_MEMCPY_DEVICE_TO_HOST);
    std::ofstream of(outpath, std::ios::binary);
    of.write((char*)yo.data(), M * H);
    of.close();
    aclrtFree(xD);
    aclrtFree(wsD);
    aclrtFree(asD);
    aclrtFree(qsD);
    if (qoD)
        aclrtFree(qoD);
    aclrtFree(giD);
    aclrtFree(yD);
    aclrtFree(soD);
    if (wa)
        aclrtFree(wa);
    aclrtDestroyStream(s);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
