/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// MaxPool2dWithMask self-test runner: reads cases.json, generates input, runs the
// operator via aclnnMaxPool2dWithMask, and compares against a C++ golden.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_max_pool2d_with_mask.h"
#include "nlohmann/json.hpp"

using json = nlohmann::json;

static uint32_t gSeed = 123456789u;
static uint32_t NextRand()
{
    gSeed = gSeed * 1664525u + 1013904223u;
    return gSeed;
}

static float Float16ToF32(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -14;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FF;
            f = sign | static_cast<uint32_t>(e + 127) << 23 | (mant << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000 | (mant << 13);
    } else {
        f = sign | static_cast<uint32_t>(exp - 15 + 127) << 23 | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t F32ToFloat16(float in)
{
    uint32_t x;
    std::memcpy(&x, &in, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00 | (mant ? 0x200 | (mant >> 13) : 0));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x800000;
        int shift = 14 - exp;
        uint16_t half = static_cast<uint16_t>(mant >> shift);
        uint32_t rem = mant & ((1u << shift) - 1);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1))) {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00);
    }
    uint16_t half = static_cast<uint16_t>((exp << 10) | (mant >> 13));
    uint32_t rem = mant & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) {
        ++half;
    }
    return static_cast<uint16_t>(sign | half);
}

static uint16_t F32ToBf16(float in)
{
    uint32_t x;
    std::memcpy(&x, &in, sizeof(x));
    uint16_t half = static_cast<uint16_t>(x >> 16);
    if ((x & 0xFFFF) > 0x8000 || ((x & 0xFFFF) == 0x8000 && (half & 1))) {
        ++half;
    }
    return half;
}

static float Bf16ToF32(uint16_t b)
{
    uint32_t f = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (int64_t d : shape) {
        s *= d;
    }
    return s;
}

static int CreateTensor(const void* data, int64_t numElems, int64_t elemBytes, const std::vector<int64_t>& shape,
                        aclDataType dtype, void** deviceAddr, aclTensor** tensor)
{
    int64_t bytes = numElems * elemBytes;
    if (aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return 1;
    }
    if (aclrtMemcpy(*deviceAddr, bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return 1;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return *tensor == nullptr ? 1 : 0;
}

static int MakePair(const std::vector<int64_t>& v, int64_t def, int64_t& a, int64_t& b)
{
    if (v.empty()) {
        a = def;
        b = def;
    } else if (v.size() == 1) {
        a = v[0];
        b = v[0];
    } else {
        a = v[0];
        b = v[1];
    }
    return 0;
}

static int64_t PoolOutDim(int64_t inSize, int64_t k, int64_t s, int64_t p, bool ceilMode)
{
    int64_t numerator = inSize + 2 * p - (k - 1) - 1;
    if (!ceilMode) {
        int64_t q = numerator / s;
        int64_t r = numerator % s;
        if (r < 0) {
            --q;
        }
        return q + 1;
    }
    int64_t q = -numerator / s;
    int64_t r = -numerator % s;
    if (r < 0) {
        --q;
    }
    int64_t out = -q + 1;
    if ((out - 1) * s >= inSize + p) {
        --out;
    }
    return out;
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: test_runner <cases.json>" << std::endl;
        return 1;
    }
    std::ifstream in(argv[1]);
    json cases;
    in >> cases;

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    int pass = 0;
    int fail = 0;
    for (const auto& cs : cases) {
        std::string name = cs["case_name"];
        auto inDesc = cs["input_desc"][0];
        std::string dtype = inDesc["data_type"];
        std::vector<int64_t> shape = inDesc["shape"];
        int64_t rank = static_cast<int64_t>(shape.size());

        int64_t n = 1;
        int64_t c = shape[0];
        int64_t h = shape[1];
        int64_t w = shape[2];
        if (rank == 4) {
            n = shape[0];
            c = shape[1];
            h = shape[2];
            w = shape[3];
        }

        std::vector<int64_t> kList, sList, pList, dList;
        bool ceilMode = false;
        for (const auto& a : cs["attr_desc"]) {
            std::string an = a["name"];
            if (an == "kernelSize")
                kList = a["value"].get<std::vector<int64_t>>();
            else if (an == "stride")
                sList = a["value"].get<std::vector<int64_t>>();
            else if (an == "padding")
                pList = a["value"].get<std::vector<int64_t>>();
            else if (an == "dilation")
                dList = a["value"].get<std::vector<int64_t>>();
            else if (an == "ceilMode")
                ceilMode = a["value"].get<bool>();
        }
        int64_t kH = 0, kW = 0, sH = 0, sW = 0, pH = 0, pW = 0, dH = 0, dW = 0;
        MakePair(kList, 1, kH, kW);
        MakePair(sList, kH, sH, sW);
        MakePair(pList, 0, pH, pW);
        MakePair(dList, 1, dH, dW);

        int64_t ho = PoolOutDim(h, kH, sH, pH, ceilMode);
        int64_t wo = PoolOutDim(w, kW, sW, pW, ceilMode);
        int64_t hw = ho * wo;
        int64_t j = kH * kW;
        int64_t maskW = ((hw + 15) / 16 + 1) * 32;
        int64_t totalSlices = n * c;

        // Generate input values exactly representable in all dtypes (k/8).
        int64_t numIn = ShapeSize(shape);
        std::vector<float> inF32(numIn);
        for (int64_t i = 0; i < numIn; ++i) {
            int64_t k = static_cast<int64_t>(NextRand() % 81) - 40;
            inF32[i] = static_cast<float>(k) / 8.0f;
        }

        int64_t elemBytes = 4;
        aclDataType aclDtype = ACL_FLOAT;
        std::vector<uint8_t> inBytes;
        std::vector<float> inAsF32 = inF32;
        if (dtype == "float16") {
            elemBytes = 2;
            aclDtype = ACL_FLOAT16;
            inBytes.resize(numIn * 2);
            for (int64_t i = 0; i < numIn; ++i) {
                uint16_t v = F32ToFloat16(inF32[i]);
                std::memcpy(&inBytes[i * 2], &v, 2);
                inAsF32[i] = Float16ToF32(v);
            }
        } else if (dtype == "bfloat16") {
            elemBytes = 2;
            aclDtype = ACL_BF16;
            inBytes.resize(numIn * 2);
            for (int64_t i = 0; i < numIn; ++i) {
                uint16_t v = F32ToBf16(inF32[i]);
                std::memcpy(&inBytes[i * 2], &v, 2);
                inAsF32[i] = Bf16ToF32(v);
            }
        } else {
            inBytes.resize(numIn * 4);
            std::memcpy(inBytes.data(), inF32.data(), numIn * 4);
        }

        // Golden.
        std::vector<float> goldOut(totalSlices * hw, -3.402823466e38f);
        std::vector<int32_t> goldIdx(totalSlices * hw, 0);
        for (int64_t nc = 0; nc < totalSlices; ++nc) {
            const float* base = &inAsF32[nc * h * w];
            for (int64_t oh = 0; oh < ho; ++oh) {
                for (int64_t ow = 0; ow < wo; ++ow) {
                    float best = -3.402823466e38f;
                    int32_t bidx = 0;
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        int64_t ih = oh * sH - pH + kh * dH;
                        if (ih < 0 || ih >= h)
                            continue;
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            int64_t iw = ow * sW - pW + kw * dW;
                            if (iw < 0 || iw >= w)
                                continue;
                            float v = base[ih * w + iw];
                            if (v > best) {
                                best = v;
                                bidx = static_cast<int32_t>(ih * w + iw);
                            }
                        }
                    }
                    int64_t oi = (nc * ho + oh) * wo + ow;
                    goldOut[oi] = best;
                    goldIdx[oi] = bidx;
                }
            }
        }

        void* xDev = nullptr;
        void* outDev = nullptr;
        void* idxDev = nullptr;
        aclTensor* x = nullptr;
        aclTensor* out = nullptr;
        aclTensor* indices = nullptr;

        std::vector<int64_t> outShape = (rank == 4) ? std::vector<int64_t>{n, c, ho, wo} :
                                                      std::vector<int64_t>{c, ho, wo};
        std::vector<int64_t> idxShape = (rank == 4) ? std::vector<int64_t>{n, c, j, maskW} :
                                                      std::vector<int64_t>{c, j, maskW};
        std::vector<uint8_t> outZ(ShapeSize(outShape) * elemBytes, 0);
        std::vector<int8_t> idxZ(ShapeSize(idxShape), 0);
        if (CreateTensor(inBytes.data(), numIn, elemBytes, shape, aclDtype, &xDev, &x) != 0 ||
            CreateTensor(outZ.data(), ShapeSize(outShape), elemBytes, outShape, aclDtype, &outDev, &out) != 0 ||
            CreateTensor(idxZ.data(), ShapeSize(idxShape), 1, idxShape, ACL_INT8, &idxDev, &indices) != 0) {
            std::cerr << name << " create tensor failed" << std::endl;
            ++fail;
            continue;
        }

        aclIntArray* kArr = aclCreateIntArray(kList.data(), kList.size());
        aclIntArray* sArr = aclCreateIntArray(sList.data(), sList.size());
        aclIntArray* pArr = aclCreateIntArray(pList.data(), pList.size());
        aclIntArray* dArr = aclCreateIntArray(dList.data(), dList.size());

        uint64_t wsSize = 0;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnMaxPool2dWithMaskGetWorkspaceSize(x, kArr, sArr, pArr, dArr, ceilMode, out, indices, &wsSize,
                                                          &executor);
        bool ok = (ret == ACL_SUCCESS);
        if (ok) {
            void* ws = nullptr;
            if (wsSize > 0) {
                aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
            }
            ret = aclnnMaxPool2dWithMask(ws, wsSize, executor, stream);
            ret = aclrtSynchronizeStream(stream);
            ok = (ret == ACL_SUCCESS);
            if (ws != nullptr)
                aclrtFree(ws);
        }

        if (ok) {
            std::vector<uint8_t> outRes(ShapeSize(outShape) * elemBytes, 0);
            std::vector<int8_t> idxRes(ShapeSize(idxShape), 0);
            aclrtMemcpy(outRes.data(), outRes.size(), outDev, outRes.size(), ACL_MEMCPY_DEVICE_TO_HOST);
            aclrtMemcpy(idxRes.data(), idxRes.size(), idxDev, idxRes.size(), ACL_MEMCPY_DEVICE_TO_HOST);

            for (int64_t i = 0; i < totalSlices * hw; ++i) {
                float got = 0;
                if (dtype == "float16") {
                    uint16_t v;
                    std::memcpy(&v, &outRes[i * 2], 2);
                    got = Float16ToF32(v);
                } else if (dtype == "bfloat16") {
                    uint16_t v;
                    std::memcpy(&v, &outRes[i * 2], 2);
                    got = Bf16ToF32(v);
                } else {
                    std::memcpy(&got, &outRes[i * 4], 4);
                }
                float diff = got - goldOut[i];
                if (diff < 0)
                    diff = -diff;
                if (diff > 1e-5f) {
                    std::cerr << name << " out[" << i << "] = " << got << " expect " << goldOut[i] << std::endl;
                    ok = false;
                    break;
                }
                int32_t gotIdx = 0;
                std::memcpy(&gotIdx, &idxRes[i * 4], 4);
                if (gotIdx != goldIdx[i]) {
                    std::cerr << name << " idx[" << i << "] = " << gotIdx << " expect " << goldIdx[i] << std::endl;
                    ok = false;
                    break;
                }
            }
        } else {
            std::cerr << name << " op run failed" << std::endl;
        }

        aclDestroyTensor(x);
        aclDestroyTensor(out);
        aclDestroyTensor(indices);
        aclDestroyIntArray(kArr);
        aclDestroyIntArray(sArr);
        aclDestroyIntArray(pArr);
        aclDestroyIntArray(dArr);
        aclrtFree(xDev);
        aclrtFree(outDev);
        aclrtFree(idxDev);

        if (ok) {
            ++pass;
        } else {
            ++fail;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::cout << "PASS=" << pass << " FAIL=" << fail << std::endl;
    return fail == 0 ? 0 : 1;
}
