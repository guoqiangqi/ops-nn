/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file bench_grouped_situ_mx_quant.cpp
 * \brief Bit-compare bench driver for GroupedSituMxQuant. Works against BOTH the
 *        ops-nn ported package and the cann-recipes-infer original package: the
 *        aclnn signatures are identical, so the same source is compiled twice,
 *        each binary linking one package's libcust_opapi.
 *
 * Per case: read x.bin / tokens.bin / meta.txt, pre-fill the outputs with the
 * 0xA5 sentinel (so untouched padding rows are comparable), run the op, dump
 * y.bin / mxscale.bin. See docs/bit_compare_guide.md for the full workflow.
 */

#include <acl/acl.h>
#include <aclnnop/aclnn_grouped_situ_mx_quant.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef ACLNN_ERR_PARAM_INVALID
#define ACLNN_ERR_PARAM_INVALID static_cast<aclnnStatus>(161002)
#endif

#define LOG_PRINT(message, ...) printf(message, ##__VA_ARGS__)

namespace {

struct CaseMeta {
    std::string dtype;         // bfloat16 | float16
    std::vector<int64_t> dims; // last dim = 2*EPR
    std::vector<int64_t> tokens;
    double beta = 1.0;
    double linearBeta = 1.0;
    bool highPrecision = false;
    bool activateLeft = false; // default false = gate second half (situ normal)
    std::string weightFile;    // empty = no weight; else path to fp32 weight .bin (N elements)
    std::string note;
};

bool ParseMeta(const std::string& path, CaseMeta& meta)
{
    std::ifstream f(path);
    if (!f.is_open()) {
        LOG_PRINT("[ERROR] cannot open %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0, pos);
        const std::string val = line.substr(pos + 1);
        std::stringstream ss(val);
        if (key == "dtype") {
            ss >> meta.dtype;
        } else if (key == "dims") {
            int64_t v;
            while (ss >> v) {
                meta.dims.push_back(v);
                ss.ignore(1);
            }
        } else if (key == "tokens") {
            int64_t v;
            while (ss >> v) {
                meta.tokens.push_back(v);
                ss.ignore(1);
            }
        } else if (key == "beta") {
            ss >> meta.beta;
        } else if (key == "linear_beta") {
            ss >> meta.linearBeta;
        } else if (key == "hp") {
            int v = 0;
            ss >> v;
            meta.highPrecision = (v != 0);
        } else if (key == "activate_left") {
            int v = 0;
            ss >> v;
            meta.activateLeft = (v != 0);
        } else if (key == "weight_file") {
            meta.weightFile = val;
        } else if (key == "note") {
            meta.note = val;
        }
    }
    return !meta.dims.empty() && !meta.tokens.empty();
}

bool ReadFile(const std::string& path, std::vector<uint8_t>& buf)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    f.seekg(0, std::ios::end);
    const size_t size = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    buf.resize(size);
    f.read(reinterpret_cast<char*>(buf.data()), size);
    return true;
}

bool WriteFile(const std::string& path, const void* data, size_t size)
{
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    f.write(reinterpret_cast<const char*>(data), size);
    return true;
}

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    return n;
}

aclTensor* MakeAclTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* devAddr)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(),
                           shape.size(), devAddr);
}

int RunCase(const std::string& caseDir, const std::string& outDir, aclrtStream stream)
{
    CaseMeta meta;
    if (!ParseMeta(caseDir + "/meta.txt", meta)) {
        LOG_PRINT("[ERROR] bad meta in %s\n", caseDir.c_str());
        return 1;
    }

    const int64_t lastDim = meta.dims.back();
    const int64_t epr = lastDim / 2;
    const int64_t groupCount = (epr + 31) / 32;
    const int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    std::vector<int64_t> leadDims = meta.dims; // (8, 256)
    leadDims.pop_back();
    std::vector<int64_t> yShape = leadDims;  // 【8】
    yShape.push_back(epr);                   // 8, 128
    std::vector<int64_t> mxShape = leadDims; // 【8】
    mxShape.push_back(scaleColNum / 2);      // 【8， 】
    mxShape.push_back(2);

    const aclDataType xDtype = (meta.dtype == "float16") ? ACL_FLOAT16 : ACL_BF16;
    const size_t xBytes = static_cast<size_t>(ShapeSize(meta.dims)) * sizeof(uint16_t);
    const size_t yBytes = static_cast<size_t>(ShapeSize(yShape));
    const size_t mxBytes = static_cast<size_t>(ShapeSize(mxShape));
    const size_t tkBytes = meta.tokens.size() * sizeof(int64_t);

    std::vector<uint8_t> xHost, tkHost;
    if (!ReadFile(caseDir + "/x.bin", xHost) || xHost.size() != xBytes) {
        LOG_PRINT("[ERROR] bad x.bin in %s\n", caseDir.c_str());
        return 1;
    }
    tkHost.resize(tkBytes);
    std::memcpy(tkHost.data(), meta.tokens.data(), tkBytes);

    // outputs pre-filled with the 0xA5 sentinel: rows beyond sum(tokens) must stay 0xA5
    std::vector<uint8_t> yHost(yBytes, 0xA5);
    std::vector<uint8_t> mxHost(mxBytes, 0xA5);

    void *xDev = nullptr, *tkDev = nullptr, *yDev = nullptr, *mxDev = nullptr;
    auto ret = aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    ret |= aclrtMalloc(&tkDev, tkBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    ret |= aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    ret |= aclrtMalloc(&mxDev, mxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] aclrtMalloc failed %d\n", ret);
        return 1;
    }
    aclrtMemcpy(xDev, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tkDev, tkBytes, tkHost.data(), tkBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDev, yBytes, yHost.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(mxDev, mxBytes, mxHost.data(), mxBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* x = MakeAclTensor(meta.dims, xDtype, xDev);
    aclTensor* tokens = MakeAclTensor({static_cast<int64_t>(meta.tokens.size())}, ACL_INT64, tkDev);
    aclTensor* y = MakeAclTensor(yShape, ACL_FLOAT8_E4M3FN, yDev);
    aclTensor* mx = MakeAclTensor(mxShape, ACL_FLOAT8_E8M0, mxDev);

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    // optional per-token fp32 weight: load file when declared
    void* wDev = nullptr;
    aclTensor* wTensor = nullptr;
    if (!meta.weightFile.empty()) {
        std::vector<uint8_t> wHost;
        // weight_file is relative to the CASE directory (same as x.bin/tokens.bin)
        if (!ReadFile(caseDir + "/" + meta.weightFile, wHost) || wHost.empty() || wHost.size() % sizeof(float) != 0) {
            LOG_PRINT("[ERROR] bad weight file %s in %s\n", meta.weightFile.c_str(), caseDir.c_str());
            return 1;
        }
        size_t wBytes = wHost.size();
        ret = aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        ret |= aclrtMemcpy(wDev, wBytes, wHost.data(), wBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("[ERROR] weight alloc/copy failed %d\n", ret);
            return 1;
        }
        int64_t wNum = (int64_t)(wBytes / sizeof(float));
        wTensor = MakeAclTensor({wNum}, ACL_FLOAT, wDev);
    }
    ret = aclnnGroupedSituMxQuantGetWorkspaceSize(x, tokens, wTensor, meta.beta, meta.linearBeta, meta.highPrecision,
                                                  meta.activateLeft, -1, 0, 36, 0.0, "rint", y, mx, &wsSize, &exec);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  -> FAIL stage1 ret=%d\n", static_cast<int>(ret));
        return 1;
    }
    void* ws = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("[ERROR] ws malloc %d\n", ret);
            return 1;
        }
    }
    ret = aclnnGroupedSituMxQuant(ws, wsSize, exec, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  -> FAIL stage2 ret=%d\n", static_cast<int>(ret));
        return 1;
    }
    aclrtSynchronizeStream(stream);

    aclrtMemcpy(yHost.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(mxHost.data(), mxBytes, mxDev, mxBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    // report sentinel violation of padding rows inside the driver as well (both sides
    // must keep the "do not write padding rows" contract)
    int64_t totalRows = ShapeSize(leadDims);
    int64_t validRows = 0;
    for (auto t : meta.tokens) {
        validRows += t;
    }
    if (validRows > totalRows) {
        validRows = totalRows;
    }
    int64_t padTouched = 0;
    for (int64_t r = validRows; r < totalRows; r++) {
        for (int64_t c = 0; c < epr; c++) {
            padTouched += (yHost[r * epr + c] != 0xA5);
        }
        for (int64_t c = 0; c < scaleColNum; c++) {
            padTouched += (mxHost[r * scaleColNum + c] != 0xA5);
        }
    }

    WriteFile(outDir + "/y.bin", yHost.data(), yBytes);
    WriteFile(outDir + "/mxscale.bin", mxHost.data(), mxBytes);
    {
        std::ofstream f(outDir + "/meta.txt");
        f << "dtype=" << meta.dtype << "\ndims=" << meta.dims[0];
        for (size_t i = 1; i < meta.dims.size(); i++) {
            f << "," << meta.dims[i];
        }
        f << "\ntokens=" << meta.tokens[0];
        for (size_t i = 1; i < meta.tokens.size(); i++) {
            f << "," << meta.tokens[i];
        }
        f << "\nvalidRows=" << validRows << "\nepr=" << epr << "\nscaleColNum=" << scaleColNum
          << "\npadTouched=" << padTouched << "\n";
    }

    LOG_PRINT("  -> OK (validRows=%ld/%ld, padTouched=%ld)\n", validRows, totalRows, padTouched);

    aclDestroyTensor(x);
    aclDestroyTensor(tokens);
    if (wTensor != nullptr) {
        aclDestroyTensor(wTensor);
        aclrtFree(wDev);
    }
    aclDestroyTensor(y);
    aclDestroyTensor(mx);
    aclrtFree(xDev);
    aclrtFree(tkDev);
    aclrtFree(yDev);
    aclrtFree(mxDev);
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::string casesDir = "cases";
    std::string outDir = "out";
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--cases-dir" && i + 1 < argc) {
            casesDir = argv[++i];
        } else if (std::string(argv[i]) == "--out-dir" && i + 1 < argc) {
            outDir = argv[++i];
        }
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] aclInit %d\n", ret);
        return 1;
    }
    ret = aclrtSetDevice(deviceId);
    ret |= aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] device init %d\n", ret);
        return 1;
    }

    // iterate case directories in sorted order
    std::vector<std::string> ids;
    {
        std::string findCmd = "ls -1 " + casesDir + " 2>/dev/null | grep -v manifest";
        FILE* p = popen(findCmd.c_str(), "r");
        if (p == nullptr) {
            LOG_PRINT("[ERROR] cannot list %s\n", casesDir.c_str());
            return 1;
        }
        char line[512];
        while (fgets(line, sizeof(line), p) != nullptr) {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
                s.pop_back();
            }
            if (!s.empty() && s.rfind("c", 0) == 0) {
                ids.push_back(s);
            }
        }
        pclose(p);
    }
    if (ids.empty()) {
        LOG_PRINT("[ERROR] no cases under %s (run gen_cases.py first)\n", casesDir.c_str());
        return 1;
    }

    int failed = 0;
    for (const auto& id : ids) {
        LOG_PRINT("--- %s ---\n", id.c_str());
        const std::string cmd = "mkdir -p " + outDir + "/" + id;
        if (system(cmd.c_str()) != 0) {
            return 1;
        }
        failed += RunCase(casesDir + "/" + id, outDir + "/" + id, stream);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    LOG_PRINT("\n=== bench done: %zu cases, %d failed ===\n", ids.size(), failed);
    return failed == 0 ? 0 : 1;
}
