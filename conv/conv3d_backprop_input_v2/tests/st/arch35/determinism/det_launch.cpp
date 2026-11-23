/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */
/*!
 * \file det_launch.cpp
 * \brief Determinism harness for conv3d_backprop_input_v2 (dx) 2.1 §2.4.
 *
 * One process keeps ONE context (aclInit / aclrtSetDevice / aclrtCreateStream once)
 * and performs N launches of the same fixed input bins, dumping the raw output
 * bytes after each launch.  Before every launch the output buffer is filled with
 * the non-zero dirty value 0x7F via aclrtMemset, so that both "incomplete write"
 * and "missing zero-fill" defects surface (2.1 §2.4.1 附加①).
 *
 * The same binary is invoked three times by run_determinism.sh:
 *   --launch 3  (same process)        -> same_1..3.bin
 *   --launch 2  (independent process) -> p1_1..2.bin
 *   --launch 2  (independent process) -> p2_1..2.bin
 * 7 buffers total; bitwise_compare.py --det runs all C(7,2) pairs.
 *
 * Usage:
 *   det_launch --case case.json [--case case2.json ...] --input-dir DIR \
 *              --out-prefix PREFIX [--launch N] [--device 0] \
 *              [--concurrent-launch K]
 *
 * case.json is a flat object as emitted by streamk_cases.py (determinism/cases.json
 * entries): id, dtype, y[], filter[], out_backprop[], strides[], pads[],
 * dilations[], groups, data_format, input_size[], input_size_dtype.
 * Input bins (little-endian, raw): <input-dir>/<id>_input_size.bin,
 * <id>_filter.bin, <id>_out_backprop.bin.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_convolution_backward.h"

#if __has_include(<aclnnop/aclnn_mul.h>)
#include "aclnnop/aclnn_mul.h"
#define DET_HAS_ACLNN_MUL 1
#else
#define DET_HAS_ACLNN_MUL 0
#endif

namespace {

/* ------------------------------------------------------------------ */
/* minimal JSON reader (flat object: numbers, strings, bool, arrays)   */
/* ------------------------------------------------------------------ */
struct JVal {
    enum Type { NUL, NUM, STR, BOOL, ARR, OBJ } type = NUL;
    double num = 0.0;
    std::string str;
    bool b = false;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
};

class JParser {
public:
    explicit JParser(const std::string& s) : s_(s) {}
    JVal parse() {
        skip();
        JVal v = value();
        return v;
    }

private:
    void skip() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) {
            ++i_;
        }
    }
    char peek() { skip(); return i_ < s_.size() ? s_[i_] : '\0'; }
    void expect(char c) {
        skip();
        if (i_ >= s_.size() || s_[i_] != c) {
            throw std::runtime_error(std::string("json: expected '") + c + "' at " + std::to_string(i_));
        }
        ++i_;
    }
    std::string string() {
        expect('"');
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\' && i_ + 1 < s_.size()) {
                ++i_;
            }
            out.push_back(s_[i_++]);
        }
        expect('"');
        return out;
    }
    JVal value() {
        JVal v;
        char c = peek();
        if (c == '{') {
            v.type = JVal::OBJ;
            expect('{');
            if (peek() == '}') { ++i_; return v; }
            while (true) {
                std::string k = string();
                expect(':');
                v.obj[k] = value();
                if (peek() == ',') { ++i_; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            v.type = JVal::ARR;
            expect('[');
            if (peek() == ']') { ++i_; return v; }
            while (true) {
                v.arr.push_back(value());
                if (peek() == ',') { ++i_; continue; }
                expect(']');
                break;
            }
        } else if (c == '"') {
            v.type = JVal::STR;
            v.str = string();
        } else if (c == 't') {
            for (const char* t : {"true"}) { (void)t; }
            if (s_.compare(i_, 4, "true") == 0) { i_ += 4; v.type = JVal::BOOL; v.b = true; }
            else { throw std::runtime_error("json: bad literal"); }
        } else if (c == 'f') {
            if (s_.compare(i_, 5, "false") == 0) { i_ += 5; v.type = JVal::BOOL; v.b = false; }
            else { throw std::runtime_error("json: bad literal"); }
        } else if (c == 'n') {
            if (s_.compare(i_, 4, "null") == 0) { i_ += 4; v.type = JVal::NUL; }
            else { throw std::runtime_error("json: bad literal"); }
        } else {
            v.type = JVal::NUM;
            size_t start = i_;
            while (i_ < s_.size() && (std::strchr("-+0123456789.eE", s_[i_]) != nullptr)) { ++i_; }
            v.num = std::stod(s_.substr(start, i_ - start));
        }
        return v;
    }
    const std::string& s_;
    size_t i_ = 0;
};

const JVal* Get(const JVal& o, const std::string& k) {
    if (o.type != JVal::OBJ) { return nullptr; }
    auto it = o.obj.find(k);
    return it == o.obj.end() ? nullptr : &it->second;
}

std::vector<int64_t> AsIntVec(const JVal* v) {
    std::vector<int64_t> out;
    if (v == nullptr || v->type != JVal::ARR) { return out; }
    for (const auto& e : v->arr) {
        out.push_back(static_cast<int64_t>(e.type == JVal::NUM ? e.num : 0));
    }
    return out;
}

int64_t AsInt(const JVal* v, int64_t def = 0) {
    return (v != nullptr && v->type == JVal::NUM) ? static_cast<int64_t>(v->num) : def;
}

std::string AsStr(const JVal* v, const std::string& def = "") {
    return (v != nullptr && v->type == JVal::STR) ? v->str : def;
}

/* ------------------------------------------------------------------ */
/* helpers                                                            */
/* ------------------------------------------------------------------ */
#define DET_CHECK(cond, msg)                                                          \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[det_launch] ERROR: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
            return -1;                                                                \
        }                                                                             \
    } while (0)

int64_t ShapeSize(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) { n *= d; }
    return n;
}

size_t DtypeBytes(const std::string& dtype) {
    if (dtype == "float16" || dtype == "bfloat16") { return 2; }
    if (dtype == "float32") { return 4; }
    if (dtype == "int32") { return 4; }
    if (dtype == "int64") { return 8; }
    return 0;
}

aclDataType AclDtype(const std::string& dtype) {
    if (dtype == "float16") { return ACL_FLOAT16; }
    if (dtype == "bfloat16") { return ACL_BF16; }
    if (dtype == "float32") { return ACL_FLOAT; }
    if (dtype == "int32") { return ACL_INT32; }
    if (dtype == "int64") { return ACL_INT64; }
    return ACL_DT_UNDEFINED;
}

std::vector<int64_t> Strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> st(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        st[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * st[static_cast<size_t>(i + 1)];
    }
    return st;
}

/*! Load a raw little-endian bin; returns host buffer sized to `expected` bytes. */
std::vector<uint8_t> LoadBin(const std::string& path, size_t expected) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<uint8_t> buf(expected);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected));
    if (static_cast<size_t>(f.gcount()) != expected) {
        throw std::runtime_error("short read on " + path);
    }
    return buf;
}

void DestroyTensor(aclTensor* t) {
    if (t != nullptr) { aclDestroyTensor(t); }
}

void FreePtr(void* p) {
    if (p != nullptr) { aclrtFree(p); }
}

int64_t FileSize(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { return -1; }
    return static_cast<int64_t>(f.tellg());
}

/* ------------------------------------------------------------------ */
/* case + launch state                                                */
/* ------------------------------------------------------------------ */
struct CaseSpec {
    std::string id;
    std::string dtype;
    std::vector<int64_t> y;
    std::vector<int64_t> filter;
    std::vector<int64_t> outBackprop;
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 1;
    std::string data_format = "NCDHW";
    std::vector<int64_t> input_size;
    std::string input_size_dtype = "int32";
};

bool LoadCase(const std::string& path, CaseSpec* c) {
    std::ifstream f(path);
    if (!f) { return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        JVal root = JParser(ss.str()).parse();
        c->id = AsStr(Get(root, "id"), "");
        c->dtype = AsStr(Get(root, "dtype"), "float16");
        c->y = AsIntVec(Get(root, "y"));
        c->filter = AsIntVec(Get(root, "filter"));
        c->outBackprop = AsIntVec(Get(root, "out_backprop"));
        c->strides = AsIntVec(Get(root, "strides"));
        c->pads = AsIntVec(Get(root, "pads"));
        c->dilations = AsIntVec(Get(root, "dilations"));
        c->groups = AsInt(Get(root, "groups"), 1);
        c->data_format = AsStr(Get(root, "data_format"), "NCDHW");
        c->input_size = AsIntVec(Get(root, "input_size"));
        c->input_size_dtype = AsStr(Get(root, "input_size_dtype"), "int32");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[det_launch] case json parse failed: %s\n", e.what());
        return false;
    }
    return !(c->id.empty() || c->y.size() != 5 || c->filter.size() != 5 || c->outBackprop.size() != 5 ||
             c->strides.size() != 3 || c->pads.size() != 6 || c->dilations.size() != 3);
}

/*! Second-stream interference probe (2.1 §2.4.1 附加②).
 *
 * Resources are held until the caller has launched the dx kernel on the main
 * stream, so the two kernels really overlap on the device.
 */
class NoiseProbe {
public:
    int Enqueue(aclrtStream stream) {
        const std::vector<int64_t> shape = {64, 64};
        const size_t n = 64 * 64;
        std::vector<float> host(n, 1.0f);
        auto st = Strides(shape);
        if (aclrtMalloc(&devA_, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(&devB_, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(&devC_, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return -1;
        }
        aclrtMemcpy(devA_, n * sizeof(float), host.data(), n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(devB_, n * sizeof(float), host.data(), n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        a_ = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, st.data(), 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), devA_);
        b_ = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, st.data(), 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), devB_);
        c_ = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, st.data(), 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), devC_);
        aclOpExecutor* exec = nullptr;
        if (aclnnMulGetWorkspaceSize(a_, b_, c_, &ws_, &exec) != ACL_SUCCESS) { return -1; }
        if (ws_ > 0 && aclrtMalloc(&wsDev_, ws_, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) { return -1; }
        return aclnnMul(wsDev_, ws_, exec, stream) == ACL_SUCCESS ? 0 : -1;
    }

    void Release() {
        FreePtr(wsDev_);
        wsDev_ = nullptr;
        DestroyTensor(a_);
        DestroyTensor(b_);
        DestroyTensor(c_);
        a_ = b_ = c_ = nullptr;
        FreePtr(devA_);
        FreePtr(devB_);
        FreePtr(devC_);
        devA_ = devB_ = devC_ = nullptr;
    }

    ~NoiseProbe() { Release(); }

private:
    void* devA_ = nullptr;
    void* devB_ = nullptr;
    void* devC_ = nullptr;
    aclTensor* a_ = nullptr;
    aclTensor* b_ = nullptr;
    aclTensor* c_ = nullptr;
    uint64_t ws_ = 0;
    void* wsDev_ = nullptr;
};

class DetRunner {
public:
    ~DetRunner() { Finalize(); }

    int Init(int32_t deviceId) {
        if (aclInit(nullptr) != ACL_SUCCESS) { return -1; }
        inited_ = true;
        if (aclrtSetDevice(deviceId) != ACL_SUCCESS) { return -1; }
        deviceSet_ = true;
        if (aclrtCreateStream(&stream_) != ACL_SUCCESS) { return -1; }
        return 0;
    }

    void Finalize() {
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (inited_) { aclFinalize(); inited_ = false; }
    }

    /*! One launch of `c` on the main stream; prefill with 0x7F; dump bytes. */
    int Launch(const CaseSpec& c, const std::string& inputDir, const std::string& outPrefix,
               int launchIndex, bool concurrent) {
        const size_t yBytes = static_cast<size_t>(ShapeSize(c.y)) * DtypeBytes(c.dtype);
        const size_t fBytes = static_cast<size_t>(ShapeSize(c.filter)) * DtypeBytes(c.dtype);
        const size_t dyBytes = static_cast<size_t>(ShapeSize(c.outBackprop)) * DtypeBytes(c.dtype);
        // input_size is a 1-D const tensor holding the 5 output dims [N,C,D,H,W] (or NDHWC order).
        const size_t isBytes = static_cast<size_t>(c.input_size.size()) * DtypeBytes(c.input_size_dtype);
        const std::string pre = inputDir + "/" + c.id;
        std::vector<uint8_t> hostIs, hostF, hostDy;
        try {
            hostIs = LoadBin(pre + "_input_size.bin", isBytes);
            hostF = LoadBin(pre + "_filter.bin", fBytes);
            hostDy = LoadBin(pre + "_out_backprop.bin", dyBytes);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[det_launch] %s\n", e.what());
            return -1;
        }

        void* devIs = nullptr;
        void* devF = nullptr;
        void* devDy = nullptr;
        void* devY = nullptr;
        void* devInput = nullptr;
        DET_CHECK(aclrtMalloc(&devIs, isBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc input_size");
        DET_CHECK(aclrtMalloc(&devInput, yBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc forward input");
        DET_CHECK(aclrtMalloc(&devF, fBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc filter");
        DET_CHECK(aclrtMalloc(&devDy, dyBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc dy");
        DET_CHECK(aclrtMalloc(&devY, yBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc y");

        struct Guard {
            std::vector<void*> ptrs;
            ~Guard() { for (void* p : ptrs) { FreePtr(p); } }
        } guard{{devIs, devF, devDy, devY, devInput}};

        DET_CHECK(aclrtMemcpy(devIs, isBytes, hostIs.data(), isBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  "h2d input_size");
        DET_CHECK(aclrtMemcpy(devF, fBytes, hostF.data(), fBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  "h2d filter");
        DET_CHECK(aclrtMemcpy(devDy, dyBytes, hostDy.data(), dyBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  "h2d dy");

        // Dirty prefill: every launch starts from 0x7F bytes (never from zeroed memory).
        DET_CHECK(aclrtMemset(devY, yBytes, 0x7F, yBytes) == ACL_SUCCESS, "prefill y with 0x7F");
        // `input` carries only shape info for the gradInput leg; keep it zeroed so the
        // call never reads the dirty prefill pattern.
        DET_CHECK(aclrtMemset(devInput, yBytes, 0, yBytes) == ACL_SUCCESS, "zero forward input");

        const aclFormat fmt = (c.data_format == "NDHWC") ? ACL_FORMAT_NDHWC : ACL_FORMAT_NCDHW;
        const auto ySt = Strides(c.y);
        const auto fSt = Strides(c.filter);
        const auto dySt = Strides(c.outBackprop);
        const std::vector<int64_t> isShape = {static_cast<int64_t>(c.input_size.size())};
        const auto isSt = Strides(isShape);
        aclTensor* tIs = aclCreateTensor(isShape.data(), isShape.size(),
                                         AclDtype(c.input_size_dtype), isSt.data(), 0, ACL_FORMAT_ND,
                                         isShape.data(), isShape.size(), devIs);
        aclTensor* tF = aclCreateTensor(c.filter.data(), c.filter.size(), AclDtype(c.dtype), fSt.data(), 0, fmt,
                                        c.filter.data(), c.filter.size(), devF);
        aclTensor* tDy = aclCreateTensor(c.outBackprop.data(), c.outBackprop.size(), AclDtype(c.dtype), dySt.data(),
                                         0, fmt, c.outBackprop.data(), c.outBackprop.size(), devDy);
        aclTensor* tY = aclCreateTensor(c.y.data(), c.y.size(), AclDtype(c.dtype), ySt.data(), 0, fmt, c.y.data(),
                                        c.y.size(), devY);
        // aclnnConvolutionBackward signature takes `input` (the forward input) to infer gradInput shape.
        const auto yStrides = ySt;
        aclTensor* tInput = aclCreateTensor(c.y.data(), c.y.size(), AclDtype(c.dtype),
                                            yStrides.data(), 0, fmt, c.y.data(), c.y.size(), devInput);
        struct TGuard {
            std::vector<aclTensor*> ts;
            ~TGuard() { for (aclTensor* t : ts) { DestroyTensor(t); } }
        } tguard{{tIs, tF, tDy, tY, tInput}};

        // Mirror examples/arch35: bias is absent (outputMask[2]=false) but biasSizes still
        // carries the Cout-length bias shape descriptor.
        std::vector<int64_t> biasSize = {c.filter.empty() ? 1 : c.filter[0]};
        aclIntArray* biasSizes = aclCreateIntArray(biasSize.data(), biasSize.size());
        aclIntArray* strideArr = aclCreateIntArray(c.strides.data(), c.strides.size());
        std::vector<int64_t> pad3 = {c.pads[0], c.pads[2], c.pads[4]};
        aclIntArray* padArr = aclCreateIntArray(pad3.data(), pad3.size());
        aclIntArray* dilArr = aclCreateIntArray(c.dilations.data(), c.dilations.size());
        // transposed=false -> outputPadding is unused; keep zeros (example convention).
        std::vector<int64_t> outPad = {0, 0, 0};
        aclIntArray* outPadArr = aclCreateIntArray(outPad.data(), outPad.size());
        bool outMaskHost[3] = {true, false, false};
        aclBoolArray* outMask = aclCreateBoolArray(outMaskHost, 3);
        struct AGuard {
            std::vector<void*> as;
            ~AGuard() {
                for (void* p : as) { aclDestroyIntArray(reinterpret_cast<aclIntArray*>(p)); }
            }
        } aguard{{biasSizes, strideArr, padArr, dilArr, outPadArr}};
        (void)aguard;

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        int rc = 0;
        auto ret = aclnnConvolutionBackwardGetWorkspaceSize(
            tDy, tInput, tF, biasSizes, strideArr, padArr, dilArr, /*transposed=*/false, outPadArr,
            static_cast<int>(c.groups), outMask, /*cubeMathType=*/1, tY, nullptr, nullptr, &workspaceSize,
            &executor);
        if (ret != ACL_SUCCESS) {
            std::fprintf(stderr, "[det_launch] %s GetWorkspaceSize failed: %d\n", c.id.c_str(), ret);
            aclDestroyBoolArray(outMask);
            return -1;
        }
        void* wsDev = nullptr;
        if (workspaceSize > 0) {
            if (aclrtMalloc(&wsDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) { rc = -1; }
        }
        if (rc == 0) {
            if (concurrent) {
                // A second stream runs an unrelated small op concurrently (L1-E-04).
                aclrtStream other = nullptr;
                if (aclrtCreateStream(&other) == ACL_SUCCESS) {
                    NoiseProbe probe;
                    if (probe.Enqueue(other) != 0) {
                        std::fprintf(stderr, "[det_launch] WARN: concurrent probe enqueue failed\n");
                    }
                    ret = aclnnConvolutionBackward(wsDev, workspaceSize, executor, stream_);
                    if (ret != ACL_SUCCESS) {
                        std::fprintf(stderr, "[det_launch] %s launch failed: %d\n", c.id.c_str(), ret);
                        rc = -1;
                    }
                    aclrtSynchronizeStream(other);
                    probe.Release();
                    aclrtDestroyStream(other);
                } else {
                    ret = aclnnConvolutionBackward(wsDev, workspaceSize, executor, stream_);
                    if (ret != ACL_SUCCESS) { rc = -1; }
                }
            } else {
                ret = aclnnConvolutionBackward(wsDev, workspaceSize, executor, stream_);
                if (ret != ACL_SUCCESS) {
                    std::fprintf(stderr, "[det_launch] %s launch failed: %d\n", c.id.c_str(), ret);
                    rc = -1;
                }
            }
        }
        aclDestroyBoolArray(outMask);
        FreePtr(wsDev);
        if (rc != 0) { return rc; }

        DET_CHECK(aclrtSynchronizeStream(stream_) == ACL_SUCCESS, "SynchronizeStream");
        std::vector<uint8_t> hostY(yBytes, 0);
        DET_CHECK(aclrtMemcpy(hostY.data(), yBytes, devY, yBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                  "d2h y");
        const std::string out = outPrefix + "_" + std::to_string(launchIndex) + ".bin";
        std::ofstream of(out, std::ios::binary);
        of.write(reinterpret_cast<const char*>(hostY.data()), static_cast<std::streamsize>(yBytes));
        of.close();
        if (!of) {
            std::fprintf(stderr, "[det_launch] failed to write %s\n", out.c_str());
            return -1;
        }
        std::printf("[det_launch] %s launch#%d -> %s (%zu bytes, prefill=0x7F)\n", c.id.c_str(), launchIndex,
                    out.c_str(), yBytes);
        return 0;
    }

private:
    aclrtStream stream_ = nullptr;
    bool inited_ = false;
    bool deviceSet_ = false;
    int32_t deviceId_ = 0;
};

void Usage() {
    std::printf(
        "Usage: det_launch --case <case.json> [--case ...] --input-dir DIR --out-prefix PREFIX\n"
        "                  [--launch N] [--device ID] [--concurrent-launch K]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> caseFiles;
    std::string inputDir;
    std::string outPrefix;
    int launches = 1;
    int deviceId = 0;
    int concurrentLaunch = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[det_launch] missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--case") {
            caseFiles.push_back(next("--case"));
        } else if (a == "--input-dir") {
            inputDir = next("--input-dir");
        } else if (a == "--out-prefix") {
            outPrefix = next("--out-prefix");
        } else if (a == "--launch") {
            launches = std::atoi(next("--launch").c_str());
        } else if (a == "--device") {
            deviceId = std::atoi(next("--device").c_str());
        } else if (a == "--concurrent-launch") {
            concurrentLaunch = std::atoi(next("--concurrent-launch").c_str());
        } else if (a == "-h" || a == "--help") {
            Usage();
            return 0;
        } else {
            std::fprintf(stderr, "[det_launch] unknown arg: %s\n", a.c_str());
            Usage();
            return 2;
        }
    }
    if (caseFiles.empty() || inputDir.empty() || outPrefix.empty() || launches < 1) {
        Usage();
        return 2;
    }
    std::vector<CaseSpec> cases(caseFiles.size());
    for (size_t i = 0; i < caseFiles.size(); ++i) {
        if (!LoadCase(caseFiles[i], &cases[i])) {
            std::fprintf(stderr, "[det_launch] invalid case file: %s\n", caseFiles[i].c_str());
            return 2;
        }
    }
    DetRunner runner;
    if (runner.Init(deviceId) != 0) {
        std::fprintf(stderr, "[det_launch] acl init failed\n");
        return 1;
    }
    int idx = 0;
    for (int round = 0; round < launches; ++round) {
        for (const auto& c : cases) {
            ++idx;
            const bool concurrent = (concurrentLaunch == idx);
            if (runner.Launch(c, inputDir, outPrefix, idx, concurrent) != 0) {
                std::fprintf(stderr, "[det_launch] launch %d failed\n", idx);
                return 1;
            }
        }
    }
    return 0;
}
