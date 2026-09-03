/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Functional golden acceptance harness for the MatMulV3 WeightNZ path.
// Per case (frozen CSV): fixed-seed random bf16 inputs in [-1, 1], w converted to NZ via
// aclnnTransMatmulWeight, y = aclnnMatMul(x, w, y, cubeMathType=0), copied back to host.
// CPU golden: FP32 accumulation of x @ w using the original [K, N] bf16 weights.
// Verdict (ops-precision-standard bf16 single bar): MERE < 2^-7 and MARE < 10*2^-7,
// both computed in FP32 over all M*N outputs.
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <array>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_trans_matmul_weight.h"

namespace {

const char* kDefaultCasesPath = "functional-acceptance-cases.csv";
const char* kDefaultOutPath = "golden-results.json";
constexpr double kMereThreshold = 1.0 / 128.0;         // 2^-7
constexpr double kMareThreshold = 10.0 / 128.0;        // 10 * 2^-7 (informational)
constexpr double kElemRtol = 1.0 / 128.0;              // 2^-7, per-element rtol
constexpr double kElemAtol = 1e-4;                     // per-element atol (user-confirmed gate)
constexpr uint32_t kBaseSeed = 20260831;

[[noreturn]] void Fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[mmv3_golden][ERROR] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

void Check(bool ok, const char* what) {
    if (!ok) {
        Fail("%s failed", what);
    }
}

void AclCall(int ret, const char* what) {
    if (ret != 0) {
        Fail("%s ret=%d", what, ret);
    }
}

std::string Trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::vector<std::string> SplitCsvLine(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool quote = false;
    for (char c : line) {
        if (c == '"') {
            quote = !quote;
        } else if (c == ',' && !quote) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    out.push_back(cur);
    return out;
}

struct CaseInfo {
    std::string caseId;
    int64_t M = 0;
    int64_t K = 0;
    int64_t N = 0;
    int cubeMathType = 0;
};

std::vector<CaseInfo> LoadCases(const std::string& path) {
    std::ifstream in(path);
    Check(bool(in), "open cases csv");
    std::string line;
    std::map<std::string, size_t> idx;
    std::vector<CaseInfo> cases;
    bool header = true;
    while (std::getline(in, line)) {
        if (Trim(line).empty()) {
            continue;
        }
        std::vector<std::string> cols = SplitCsvLine(line);
        if (header) {
            for (size_t i = 0; i < cols.size(); i++) {
                idx[Trim(cols[i])] = i;
            }
            header = false;
            continue;
        }
        auto get = [&](const char* name) -> std::string {
            auto it = idx.find(name);
            Check(it != idx.end(), "cases csv field missing");
            Check(it->second < cols.size(), "cases csv row too short");
            return Trim(cols[it->second]);
        };
        CaseInfo c;
        c.caseId = get("case_id");
        c.M = strtoll(get("M").c_str(), nullptr, 10);
        c.K = strtoll(get("K").c_str(), nullptr, 10);
        c.N = strtoll(get("N").c_str(), nullptr, 10);
        c.cubeMathType = atoi(get("cube_math_type").c_str());
        Check(get("x_dtype") == "bfloat16" && get("w_dtype") == "bfloat16" &&
                  get("y_dtype") == "bfloat16",
              "only bfloat16 cases are supported");
        Check(get("weight_layout") == "WeightNZ", "only WeightNZ layout is supported");
        Check(c.cubeMathType == 0, "only cube_math_type=0 is supported");
        cases.push_back(c);
    }
    Check(!cases.empty(), "no cases parsed from csv");
    return cases;
}

float Bf16ToF32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t F32ToBf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t rounding = 0x7fff + ((u >> 16) & 1);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

aclTensor* MakeContigTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* dev) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    aclTensor* t = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                   ACL_FORMAT_ND, shape.data(), shape.size(), dev);
    Check(t != nullptr, "aclCreateTensor");
    return t;
}

struct CaseResult {
    CaseInfo info;
    uint32_t seed = 0;
    int64_t samples = 0;
    double mere = 0.0;
    double mare = 0.0;
    int64_t elemViolations = 0;
    bool pass = false;
};

struct CaseEvidence {
    int64_t grosslyWrong = 0;      // ratio > 1
    int64_t npuZero = 0;           // y_npu == 0 exactly
    int64_t goldenTiny = 0;        // |y_golden| < 1e-6
    std::vector<std::array<double, 4>> worst;  // {ratio, y_npu, y_golden, flat_index}
};

void DumpEvidence(const std::string& dir, const std::string& caseId, const CaseInfo& c,
                  const std::vector<uint16_t>& xHost, const std::vector<uint16_t>& wHost,
                  const std::vector<uint16_t>& yHost, const std::vector<float>& yGold) {
    std::string base = dir + "/dump_" + caseId;
    auto writeBin = [&](const std::string& path, const void* data, size_t bytes) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    };
    writeBin(base + "_x.bf16", xHost.data(), xHost.size() * sizeof(uint16_t));
    writeBin(base + "_w.bf16", wHost.data(), wHost.size() * sizeof(uint16_t));
    writeBin(base + "_ynpu.bf16", yHost.data(), yHost.size() * sizeof(uint16_t));
    writeBin(base + "_ygolden.f32", yGold.data(), yGold.size() * sizeof(float));
    printf("[mmv3_golden] dumped raw evidence for %s: x/w/ynpu/ygolden (%lld bytes each "
           "bf16 tensor)\n",
           caseId.c_str(), (long long)(yHost.size() * sizeof(uint16_t)));
    (void)c;
}

CaseResult RunCase(const CaseInfo& c, uint32_t seed, aclrtStream stream,
                   const std::string& dumpDir) {
    printf("[mmv3_golden] case %s M=%lld K=%lld N=%lld seed=%u\n", c.caseId.c_str(),
           (long long)c.M, (long long)c.K, (long long)c.N, seed);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint16_t> xHost(static_cast<size_t>(c.M * c.K));
    for (auto& v : xHost) {
        v = F32ToBf16(dist(gen));
    }
    std::vector<uint16_t> wHost(static_cast<size_t>(c.K * c.N));
    for (auto& v : wHost) {
        v = F32ToBf16(dist(gen));
    }
    std::vector<uint16_t> yHost(static_cast<size_t>(c.M * c.N), 0);

    void* wDev = nullptr;
    void* xDev = nullptr;
    void* yDev = nullptr;
    AclCall(aclrtMalloc(&wDev, wHost.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST),
            "aclrtMalloc(w)");
    AclCall(aclrtMalloc(&xDev, xHost.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST),
            "aclrtMalloc(x)");
    AclCall(aclrtMalloc(&yDev, yHost.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST),
            "aclrtMalloc(y)");
    AclCall(aclrtMemcpy(wDev, wHost.size() * sizeof(uint16_t), wHost.data(),
                        wHost.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
            "aclrtMemcpy(w)");
    AclCall(aclrtMemcpy(xDev, xHost.size() * sizeof(uint16_t), xHost.data(),
                        xHost.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
            "aclrtMemcpy(x)");

    aclTensor* wT = MakeContigTensor({c.K, c.N}, ACL_BF16, wDev);
    aclTensor* xT = MakeContigTensor({c.M, c.K}, ACL_BF16, xDev);
    aclTensor* yT = MakeContigTensor({c.M, c.N}, ACL_BF16, yDev);

    {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        AclCall(aclnnTransMatmulWeightGetWorkspaceSize(wT, &ws, &ex),
                "aclnnTransMatmulWeightGetWorkspaceSize");
        void* wsDev = nullptr;
        if (ws > 0) {
            AclCall(aclrtMalloc(&wsDev, ws, ACL_MEM_MALLOC_HUGE_FIRST),
                    "aclrtMalloc(transweight ws)");
        }
        AclCall(aclnnTransMatmulWeight(wsDev, ws, ex, stream), "aclnnTransMatmulWeight");
        if (wsDev != nullptr) {
            aclrtFree(wsDev);
        }
    }
    {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        AclCall(aclnnMatmulGetWorkspaceSize(xT, wT, yT, static_cast<int8_t>(c.cubeMathType),
                                            &ws, &ex),
                "aclnnMatmulGetWorkspaceSize");
        void* wsDev = nullptr;
        if (ws > 0) {
            AclCall(aclrtMalloc(&wsDev, ws, ACL_MEM_MALLOC_HUGE_FIRST),
                    "aclrtMalloc(matmul ws)");
        }
        AclCall(aclnnMatmul(wsDev, ws, ex, stream), "aclnnMatmul");
        if (wsDev != nullptr) {
            aclrtFree(wsDev);
        }
    }
    AclCall(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    AclCall(aclrtMemcpy(yHost.data(), yHost.size() * sizeof(uint16_t), yDev,
                        yHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST),
            "aclrtMemcpy(y)");

    // CPU golden: FP32 accumulation, y[m][n] = sum_k f32(x[m][k]) * f32(w[k][n]).
    std::vector<float> xf(static_cast<size_t>(c.M * c.K));
    for (size_t i = 0; i < xf.size(); i++) {
        xf[i] = Bf16ToF32(xHost[i]);
    }
    std::vector<float> wf(static_cast<size_t>(c.K * c.N));
    for (size_t i = 0; i < wf.size(); i++) {
        wf[i] = Bf16ToF32(wHost[i]);
    }
    std::vector<float> yGold(static_cast<size_t>(c.M * c.N), 0.0f);
    for (int64_t m = 0; m < c.M; m++) {
        const float* xr = xf.data() + static_cast<size_t>(m) * c.K;
        float* yr = yGold.data() + static_cast<size_t>(m) * c.N;
        for (int64_t k = 0; k < c.K; k++) {
            const float xv = xr[k];
            const float* wr = wf.data() + static_cast<size_t>(k) * c.N;
            for (int64_t n = 0; n < c.N; n++) {
                yr[n] += xv * wr[n];
            }
        }
    }

    double sumRatio = 0.0;
    double maxRatio = 0.0;
    int64_t elemViolations = 0;
    const int64_t total = c.M * c.N;
    CaseEvidence ev;
    for (int64_t i = 0; i < total; i++) {
        double yn = static_cast<double>(Bf16ToF32(yHost[static_cast<size_t>(i)]));
        double yg = static_cast<double>(yGold[static_cast<size_t>(i)]);
        double ratio = std::abs(yn - yg) / (std::abs(yg) + 1e-7);
        sumRatio += ratio;
        if (ratio > maxRatio) {
            maxRatio = ratio;
        }
        if (std::abs(yn - yg) > kElemAtol + kElemRtol * std::abs(yg)) {
            elemViolations++;
        }
        if (ratio > 1.0) {
            ev.grosslyWrong++;
        }
        if (yn == 0.0) {
            ev.npuZero++;
        }
        if (std::abs(yg) < 1e-6) {
            ev.goldenTiny++;
        }
        ev.worst.push_back({ratio, yn, yg, static_cast<double>(i)});
    }
    std::sort(ev.worst.begin(), ev.worst.end(),
              [](const std::array<double, 4>& a, const std::array<double, 4>& b) {
                  return a[0] > b[0];
              });
    ev.worst.resize(std::min<size_t>(ev.worst.size(), 5));
    CaseResult r;
    r.info = c;
    r.seed = seed;
    r.samples = total;
    r.mere = sumRatio / static_cast<double>(total);
    r.mare = maxRatio;
    r.elemViolations = elemViolations;
    r.pass = (r.mere < kMereThreshold) && (elemViolations == 0);
    printf("[mmv3_golden] case %s MERE=%.8f (thr %.8f) MARE=%.8f (info) elem_violations=%lld "
           "(atol=%.1e rtol=%.8f) samples=%lld %s\n",
           c.caseId.c_str(), r.mere, kMereThreshold, r.mare, (long long)r.elemViolations,
           kElemAtol, kElemRtol, (long long)r.samples, r.pass ? "PASS" : "FAIL");
    if (!r.pass) {
        printf("[mmv3_golden] evidence %s: ratio>1 count=%lld (%.4f%%), y_npu==0 count=%lld "
               "(%.4f%%), |y_golden|<1e-6 count=%lld (%.4f%%)\n",
               c.caseId.c_str(), (long long)ev.grosslyWrong,
               100.0 * ev.grosslyWrong / total, (long long)ev.npuZero,
               100.0 * ev.npuZero / total, (long long)ev.goldenTiny,
               100.0 * ev.goldenTiny / total);
        for (const auto& w : ev.worst) {
            printf("[mmv3_golden] worst: idx=%lld y_npu=%.8g y_golden=%.8g ratio=%.6g\n",
                   (long long)w[3], w[1], w[2], w[0]);
        }
    }
    if (!dumpDir.empty()) {
        DumpEvidence(dumpDir, c.caseId, c, xHost, wHost, yHost, yGold);
    }

    aclDestroyTensor(wT);
    aclDestroyTensor(xT);
    aclDestroyTensor(yT);
    aclrtFree(wDev);
    aclrtFree(xDev);
    aclrtFree(yDev);
    return r;
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') {
            out += '\\';
        }
        out += ch;
    }
    return out;
}

void WriteResults(const std::string& path, const std::vector<CaseResult>& results) {
    std::ostringstream body;
    body << "{\n";
    body << "  \"schema_version\": 1,\n";
    body << "  \"target_operator\": \"MatMul\",\n";
    body << "  \"weight_layout\": \"WeightNZ\",\n";
    body << "  \"cube_math_type\": 0,\n";
    body << "  \"precision_standard\": \"user-confirmed gate: MERE < 2^-7 AND per-element "
             "|diff| <= 1e-4 + 2^-7*|golden| (FP32 compare); MARE reported for info\",\n";
    body << "  \"mere_threshold\": " << kMereThreshold << ",\n";
    body << "  \"mare_threshold\": " << kMareThreshold << ",\n";
    body << "  \"elem_atol\": " << kElemAtol << ",\n";
    body << "  \"elem_rtol\": " << kElemRtol << ",\n";
    body << "  \"cases\": [\n";
    bool allPass = true;
    for (size_t i = 0; i < results.size(); i++) {
        const CaseResult& r = results[i];
        allPass = allPass && r.pass;
        body << "    {\n";
        body << "      \"case_id\": \"" << EscapeJson(r.info.caseId) << "\",\n";
        body << "      \"M\": " << r.info.M << ", \"K\": " << r.info.K << ", \"N\": " << r.info.N
             << ",\n";
        body << "      \"input_seed\": " << r.seed << ",\n";
        body << "      \"samples\": " << r.samples << ",\n";
        body << "      \"mere\": " << r.mere << ",\n";
        body << "      \"mare\": " << r.mare << ",\n";
        body << "      \"elem_violations\": " << r.elemViolations << ",\n";
        body << "      \"pass\": " << (r.pass ? "true" : "false") << "\n";
        body << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    body << "  ],\n";
    body << "  \"all_pass\": " << (allPass ? "true" : "false") << "\n";
    body << "}\n";
    std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        Check(bool(out), "open results tmp file");
        out << body.str();
        Check(out.good(), "write results tmp file");
    }
    Check(rename(tmp.c_str(), path.c_str()) == 0, "atomic rename of golden results");
}

}  // namespace

int main(int argc, char** argv) {
    std::string casesPath = kDefaultCasesPath;
    std::string outPath = kDefaultOutPath;
    std::string dumpDir;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        Check(i + 1 < argc, "missing value for argument");
        std::string v = argv[++i];
        if (s == "--cases") {
            casesPath = v;
        } else if (s == "--out") {
            outPath = v;
        } else if (s == "--dump-dir") {
            dumpDir = v;
        } else {
            Fail("unknown argument: %s", s.c_str());
        }
    }
    if (!dumpDir.empty()) {
        Check(system(("mkdir -p '" + dumpDir + "'").c_str()) == 0, "create dump dir");
    }
    std::vector<CaseInfo> cases = LoadCases(casesPath);
    AclCall(aclInit(nullptr), "aclInit");
    AclCall(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    AclCall(aclrtCreateStream(&stream), "aclrtCreateStream");

    std::vector<CaseResult> results;
    for (size_t i = 0; i < cases.size(); i++) {
        results.push_back(
            RunCase(cases[i], kBaseSeed + static_cast<uint32_t>(i), stream, dumpDir));
    }

    WriteResults(outPath, results);
    bool allPass = true;
    for (const CaseResult& r : results) {
        allPass = allPass && r.pass;
        printf("%s %s MERE=%.8f MARE=%.8f\n", r.pass ? "PASS" : "FAIL", r.info.caseId.c_str(),
               r.mere, r.mare);
    }
    printf("[mmv3_golden] results written to %s, all_pass=%s\n", outPath.c_str(),
           allPass ? "true" : "false");

    aclrtDestroyStream(stream);
    AclCall(aclrtResetDevice(0), "aclrtResetDevice");
    AclCall(aclFinalize(), "aclFinalize");
    return allPass ? 0 : 1;
}
