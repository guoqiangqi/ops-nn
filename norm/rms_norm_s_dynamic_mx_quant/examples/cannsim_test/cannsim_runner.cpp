/**
 * cannsim_runner: Read test_meta.txt + fp32 input bins, run operator, save output.
 *
 * Usage: ./cannsim_runner <case_dir>
 *
 * Reads from <case_dir>:
 *   test_meta.txt          — all parameters (including gamma_dtype)
 *   input_x_fp32.bin       — x in fp32
 *   input_gamma_fp32.bin   — gamma in fp32
 *   input_smooth_scale_fp32.bin  — smooth_scale in fp32 (if use_smooth_scale=1)
 *
 * Writes to <case_dir>:
 *   output_y.bin           — y output (fp8)
 *   output_mxscale.bin     — mxscale output (e8m0)
 *
 * IMPORTANT: Deletes old output files before running to prevent stale results.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <map>
#include "acl/acl.h"
#include "aclnn_rms_norm_s_dynamic_mx_quant.h"

#define CHECK_ACL(expr, msg) do { \
    auto _r = (expr); \
    if (_r != ACL_SUCCESS) { printf("[FAIL] %s: %d\n", msg, _r); return 1; } \
} while(0)

int64_t ShapeSize(const std::vector<int64_t>& s) {
    int64_t r = 1; for (auto d : s) r *= d; return r;
}

std::vector<int64_t> MakeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> st(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; i--)
        st[i] = shape[i + 1] * st[i + 1];
    return st;
}

aclTensor* MakeTensor(void* p, const std::vector<int64_t>& shape, aclDataType dtype) {
    auto st = MakeStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), dtype,
                           st.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), p);
}

std::map<std::string,std::string> ReadMeta(const std::string& path) {
    std::map<std::string,std::string> m;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (eq != std::string::npos)
            m[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return m;
}

std::vector<uint8_t> ReadFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read((char*)buf.data(), sz);
    return buf;
}

void WriteFile(const std::string& path, const void* data, size_t sz) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)data, sz);
}

void Fp32ToBf16(const float* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint32_t bits; memcpy(&bits, &src[i], 4);
        dst[i] = (uint16_t)(bits >> 16);
    }
}

void Fp32ToFp16(const float* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        float v = src[i];
        uint32_t bits; memcpy(&bits, &v, 4);
        uint32_t sign = (bits >> 31) & 1;
        int32_t exp = (int32_t)((bits >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = (bits >> 13) & 0x3FF;
        if (exp <= 0) { dst[i] = (uint16_t)(sign << 15); continue; }
        if (exp >= 31) { dst[i] = (uint16_t)((sign << 15) | (0x1F << 10)); continue; }
        dst[i] = (uint16_t)((sign << 15) | (exp << 10) | mant);
    }
}

void ConvertFp32ToHalf(const float* src, uint16_t* dst, int64_t n, const std::string& dtype) {
    if (dtype == "fp16") Fp32ToFp16(src, dst, n);
    else Fp32ToBf16(src, dst, n);
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("Usage: %s <case_dir>\n", argv[0]); return 1; }
    std::string caseDir = argv[1];

    // 1. Read test_meta.txt
    auto meta = ReadMeta(caseDir + "/test_meta.txt");
    if (meta.empty()) { printf("[FAIL] Cannot read %s/test_meta.txt\n", caseDir.c_str()); return 1; }

    int64_t rows = std::stoll(meta["rows"]);
    int64_t head_num = std::stoll(meta.count("head_num") ? meta["head_num"] : "0");
    int64_t head_dim = std::stoll(meta.count("head_dim") ? meta["head_dim"] : "0");
    int64_t cols = std::stoll(meta["cols"]);
    int64_t dst_type = std::stoll(meta["dst_type"]);
    int64_t scale_alg = std::stoll(meta.count("quant_alg") ? meta["quant_alg"] : "0");
    int use_smooth = std::stoi(meta.count("use_smooth_scale") ? meta["use_smooth_scale"] : "0");
    std::string input_dtype = meta.count("input_dtype") ? meta["input_dtype"] : "bf16";
    std::string gamma_dtype_str = meta.count("gamma_dtype") ? meta["gamma_dtype"] : input_dtype;

    // 2. Determine shapes and ACL dtypes
    std::vector<int64_t> xShape, yShape;
    int64_t gammaSize, smoothSize, quantRowLen;

    if (head_num > 0 && head_dim > 0) {
        xShape = {rows, head_num, head_dim};
        yShape = {rows, head_num, head_dim};
        gammaSize = head_dim;
        smoothSize = head_num * head_dim;
        quantRowLen = head_num * head_dim;
    } else {
        xShape = {rows, cols};
        yShape = {rows, cols};
        gammaSize = cols;
        smoothSize = cols;
        quantRowLen = cols;
    }
    int64_t nMxBlock = (quantRowLen + 31) / 32;
    // NEW mxscale contract: x.shape[:-2] + [ceil(nMxBlock/2), 2]
    int64_t nMxBlockHalf = (nMxBlock + 1) / 2;
    int64_t mxScaleBytesPerRow = nMxBlockHalf * 2;  // even-padded; odd block -> pad byte = 0
    std::vector<int64_t> gammaShape = {gammaSize};
    std::vector<int64_t> smoothShape = (head_num > 0)
        ? std::vector<int64_t>{head_num, head_dim}
        : std::vector<int64_t>{rows, cols};
    // mxscale rank = x.rank. For 3D x=[rows, head_num, head_dim] -> [rows, nMxBlockHalf, 2].
    // For 2D x=[rows, cols] -> [rows, nMxBlockHalf, 2] (still rank=3 per new contract:
    // shape[:-2] + [ceil(n/2), 2]; here shape[:-2] is empty for 2D 'quant on last dim',
    // but we keep rows as the outer batch to match ACL tensor expectations).
    std::vector<int64_t> mxShape = (head_num > 0)
        ? std::vector<int64_t>{rows, nMxBlockHalf, 2}
        : std::vector<int64_t>{rows, nMxBlockHalf, 2};

    int64_t xCount = ShapeSize(xShape);
    int64_t yCount = ShapeSize(yShape);
    int64_t mxCount = rows * mxScaleBytesPerRow;

    bool is_fp16 = (input_dtype == "fp16");
    aclDataType x_acl = is_fp16 ? ACL_FLOAT16 : ACL_BF16;

    // gamma dtype from test_meta.txt — no guessing
    aclDataType gamma_acl;
    bool gamma_is_fp32;
    if (gamma_dtype_str == "fp32") {
        gamma_acl = ACL_FLOAT;
        gamma_is_fp32 = true;
    } else if (gamma_dtype_str == "fp16") {
        gamma_acl = ACL_FLOAT16;
        gamma_is_fp32 = false;
    } else {
        gamma_acl = ACL_BF16;
        gamma_is_fp32 = false;
    }

    printf("Case: %s\n", caseDir.c_str());
    printf("  x=(%ld,%ld,%ld) %s, gamma=%s, dst=%ld, alg=%ld, smooth=%d\n",
           rows, head_num, head_dim, input_dtype.c_str(),
           gamma_dtype_str.c_str(), dst_type, scale_alg, use_smooth);

    // 3. Read fp32 inputs and convert
    auto x_fp32_raw = ReadFile(caseDir + "/input_x_fp32.bin");
    auto g_fp32_raw = ReadFile(caseDir + "/input_gamma_fp32.bin");
    if (x_fp32_raw.empty() || g_fp32_raw.empty()) {
        printf("[FAIL] Missing input files\n"); return 1;
    }

    const float* x_fp32 = (const float*)x_fp32_raw.data();
    const float* g_fp32 = (const float*)g_fp32_raw.data();

    // Convert x to target dtype
    std::vector<uint8_t> xHost(xCount * 2);
    ConvertFp32ToHalf(x_fp32, (uint16_t*)xHost.data(), xCount, input_dtype);

    // Convert gamma to target dtype
    std::vector<uint8_t> gammaHost;
    if (gamma_is_fp32) {
        gammaHost.resize(gammaSize * 4);
        memcpy(gammaHost.data(), g_fp32, gammaSize * 4);
    } else {
        gammaHost.resize(gammaSize * 2);
        ConvertFp32ToHalf(g_fp32, (uint16_t*)gammaHost.data(), gammaSize, gamma_dtype_str);
    }

    // Convert smooth_scale
    std::vector<uint8_t> smoothHost;
    if (use_smooth) {
        auto s_fp32_raw = ReadFile(caseDir + "/input_smooth_scale_fp32.bin");
        if (s_fp32_raw.empty()) { printf("[FAIL] Missing smooth_scale input\n"); return 1; }
        const float* s_fp32 = (const float*)s_fp32_raw.data();
        smoothHost.resize(smoothSize * 2);
        ConvertFp32ToHalf(s_fp32, (uint16_t*)smoothHost.data(), smoothSize, input_dtype);
    }

    // 4. Delete old output files (prevent stale results!)
    std::string yOutPath = caseDir + "/output_y.bin";
    std::string mxOutPath = caseDir + "/output_mxscale.bin";
    remove(yOutPath.c_str());
    remove(mxOutPath.c_str());

    // 5. ACL init + run operator
    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    void *xDev = nullptr, *gDev = nullptr, *sDev = nullptr, *yDev = nullptr, *mxDev = nullptr;
    std::vector<uint8_t> yHost(yCount, 0), mxHost(mxCount, 0);

    auto Alloc = [](void** p, size_t sz, const void* src) {
        aclrtMalloc(p, sz, ACL_MEM_MALLOC_HUGE_FIRST);
        return aclrtMemcpy(*p, sz, src, sz, ACL_MEMCPY_HOST_TO_DEVICE);
    };

    Alloc(&xDev, xHost.size(), xHost.data());
    Alloc(&gDev, gammaHost.size(), gammaHost.data());
    if (use_smooth) Alloc(&sDev, smoothHost.size(), smoothHost.data());
    Alloc(&yDev, yCount, yHost.data());
    Alloc(&mxDev, mxCount, mxHost.data());

    aclDataType y_acl = (dst_type == 36) ? ACL_FLOAT8_E4M3FN : ACL_FLOAT8_E5M2;

    auto xT = MakeTensor(xDev, xShape, x_acl);
    auto gT = MakeTensor(gDev, gammaShape, gamma_acl);
    aclTensor* sT = use_smooth ? MakeTensor(sDev, smoothShape, x_acl) : nullptr;
    auto yT = MakeTensor(yDev, yShape, y_acl);
    auto mxT = MakeTensor(mxDev, mxShape, ACL_FLOAT8_E8M0);

    double epsilon = 1e-6;
    char roundMode[] = "rint";

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;

    printf("  GetWorkspaceSize... ");
    auto ret = aclnnRmsNormSDynamicMxQuantGetWorkspaceSize(
        xT, gT, sT, epsilon, scale_alg, roundMode, dst_type, yT, mxT, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        printf("FAILED (%d)\n", ret);
        aclrtResetDevice(0); aclFinalize();
        return 1;
    }
    printf("OK (ws=%lu)\n", wsSize);

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    printf("  Execute... ");
    ret = aclnnRmsNormSDynamicMxQuant(ws, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        printf("FAILED (%d)\n", ret);
    } else {
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) printf("SyncFailed (%d)\n", ret);
        else printf("OK\n");
    }

    // 6. Copy outputs back + save
    aclrtMemcpy(yHost.data(), yCount, yDev, yCount, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(mxHost.data(), mxCount, mxDev, mxCount, ACL_MEMCPY_DEVICE_TO_HOST);

    int nz_y = 0, nz_mx = 0;
    for (int64_t i = 0; i < yCount; i++) if (yHost[i]) nz_y++;
    for (int64_t i = 0; i < mxCount; i++) if (mxHost[i]) nz_mx++;
    printf("  y: %d/%ld nonzero, mxscale: %d/%ld nonzero\n", nz_y, yCount, nz_mx, mxCount);

    WriteFile(yOutPath, yHost.data(), yCount);
    WriteFile(mxOutPath, mxHost.data(), mxCount);
    printf("  Saved: output_y.bin (%ld B), output_mxscale.bin (%ld B)\n", yCount, mxCount);

    if (nz_y == 0) printf("  [WARN] y is ALL ZEROS!\n");

    // Cleanup
    aclDestroyTensor(xT); aclDestroyTensor(gT);
    if (sT) aclDestroyTensor(sT);
    aclDestroyTensor(yT); aclDestroyTensor(mxT);
    aclrtFree(xDev); aclrtFree(gDev);
    if (sDev) aclrtFree(sDev);
    aclrtFree(yDev); aclrtFree(mxDev);
    if (ws) aclrtFree(ws);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0); aclFinalize();
    return (ret == ACL_SUCCESS) ? 0 : 1;
}
