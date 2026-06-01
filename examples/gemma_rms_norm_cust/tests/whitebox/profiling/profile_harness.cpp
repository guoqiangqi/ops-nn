/*
 * profile_harness — single-case repeated-launch driver for msprof.
 *
 * Each invocation runs ONE whitebox case n_launches times so that an
 * enclosing `msprof op` captures n_launches kernel tasks belonging to that
 * one case (idx 0 = warmup, discarded downstream; rest = measure).
 *
 * Usage:
 *   ./profile_harness <dtype> <x_shape_csv> <gamma_shape_csv> <eps> <n_launches>
 * e.g.
 *   ./profile_harness float16 1024,1024 1024 1e-6 6
 *
 * dtype ∈ {float32, float16, bfloat16}
 */

#include "acl/acl.h"
#include "aclnn_gemma_rms_norm_cust.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CHECK_ACL(x)                                                           \
    do {                                                                       \
        auto __ret = (x);                                                      \
        if (__ret != ACL_SUCCESS) {                                            \
            std::fprintf(stderr, "ACL error %d at %s:%d : %s\n",               \
                         (int)__ret, __FILE__, __LINE__, #x);                  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

aclDataType MapDtype(const std::string& n) {
    if (n == "float32" || n == "fp32") return ACL_FLOAT;
    if (n == "float16" || n == "fp16") return ACL_FLOAT16;
    if (n == "bfloat16" || n == "bf16") return ACL_BF16;
    std::fprintf(stderr, "Unknown dtype %s\n", n.c_str());
    std::exit(2);
}

size_t SizeofDtype(aclDataType dt) {
    switch (dt) {
        case ACL_FLOAT:   return 4;
        case ACL_FLOAT16: return 2;
        case ACL_BF16:    return 2;
        default:          return 0;
    }
}

std::vector<int64_t> ParseShape(const std::string& csv) {
    std::vector<int64_t> s;
    if (csv == "-" || csv.empty()) return s;  // scalar (rank 0)
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) s.push_back(std::strtoll(tok.c_str(), nullptr, 10));
    }
    return s;
}

int64_t Numel(const std::vector<int64_t>& s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return s.empty() ? 1 : n;
}

// fp32 -> fp16 bit conversion (round-to-nearest-even, simplified)
uint16_t F32ToF16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | (mant >> 13));
}
uint16_t F32ToBf16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    return (uint16_t)(x >> 16);
}

void FillRandom(std::vector<char>& buf, int64_t numel, aclDataType dt, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    if (dt == ACL_FLOAT) {
        auto* p = reinterpret_cast<float*>(buf.data());
        for (int64_t i = 0; i < numel; ++i) p[i] = nd(rng);
    } else if (dt == ACL_FLOAT16) {
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (int64_t i = 0; i < numel; ++i) p[i] = F32ToF16(nd(rng));
    } else {
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (int64_t i = 0; i < numel; ++i) p[i] = F32ToBf16(nd(rng));
    }
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dt,
                      void** dev_out, size_t* bytes_out) {
    int64_t numel = Numel(shape);
    if (!shape.empty() &&
        std::any_of(shape.begin(), shape.end(), [](int64_t d){ return d == 0; })) {
        numel = 0;
    }
    size_t bytes = (size_t)numel * SizeofDtype(dt);
    *bytes_out = bytes;
    void* dev = nullptr;
    if (bytes > 0 && aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        return nullptr;
    *dev_out = dev;
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = (int)shape.size() - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];
    return aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0,
                           ACL_FORMAT_ND, shape.data(), shape.size(), dev);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr,
            "usage: %s <dtype> <x_shape_csv> <gamma_shape_csv> <eps> <n_launches>\n",
            argv[0]);
        return 1;
    }
    std::string dtype_s = argv[1];
    auto x_shape = ParseShape(argv[2]);
    auto g_shape = ParseShape(argv[3]);
    double eps = std::strtod(argv[4], nullptr);
    int n_launches = std::atoi(argv[5]);

    aclDataType dt_xy = MapDtype(dtype_s);
    aclDataType dt_r  = ACL_FLOAT;

    std::vector<int64_t> r_shape;
    if (x_shape.size() >= g_shape.size()) {
        size_t n_prefix = x_shape.size() - g_shape.size();
        for (size_t i = 0; i < n_prefix; ++i) r_shape.push_back(x_shape[i]);
    }

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void *x_dev=nullptr, *g_dev=nullptr, *y_dev=nullptr, *r_dev=nullptr;
    size_t x_b=0, g_b=0, y_b=0, r_b=0;
    auto* x_t = MakeTensor(x_shape, dt_xy, &x_dev, &x_b);
    auto* g_t = MakeTensor(g_shape, dt_xy, &g_dev, &g_b);
    auto* y_t = MakeTensor(x_shape, dt_xy, &y_dev, &y_b);
    auto* r_t = MakeTensor(r_shape, dt_r,  &r_dev, &r_b);
    if (!x_t || !g_t || !y_t || !r_t) {
        std::fprintf(stderr, "tensor create failed\n");
        return 11;
    }

    if (x_b > 0) {
        std::vector<char> h(x_b);
        FillRandom(h, Numel(x_shape), dt_xy, 1234);
        CHECK_ACL(aclrtMemcpy(x_dev, x_b, h.data(), h.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    }
    if (g_b > 0) {
        std::vector<char> h(g_b);
        FillRandom(h, Numel(g_shape), dt_xy, 5678);
        CHECK_ACL(aclrtMemcpy(g_dev, g_b, h.data(), h.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    }
    if (y_b > 0) CHECK_ACL(aclrtMemset(y_dev, y_b, 0, y_b));
    if (r_b > 0) CHECK_ACL(aclrtMemset(r_dev, r_b, 0, r_b));

    for (int i = 0; i < n_launches; ++i) {
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        auto st = aclnnGemmaRmsNormCustGetWorkspaceSize(
            x_t, g_t, eps, y_t, r_t, &ws, &exec);
        if (st != ACL_SUCCESS) {
            std::fprintf(stderr, "GetWorkspaceSize failed st=%d\n", (int)st);
            return 12;
        }
        void* ws_dev = nullptr;
        if (ws > 0) CHECK_ACL(aclrtMalloc(&ws_dev, ws, ACL_MEM_MALLOC_HUGE_FIRST));
        st = aclnnGemmaRmsNormCust(ws_dev, ws, exec, stream);
        if (st != ACL_SUCCESS) {
            std::fprintf(stderr, "Execute failed st=%d\n", (int)st);
            return 13;
        }
        CHECK_ACL(aclrtSynchronizeStream(stream));
        if (ws_dev) aclrtFree(ws_dev);
    }

    std::fprintf(stdout, "OK dtype=%s x.numel=%lld launches=%d\n",
                 dtype_s.c_str(), (long long)Numel(x_shape), n_launches);

    aclDestroyTensor(x_t); aclDestroyTensor(g_t);
    aclDestroyTensor(y_t); aclDestroyTensor(r_t);
    if (x_dev) aclrtFree(x_dev); if (g_dev) aclrtFree(g_dev);
    if (y_dev) aclrtFree(y_dev); if (r_dev) aclrtFree(r_dev);
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return 0;
}
