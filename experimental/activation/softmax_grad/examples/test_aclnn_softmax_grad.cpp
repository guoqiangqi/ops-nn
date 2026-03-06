/**
 * Auto-generated from case.json, based on test_aclnn_softmax_grad.cpp template.
 *
 * Differences vs the original ACL op-test JSON cases:
 * - case.json input/output file paths are NOT used.
 * - Inputs are generated deterministically (seeded RNG) from value_range.
 * - The "softmax" input is generated as a valid softmax output along the given axis.
 * - Reference output is computed on host (float32) and compared against NPU output.
 *
 * Running:
 *   ./test_aclnn_softmax_grad_from_case --list
 *   ./test_aclnn_softmax_grad_from_case --case Test_001
 *   ACLNN_TEST_MAX_BYTES_PER_TENSOR=268435456 ./test_aclnn_softmax_grad_from_case
 */

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_softmax_backward.h"

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

static inline int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto d : shape) {
        shapeSize *= d;
    }
    return shapeSize;
}

static inline int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

static inline void DeInit(int32_t deviceId, aclrtStream stream)
{
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

template <typename T>
static int CreateAclTensor(const std::vector<T> &hostData,
                           const std::vector<int64_t> &shape,
                           void **deviceAddr,
                           aclDataType dataType,
                           aclTensor **tensor)
{
    int64_t elemCnt = GetShapeSize(shape);
    size_t size = static_cast<size_t>(elemCnt) * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        return ret;
    }

    // contiguous tensor strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        return ACL_ERROR_BAD_ALLOC;
    }

    return ACL_SUCCESS;
}

static inline void DestroyTensorAndFree(aclTensor *&tensor, void *&deviceAddr)
{
    if (tensor != nullptr) {
        (void)aclDestroyTensor(tensor);
        tensor = nullptr;
    }
    if (deviceAddr != nullptr) {
        (void)aclrtFree(deviceAddr);
        deviceAddr = nullptr;
    }
}

static inline int RunSoftmaxBackward(aclTensor *gradOutput, aclTensor *output, int64_t dim,
                                     aclTensor *out, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim,
                                                    out, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftmaxBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            return ret;
        }
    }

    ret = aclnnSoftmaxBackward(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftmaxBackward failed. ERROR: %d\n", ret);
    }

    if (workspaceAddr != nullptr) {
        (void)aclrtFree(workspaceAddr);
    }
    return ret;
}

// -------------------- float16 / bfloat16 conversions (host-side) --------------------

static inline uint32_t FloatAsU32(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float U32AsFloat(uint32_t u)
{
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE-754 half conversion (round-to-nearest-even)
static inline uint16_t FloatToHalfRN(float f)
{
    uint32_t x = FloatAsU32(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mantissa = x & 0x007FFFFFu;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127;

    if (((x >> 23) & 0xFFu) == 0xFFu) {
        // Inf/NaN
        if (mantissa == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | 0x0200u);
    }

    if (exp > 15) {
        // overflow -> Inf
        return (uint16_t)(sign | 0x7C00u);
    }

    if (exp >= -14) {
        // normal
        uint32_t he = (uint32_t)(exp + 15);
        uint32_t hm = mantissa >> 13;
        uint32_t rem = mantissa & 0x1FFFu;
        // round to nearest even
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            hm++;
            if (hm == 0x400u) {
                hm = 0;
                he++;
                if (he >= 31) {
                    return (uint16_t)(sign | 0x7C00u);
                }
            }
        }
        return (uint16_t)(sign | (he << 10) | (hm & 0x3FFu));
    }

    // subnormal / underflow
    if (exp < -24) {
        return (uint16_t)sign; // signed zero
    }

    // exp in [-24, -15]
    uint32_t shift = (uint32_t)(-exp - 14);
    uint32_t mant = mantissa | 0x00800000u;
    uint32_t hm = mant >> (13 + shift);
    uint32_t rem_mask = (1u << (13 + shift)) - 1u;
    uint32_t rem = mant & rem_mask;
    uint32_t halfway = 1u << (12 + shift);
    if (rem > halfway || (rem == halfway && (hm & 1u))) {
        hm++;
    }
    return (uint16_t)(sign | (hm & 0x3FFu));
}

static inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) {
            return U32AsFloat(sign);
        }
        // subnormal
        exp = 1;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x3FFu;
        uint32_t fexp = (exp + (127 - 15)) << 23;
        uint32_t fmant = mant << 13;
        return U32AsFloat(sign | fexp | fmant);
    }

    if (exp == 31) {
        // Inf/NaN
        uint32_t fexp = 0xFFu << 23;
        uint32_t fmant = mant ? (mant << 13) : 0;
        return U32AsFloat(sign | fexp | fmant);
    }

    uint32_t fexp = (exp + (127 - 15)) << 23;
    uint32_t fmant = mant << 13;
    return U32AsFloat(sign | fexp | fmant);
}

// bfloat16: round-to-nearest-even from float
static inline uint16_t FloatToBf16RN(float f)
{
    uint32_t x = FloatAsU32(f);
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    x += rounding_bias;
    return (uint16_t)(x >> 16);
}

static inline float Bf16ToFloat(uint16_t b)
{
    uint32_t x = ((uint32_t)b) << 16;
    return U32AsFloat(x);
}

static inline float QuantizeRefToDtype(float x, aclDataType dtype)
{
    // Quantize float reference to the output dtype, then dequantize back to float for comparison.
    // This avoids penalizing unavoidable output quantization (e.g., FP16 1-ULP differences).
    if (dtype == aclDataType::ACL_FLOAT16) {
        return HalfToFloat(FloatToHalfRN(x));
    }
    if (dtype == aclDataType::ACL_BF16) {
        return Bf16ToFloat(FloatToBf16RN(x));
    }
    return x; // ACL_FLOAT
}


// -------------------- Host reference: softmax backward (float) --------------------

static void SoftmaxBackwardHostRefFloat(const std::vector<float> &gradOutput,
                                       const std::vector<float> &output,
                                       const std::vector<int64_t> &shape,
                                       int64_t dim,
                                       std::vector<float> &outRef)
{
    size_t rank = shape.size();
    if (rank == 0) {
        outRef.clear();
        return;
    }

    int64_t axis = dim;
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        LOG_PRINT("SoftmaxBackwardHostRefFloat: invalid dim %ld\n", dim);
        outRef.clear();
        return;
    }

    int64_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) {
        outer *= shape[i];
    }
    int64_t axisSize = shape[axis];
    int64_t inner = 1;
    for (int64_t i = axis + 1; i < static_cast<int64_t>(rank); ++i) {
        inner *= shape[i];
    }

    int64_t total = GetShapeSize(shape);
    if (static_cast<int64_t>(gradOutput.size()) != total ||
        static_cast<int64_t>(output.size()) != total) {
        LOG_PRINT("SoftmaxBackwardHostRefFloat: input size mismatch.\n");
        outRef.clear();
        return;
    }

    outRef.assign(total, 0.0f);

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            float sum = 0.0f;
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                sum += gradOutput[idx] * output[idx];
            }
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                outRef[idx] = output[idx] * (gradOutput[idx] - sum);
            }
        }
    }
}

// -------------------- Input generation helpers --------------------

static void FillUniform(std::vector<float> &v, float low, float high, std::mt19937 &rng)
{
    std::uniform_real_distribution<float> dist(low, high);
    for (auto &x : v) {
        x = dist(rng);
    }
}

// Compute softmax(output) along dim, in-place from logits.
static void SoftmaxHostFloat(const std::vector<float> &logits,
                             const std::vector<int64_t> &shape,
                             int64_t dim,
                             std::vector<float> &out)
{
    out.assign(logits.size(), 0.0f);
    size_t rank = shape.size();
    if (rank == 0) {
        return;
    }

    int64_t axis = dim;
    if (axis < 0) axis += (int64_t)rank;
    if (axis < 0 || axis >= (int64_t)rank) {
        return;
    }

    int64_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= shape[i];
    int64_t axisSize = shape[axis];
    int64_t inner = 1;
    for (int64_t i = axis + 1; i < (int64_t)rank; ++i) inner *= shape[i];

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            float maxv = -std::numeric_limits<float>::infinity();
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                maxv = std::max(maxv, logits[idx]);
            }
            double sum = 0.0;
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                double e = std::exp((double)(logits[idx] - maxv));
                sum += e;
            }
            double inv = (sum == 0.0) ? 0.0 : (1.0 / sum);
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                out[idx] = (float)(std::exp((double)(logits[idx] - maxv)) * inv);
            }
        }
    }
}

// -------------------- Case runner --------------------

struct CaseSpec {
    const char *name;
    aclDataType dtype;
    std::vector<int64_t> shape;
    int64_t dim;
    float gradLow;
    float gradHigh;
    float atol;
    float rtol;
};

static size_t SizeOfAclType(aclDataType t)
{
    switch (t) {
        case aclDataType::ACL_FLOAT: return 4;
        case aclDataType::ACL_FLOAT16: return 2;
        case aclDataType::ACL_BF16: return 2;
        default: return 0;
    }
}

static uint64_t ReadEnvU64(const char *key, uint64_t defv)
{
    const char *s = std::getenv(key);
    if (!s || !*s) return defv;
    char *end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s) return defv;
    return (uint64_t)v;
}

static bool ShouldRunCase(const std::string &filter, const char *name)
{
    if (filter.empty()) return true;
    return filter == name;
}

static int RunOneCase(const CaseSpec &cs, aclrtStream stream, uint64_t maxBytesPerTensor, uint64_t maxElems)
{
    LOG_PRINT("=== %s START (dtype=%d, dim=%ld, rank=%zu) ===\n",
              cs.name, (int)cs.dtype, cs.dim, cs.shape.size());

    if (cs.dtype != aclDataType::ACL_FLOAT && cs.dtype != aclDataType::ACL_FLOAT16 && cs.dtype != aclDataType::ACL_BF16) {
        LOG_PRINT("[%s] SKIP: unsupported dtype=%d\n", cs.name, (int)cs.dtype);
        return ACL_SUCCESS;
    }

    int64_t elemCnt = GetShapeSize(cs.shape);
    if (elemCnt <= 0) {
        LOG_PRINT("[%s] SKIP: invalid elemCnt=%ld\n", cs.name, elemCnt);
        return ACL_SUCCESS;
    }

    if (maxElems > 0 && (uint64_t)elemCnt > maxElems) {
        LOG_PRINT("[%s] SKIP: elemCnt=%ld exceeds maxElems=%llu\n",
                  cs.name, elemCnt, (unsigned long long)maxElems);
        return ACL_SUCCESS;
    }

    size_t bytesPerElem = SizeOfAclType(cs.dtype);
    size_t bytesPerTensor = (size_t)elemCnt * bytesPerElem;
    if (maxBytesPerTensor > 0 && bytesPerTensor > (size_t)maxBytesPerTensor) {
        LOG_PRINT("[%s] SKIP: bytesPerTensor=%zu exceeds maxBytesPerTensor=%llu\n",
                  cs.name, bytesPerTensor, (unsigned long long)maxBytesPerTensor);
        return ACL_SUCCESS;
    }

    // Host float inputs for reference
    std::vector<float> gradHost((size_t)elemCnt);
    std::vector<float> logits((size_t)elemCnt);
    std::vector<float> softmaxHost;

    // deterministic seed per case
    uint32_t seed = 2166136261u;
    for (const char *p = cs.name; *p; ++p) {
        seed ^= (uint32_t)(unsigned char)(*p);
        seed *= 16777619u;
    }
    std::mt19937 rng(seed);

    FillUniform(gradHost, cs.gradLow, cs.gradHigh, rng);
    FillUniform(logits, -5.0f, 5.0f, rng);
    SoftmaxHostFloat(logits, cs.shape, cs.dim, softmaxHost);
    logits.clear();
    logits.shrink_to_fit();

    // Prepare device inputs by dtype
    int ret = ACL_SUCCESS;
    void *gradDev = nullptr;
    void *yDev = nullptr;
    void *outDev = nullptr;
    aclTensor *gradTensor = nullptr;
    aclTensor *yTensor = nullptr;
    aclTensor *outTensor = nullptr;

    if (cs.dtype == aclDataType::ACL_FLOAT) {
        std::vector<float> outHost((size_t)elemCnt, 0.0f);

        std::vector<float> ref;
        SoftmaxBackwardHostRefFloat(gradHost, softmaxHost, cs.shape, cs.dim, ref);
        if (ref.empty()) {
            LOG_PRINT("[%s] host reference failed.\n", cs.name);
            ret = -1;
            goto FINAL;
        }

        ret = CreateAclTensor(gradHost, cs.shape, &gradDev, cs.dtype, &gradTensor);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = CreateAclTensor(softmaxHost, cs.shape, &yDev, cs.dtype, &yTensor);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = CreateAclTensor(outHost, cs.shape, &outDev, cs.dtype, &outTensor);
        if (ret != ACL_SUCCESS) goto FINAL;

        ret = RunSoftmaxBackward(gradTensor, yTensor, cs.dim, outTensor, stream);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) goto FINAL;

        ret = aclrtMemcpy(outHost.data(), outHost.size() * sizeof(float),
                          outDev, (size_t)elemCnt * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) goto FINAL;

        // Compare
        float maxAbs = 0.0f;
        float maxRel = 0.0f;
        for (size_t i = 0; i < outHost.size(); ++i) {
            float r = ref[i];
            float v = outHost[i];
            float d = std::fabs(v - r);
            maxAbs = std::max(maxAbs, d);
            float denom = std::fabs(r);
            if (denom > 0.0f) {
                maxRel = std::max(maxRel, d / denom);
            }
        }
        LOG_PRINT("[%s] maxAbsDiff=%e, maxRelDiff=%e (atol=%e, rtol=%e)\n",
                  cs.name, maxAbs, maxRel, cs.atol, cs.rtol);
        if (maxAbs > cs.atol && maxRel > cs.rtol) {
            LOG_PRINT("[%s] FAILED\n", cs.name);
            ret = -1;
        } else {
            LOG_PRINT("[%s] PASSED\n", cs.name);
            ret = ACL_SUCCESS;
        }
    } else if (cs.dtype == aclDataType::ACL_FLOAT16) {
        std::vector<uint16_t> gradHalf((size_t)elemCnt);
        std::vector<uint16_t> yHalf((size_t)elemCnt);
        std::vector<uint16_t> outHalf((size_t)elemCnt, 0);
        std::vector<float> gradQ((size_t)elemCnt);
        std::vector<float> softmaxQ((size_t)elemCnt);

        for (int64_t i = 0; i < elemCnt; ++i) {
            gradHalf[(size_t)i] = FloatToHalfRN(gradHost[(size_t)i]);
            yHalf[(size_t)i] = FloatToHalfRN(softmaxHost[(size_t)i]);
            gradQ[(size_t)i] = HalfToFloat(gradHalf[(size_t)i]);
            softmaxQ[(size_t)i] = HalfToFloat(yHalf[(size_t)i]);
        }

        std::vector<float> ref;
        SoftmaxBackwardHostRefFloat(gradQ, softmaxQ, cs.shape, cs.dim, ref);
        if (ref.empty()) {
            LOG_PRINT("[%s] host reference failed.\n", cs.name);
            ret = -1;
            goto FINAL;
        }

        ret = CreateAclTensor(gradHalf, cs.shape, &gradDev, cs.dtype, &gradTensor);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = CreateAclTensor(yHalf, cs.shape, &yDev, cs.dtype, &yTensor);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = CreateAclTensor(outHalf, cs.shape, &outDev, cs.dtype, &outTensor);
        if (ret != ACL_SUCCESS) goto FINAL;

        ret = RunSoftmaxBackward(gradTensor, yTensor, cs.dim, outTensor, stream);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) goto FINAL;

        ret = aclrtMemcpy(outHalf.data(), outHalf.size() * sizeof(uint16_t),
                          outDev, (size_t)elemCnt * sizeof(uint16_t),
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) goto FINAL;

        // Compare (convert out to float)
        float maxAbs = 0.0f;
        float maxRel = 0.0f;
        for (size_t i = 0; i < (size_t)elemCnt; ++i) {
            float r = QuantizeRefToDtype(ref[i], cs.dtype);
            float v = HalfToFloat(outHalf[i]);
            float d = std::fabs(v - r);
            maxAbs = std::max(maxAbs, d);
            float denom = std::fabs(r);
            if (denom > 0.0f) {
                maxRel = std::max(maxRel, d / denom);
            }
        }
        LOG_PRINT("[%s] maxAbsDiff=%e, maxRelDiff=%e (atol=%e, rtol=%e)\n",
                  cs.name, maxAbs, maxRel, cs.atol, cs.rtol);
        if (maxAbs > cs.atol && maxRel > cs.rtol) {
            LOG_PRINT("[%s] FAILED\n", cs.name);
            ret = -1;
        } else {
            LOG_PRINT("[%s] PASSED\n", cs.name);
            ret = ACL_SUCCESS;
        }
    } else {
        // BF16
        std::vector<uint16_t> gradBf((size_t)elemCnt);
        std::vector<uint16_t> yBf((size_t)elemCnt);
        std::vector<uint16_t> outBf((size_t)elemCnt, 0);
        std::vector<float> gradQ((size_t)elemCnt);
        std::vector<float> softmaxQ((size_t)elemCnt);

        for (int64_t i = 0; i < elemCnt; ++i) {
            gradBf[(size_t)i] = FloatToBf16RN(gradHost[(size_t)i]);
            yBf[(size_t)i] = FloatToBf16RN(softmaxHost[(size_t)i]);
            gradQ[(size_t)i] = Bf16ToFloat(gradBf[(size_t)i]);
            softmaxQ[(size_t)i] = Bf16ToFloat(yBf[(size_t)i]);
        }

        std::vector<float> ref;
        SoftmaxBackwardHostRefFloat(gradQ, softmaxQ, cs.shape, cs.dim, ref);
        if (ref.empty()) {
            LOG_PRINT("[%s] host reference failed.\n", cs.name);
            ret = -1;
            goto FINAL;
        }

        ret = CreateAclTensor(gradBf, cs.shape, &gradDev, cs.dtype, &gradTensor);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = CreateAclTensor(yBf, cs.shape, &yDev, cs.dtype, &yTensor);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = CreateAclTensor(outBf, cs.shape, &outDev, cs.dtype, &outTensor);
        if (ret != ACL_SUCCESS) goto FINAL;

        ret = RunSoftmaxBackward(gradTensor, yTensor, cs.dim, outTensor, stream);
        if (ret != ACL_SUCCESS) goto FINAL;
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) goto FINAL;

        ret = aclrtMemcpy(outBf.data(), outBf.size() * sizeof(uint16_t),
                          outDev, (size_t)elemCnt * sizeof(uint16_t),
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) goto FINAL;

        float maxAbs = 0.0f;
        float maxRel = 0.0f;
        for (size_t i = 0; i < (size_t)elemCnt; ++i) {
            float r = QuantizeRefToDtype(ref[i], cs.dtype);
            float v = Bf16ToFloat(outBf[i]);
            float d = std::fabs(v - r);
            maxAbs = std::max(maxAbs, d);
            float denom = std::fabs(r);
            if (denom > 0.0f) {
                maxRel = std::max(maxRel, d / denom);
            }
        }
        LOG_PRINT("[%s] maxAbsDiff=%e, maxRelDiff=%e (atol=%e, rtol=%e)\n",
                  cs.name, maxAbs, maxRel, cs.atol, cs.rtol);
        if (maxAbs > cs.atol && maxRel > cs.rtol) {
            LOG_PRINT("[%s] FAILED\n", cs.name);
            ret = -1;
        } else {
            LOG_PRINT("[%s] PASSED\n", cs.name);
            ret = ACL_SUCCESS;
        }
    }

FINAL:
    DestroyTensorAndFree(gradTensor, gradDev);
    DestroyTensorAndFree(yTensor, yDev);
    DestroyTensorAndFree(outTensor, outDev);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== %s DONE ===\n\n", cs.name);
        return ACL_SUCCESS;
    }

    LOG_PRINT("=== %s FAILED ===\n\n", cs.name);
    return -1;
}

static const std::vector<CaseSpec> &GetCases()
{
    static std::vector<CaseSpec> cases = {
    {"Test_001", aclDataType::ACL_FLOAT16, std::vector<int64_t>{24, 85, 42}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_002", aclDataType::ACL_FLOAT, std::vector<int64_t>{25, 19, 29, 6}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_003", aclDataType::ACL_BF16, std::vector<int64_t>{8, 27, 13, 9, 111, 26}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_004", aclDataType::ACL_FLOAT16, std::vector<int64_t>{76}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_005", aclDataType::ACL_FLOAT, std::vector<int64_t>{17, 9, 11, 11, 67}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_006", aclDataType::ACL_BF16, std::vector<int64_t>{89, 49}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_007", aclDataType::ACL_FLOAT16, std::vector<int64_t>{109}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_008", aclDataType::ACL_FLOAT, std::vector<int64_t>{3, 5, 2, 4, 2, 2}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_009", aclDataType::ACL_BF16, std::vector<int64_t>{7, 89, 38}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_010", aclDataType::ACL_FLOAT16, std::vector<int64_t>{17, 19, 16, 20, 8, 46}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_011", aclDataType::ACL_FLOAT, std::vector<int64_t>{29, 9, 70, 66}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_012", aclDataType::ACL_BF16, std::vector<int64_t>{8516, 2265}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_013", aclDataType::ACL_FLOAT16, std::vector<int64_t>{15, 110, 97}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_014", aclDataType::ACL_FLOAT, std::vector<int64_t>{82, 107}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_015", aclDataType::ACL_BF16, std::vector<int64_t>{106, 86}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_016", aclDataType::ACL_FLOAT16, std::vector<int64_t>{27, 12, 67, 29}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_017", aclDataType::ACL_FLOAT, std::vector<int64_t>{76}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_018", aclDataType::ACL_BF16, std::vector<int64_t>{11, 19, 9, 13, 5, 3, 114, 2}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_019", aclDataType::ACL_FLOAT16, std::vector<int64_t>{3, 4, 2, 4, 2}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_020", aclDataType::ACL_FLOAT, std::vector<int64_t>{4, 2, 2, 4, 2}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_021", aclDataType::ACL_BF16, std::vector<int64_t>{17, 5, 118, 82}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_022", aclDataType::ACL_FLOAT16, std::vector<int64_t>{95}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_023", aclDataType::ACL_FLOAT, std::vector<int64_t>{67, 66}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_024", aclDataType::ACL_BF16, std::vector<int64_t>{11, 87, 118}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_025", aclDataType::ACL_FLOAT16, std::vector<int64_t>{14, 22, 25, 18, 4}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_026", aclDataType::ACL_FLOAT, std::vector<int64_t>{19, 7, 11, 26, 25, 14, 40}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_027", aclDataType::ACL_BF16, std::vector<int64_t>{10, 109, 63}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_028", aclDataType::ACL_FLOAT16, std::vector<int64_t>{6, 24, 9, 3, 12, 4, 75, 13}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_029", aclDataType::ACL_FLOAT, std::vector<int64_t>{37, 53}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_030", aclDataType::ACL_BF16, std::vector<int64_t>{79, 52}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_031", aclDataType::ACL_FLOAT16, std::vector<int64_t>{2, 4, 3, 3, 4}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_032", aclDataType::ACL_FLOAT, std::vector<int64_t>{95, 77}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_033", aclDataType::ACL_BF16, std::vector<int64_t>{24, 57, 121}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_034", aclDataType::ACL_FLOAT16, std::vector<int64_t>{50}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_035", aclDataType::ACL_FLOAT, std::vector<int64_t>{112, 116}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_036", aclDataType::ACL_BF16, std::vector<int64_t>{8249}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_037", aclDataType::ACL_FLOAT16, std::vector<int64_t>{51, 46}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_038", aclDataType::ACL_FLOAT, std::vector<int64_t>{22, 95, 50}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_039", aclDataType::ACL_BF16, std::vector<int64_t>{125}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_040", aclDataType::ACL_FLOAT16, std::vector<int64_t>{107, 51}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_041", aclDataType::ACL_FLOAT, std::vector<int64_t>{75, 106}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_042", aclDataType::ACL_BF16, std::vector<int64_t>{18}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_043", aclDataType::ACL_FLOAT16, std::vector<int64_t>{9, 19, 25, 29, 21, 105}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_044", aclDataType::ACL_FLOAT, std::vector<int64_t>{2882, 8363}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_045", aclDataType::ACL_BF16, std::vector<int64_t>{54, 550, 2654}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_046", aclDataType::ACL_FLOAT16, std::vector<int64_t>{6, 20, 561, 582}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_047", aclDataType::ACL_FLOAT, std::vector<int64_t>{15, 12, 103}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    {"Test_048", aclDataType::ACL_BF16, std::vector<int64_t>{2, 3, 3, 3, 3, 4}, 0, -100.0f, 100.0f, 0.02f, 0.02f},
    {"Test_049", aclDataType::ACL_FLOAT16, std::vector<int64_t>{1039, 8933}, 0, -100.0f, 100.0f, 0.01f, 0.01f},
    {"Test_050", aclDataType::ACL_FLOAT, std::vector<int64_t>{21, 95, 15}, 0, -100.0f, 100.0f, 0.0001f, 0.0001f},
    };
    return cases;
}

static void PrintUsage(const char *prog)
{
    LOG_PRINT("Usage: %s [--list] [--case <case_name>] [--max-bytes <N>] [--max-elems <N>]\n", prog);
    LOG_PRINT("Env: ACLNN_TEST_MAX_BYTES_PER_TENSOR=<N> (default 268435456)\n");
    LOG_PRINT("Env: ACLNN_TEST_MAX_ELEMS=<N> (default 20000000)\n");
}

int main(int argc, char **argv)
{
    std::string filter;
    uint64_t maxBytes = ReadEnvU64("ACLNN_TEST_MAX_BYTES_PER_TENSOR", 268435456ull);
    uint64_t maxElems = ReadEnvU64("ACLNN_TEST_MAX_ELEMS", 1000000000ull);
    bool listOnly = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (std::strcmp(argv[i], "--max-bytes") == 0 && i + 1 < argc) {
            maxBytes = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--max-elems") == 0 && i + 1 < argc) {
            maxElems = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--list") == 0) {
            listOnly = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            PrintUsage(argv[0]);
            return 0;
        } else {
            PrintUsage(argv[0]);
            return -1;
        }
    }

    const auto &cases = GetCases();
    if (listOnly) {
        for (const auto &c : cases) {
            LOG_PRINT("%s\n", c.name);
        }
        return 0;
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    int ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    bool allPassed = true;
    for (const auto &c : cases) {
        if (!ShouldRunCase(filter, c.name)) {
            continue;
        }
        if (RunOneCase(c, stream, maxBytes, maxElems) != ACL_SUCCESS) {
            allPassed = false;
        }
    }

    DeInit(deviceId, stream);

    if (!allPassed) {
        LOG_PRINT("Some cases FAILED in test_aclnn_softmax_grad_from_case.\n");
        return -1;
    }

    LOG_PRINT("All selected cases PASSED in test_aclnn_softmax_grad_from_case.\n");
    return 0;
}
