/**
 * Comprehensive verification for situ_glu and situ_glu_grad.
 * Tests fp32/fp16/bf16 forward and backward with multiple parameter combinations.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include "acl/acl.h"
#include "aclnnop/aclnn_situ_glu.h"
#include "aclnnop/aclnn_situ_glu_backward.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

static int g_pass = 0;
static int g_fail = 0;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// ---- golden reference (float32) ----
static void golden_situ_glu(const float* x, int64_t n, int64_t h,
                            float beta, float linear_beta, bool activate_left,
                            float* y)
{
    for (int64_t i = 0; i < n; ++i) {
        const float* row = x + i * (2 * h);
        float* out = y + i * h;
        for (int64_t j = 0; j < h; ++j) {
            float gate = activate_left ? row[j] : row[h + j];
            float up = activate_left ? row[h + j] : row[j];
            float t = tanhf(gate / beta);
            float s = 1.0f / (1.0f + expf(-gate));
            float situ_a = beta * t * s;
            if (linear_beta > 0.0f) {
                up = linear_beta * tanhf(up / linear_beta);
            }
            out[j] = situ_a * up;
        }
    }
}

static void golden_situ_glu_grad(const float* gradY, const float* x, int64_t n, int64_t h,
                                 float beta, float linear_beta, bool activate_left,
                                 float* gradX)
{
    for (int64_t i = 0; i < n; ++i) {
        const float* xrow = x + i * (2 * h);
        const float* gyrow = gradY + i * h;
        float* gxrow = gradX + i * (2 * h);
        for (int64_t j = 0; j < h; ++j) {
            float gate = activate_left ? xrow[j] : xrow[h + j];
            float up = activate_left ? xrow[h + j] : xrow[j];
            float t = tanhf(gate / beta);
            float s = 1.0f / (1.0f + expf(-gate));
            float situ_a = beta * t * s;
            float up_prime = (linear_beta > 0.0f) ? linear_beta * tanhf(up / linear_beta) : up;
            float grad_situ_a = gyrow[j] * up_prime;
            float grad_up_prime = gyrow[j] * situ_a;
            float bracket = (1 - t * t) + beta * t * (1 - s);
            float grad_gate = grad_situ_a * s * bracket;
            float grad_up;
            if (linear_beta > 0.0f) {
                float t_u = tanhf(up / linear_beta);
                grad_up = grad_up_prime * (1 - t_u * t_u);
            } else {
                grad_up = grad_up_prime;
            }
            if (activate_left) {
                gxrow[j] = grad_gate;
                gxrow[h + j] = grad_up;
            } else {
                gxrow[h + j] = grad_gate;
                gxrow[j] = grad_up;
            }
        }
    }
}

// ---- helpers to create tensors and run ops ----
aclDataType getDtype(int type_idx) {
    switch (type_idx) {
        case 0: return ACL_FLOAT;
        case 1: return ACL_FLOAT16;
        case 2: return ACL_BF16;
        default: return ACL_FLOAT;
    }
}

size_t getElementSize(int type_idx) {
    switch (type_idx) {
        case 0: return sizeof(float);
        case 1: return 2;
        case 2: return 2;
        default: return sizeof(float);
    }
}

void floatToTyped(const std::vector<float>& src, void* dst, int type_idx, int64_t count) {
    if (type_idx == 0) {
        memcpy(dst, src.data(), count * sizeof(float));
    } else if (type_idx == 1) {
        // fp16
        auto* p = static_cast<uint16_t*>(dst);
        for (int64_t i = 0; i < count; ++i) {
            // simple float to fp16 via C float->half
            // use __fp16 intermediate
            __fp16 v = static_cast<__fp16>(src[i]);
            memcpy(&p[i], &v, 2);
        }
    } else {
        // bf16: truncate mantissa of float
        auto* p = static_cast<uint16_t*>(dst);
        for (int64_t i = 0; i < count; ++i) {
            uint32_t bits;
            memcpy(&bits, &src[i], 4);
            // round to nearest even for upper 16 bits
            uint16_t rounded = (bits >> 16) & 1;
            uint16_t bf16 = (bits >> 16) + rounded;
            p[i] = bf16;
        }
    }
}

void typedToFloat(const void* src, std::vector<float>& dst, int type_idx, int64_t count) {
    dst.resize(count);
    if (type_idx == 0) {
        memcpy(dst.data(), src, count * sizeof(float));
    } else if (type_idx == 1) {
        auto* p = static_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) {
            __fp16 v;
            memcpy(&v, &p[i], 2);
            dst[i] = static_cast<float>(v);
        }
    } else {
        auto* p = static_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) {
            uint32_t bits = static_cast<uint32_t>(p[i]) << 16;
            memcpy(&dst[i], &bits, 4);
        }
    }
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateAclTensorRaw(const void* hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclDataType dataType, aclTensor** tensor, size_t elemSize)
{
    auto count = GetShapeSize(shape);
    auto size = count * elemSize;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    if (hostData) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData, size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

bool compare(const std::vector<float>& got, const std::vector<float>& golden,
             float rtol, float atol, const std::string& tag)
{
    float maxDiff = 0;
    int32_t maxDiffIdx = -1;
    bool ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        float diff = fabsf(got[i] - golden[i]);
        if (diff > maxDiff) { maxDiff = diff; maxDiffIdx = (int32_t)i; }
        if (diff > atol + rtol * fabsf(golden[i])) {
            ok = false;
        }
    }
    if (ok) {
        printf("  [PASS] %s (max_diff=%.9e at idx=%d, got=%.9f golden=%.9f)\n",
               tag.c_str(), maxDiff, maxDiffIdx,
               maxDiffIdx >= 0 ? got[maxDiffIdx] : 0.0f,
               maxDiffIdx >= 0 ? golden[maxDiffIdx] : 0.0f);
        g_pass++;
    } else {
        printf("  [FAIL] %s (max_diff=%.9e, rtol=%.6f, atol=%.6f)\n", tag.c_str(), maxDiff, rtol, atol);
        printf("    got   : ");
        for (size_t i = 0; i < std::min(got.size(), (size_t)8); ++i) printf("%.4f ", got[i]);
        printf("\n    golden: ");
        for (size_t i = 0; i < std::min(golden.size(), (size_t)8); ++i) printf("%.4f ", golden[i]);
        printf("\n");
        g_fail++;
    }
    return ok;
}

void run_situ_glu(void* xDev, void* yDev, aclTensor* x, aclTensor* out,
                  int64_t dim, double beta, double linear_beta, bool activate_left,
                  aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSituGluGetWorkspaceSize(x, dim, beta, linear_beta, activate_left, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGluGetWorkspaceSize failed. ERROR: %d\n", ret); return);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnSituGlu(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGlu failed. ERROR: %d\n", ret); return);
    aclrtSynchronizeStream(stream);
    if (workspaceAddr) aclrtFree(workspaceAddr);
}

void run_situ_glu_grad(void* gyDev, void* xDev, void* gxDev, aclTensor* gy, aclTensor* x, aclTensor* gx,
                       int64_t dim, double beta, double linear_beta, bool activate_left,
                       aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSituGluBackwardGetWorkspaceSize(gy, x, dim, beta, linear_beta, activate_left, gx, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGluBackwardGetWorkspaceSize failed. ERROR: %d\n", ret); return);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnSituGluBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGluBackward failed. ERROR: %d\n", ret); return);
    aclrtSynchronizeStream(stream);
    if (workspaceAddr) aclrtFree(workspaceAddr);
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    const char* dtypeNames[] = {"fp32", "fp16", "bf16"};
    float rtols[] = {1e-5, 1e-3, 1e-2};
    float atols[] = {1e-5, 1e-2, 1e-1};

    struct Config { float beta; float linear_beta; bool activate_left; const char* desc; };
    Config configs[] = {
        {1.0, 0.0, true,  "default"},
        {0.5, 0.0, false, "activate_left=False, beta=0.5"},
        {1.0, 2.0, true,  "linear_beta=2.0"},
        {0.7, 1.5, false, "all params (beta=0.7, lb=1.5, left=False)"},
    };

    int64_t batch = 4;
    int64_t dim2H = 64;
    int64_t dimH = dim2H / 2;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::uniform_real_distribution<float> dist_grad(-0.5f, 0.5f);

    // pre-generate random data
    int64_t xCount = batch * dim2H;
    int64_t yCount = batch * dimH;
    std::vector<float> xHostFp32(xCount);
    std::vector<float> gradYHostFp32(yCount);
    for (int64_t i = 0; i < xCount; ++i) xHostFp32[i] = dist(rng);
    for (int64_t i = 0; i < yCount; ++i) gradYHostFp32[i] = dist_grad(rng);

    for (int dt = 0; dt < 3; ++dt) {
        size_t elemSize = getElementSize(dt);
        aclDataType aclDtype = getDtype(dt);
        float rtol = rtols[dt];
        float atol = atols[dt];

        // prepare typed input data
        std::vector<uint8_t> xTyped(xCount * elemSize);
        std::vector<uint8_t> gyTyped(yCount * elemSize);
        floatToTyped(xHostFp32, xTyped.data(), dt, xCount);
        floatToTyped(gradYHostFp32, gyTyped.data(), dt, yCount);

        for (int ci = 0; ci < 4; ++ci) {
            auto& cfg = configs[ci];
            printf("\n=== Forward: %s, %s ===\n", dtypeNames[dt], cfg.desc);

            std::vector<int64_t> xShape = {batch, dim2H};
            std::vector<int64_t> yShape = {batch, dimH};

            void* xDev = nullptr;
            void* yDev = nullptr;
            aclTensor* x = nullptr;
            aclTensor* out = nullptr;

            CreateAclTensorRaw(xTyped.data(), xShape, &xDev, aclDtype, &x, elemSize);
            // output: zeros
            std::vector<uint8_t> yInit(yCount * elemSize, 0);
            CreateAclTensorRaw(yInit.data(), yShape, &yDev, aclDtype, &out, elemSize);

            run_situ_glu(xDev, yDev, x, out, -1, cfg.beta, cfg.linear_beta, cfg.activate_left, stream);

            // read back
            std::vector<uint8_t> yOut(yCount * elemSize);
            aclrtMemcpy(yOut.data(), yCount * elemSize, yDev, yCount * elemSize, ACL_MEMCPY_DEVICE_TO_HOST);
            std::vector<float> got;
            typedToFloat(yOut.data(), got, dt, yCount);

            // golden
            std::vector<float> golden(yCount);
            golden_situ_glu(xHostFp32.data(), batch, dimH, cfg.beta, cfg.linear_beta, cfg.activate_left, golden.data());

            // adjust golden if bf16/fp16 (quantize golden to target precision)
            if (dt != 0) {
                std::vector<uint8_t> goldenTyped(yCount * elemSize);
                floatToTyped(golden, goldenTyped.data(), dt, yCount);
                typedToFloat(goldenTyped.data(), golden, dt, yCount);
            }

            compare(got, golden, rtol, atol, std::string("situ_glu fwd ") + dtypeNames[dt]);

            aclDestroyTensor(x);
            aclDestroyTensor(out);
            aclrtFree(xDev);
            aclrtFree(yDev);
        }

        for (int ci = 0; ci < 4; ++ci) {
            auto& cfg = configs[ci];
            printf("\n=== Backward: %s, %s ===\n", dtypeNames[dt], cfg.desc);

            std::vector<int64_t> xShape = {batch, dim2H};
            std::vector<int64_t> gxShape = {batch, dim2H};
            std::vector<int64_t> gyShape = {batch, dimH};

            void* gyDev = nullptr;
            void* xDev = nullptr;
            void* gxDev = nullptr;
            aclTensor* gy = nullptr;
            aclTensor* x = nullptr;
            aclTensor* gx = nullptr;

            CreateAclTensorRaw(gyTyped.data(), gyShape, &gyDev, aclDtype, &gy, elemSize);
            CreateAclTensorRaw(xTyped.data(), xShape, &xDev, aclDtype, &x, elemSize);
            std::vector<uint8_t> gxInit(xCount * elemSize, 0);
            CreateAclTensorRaw(gxInit.data(), gxShape, &gxDev, aclDtype, &gx, elemSize);

            run_situ_glu_grad(gyDev, xDev, gxDev, gy, x, gx, -1, cfg.beta, cfg.linear_beta, cfg.activate_left, stream);

            std::vector<uint8_t> gxOut(xCount * elemSize);
            aclrtMemcpy(gxOut.data(), xCount * elemSize, gxDev, xCount * elemSize, ACL_MEMCPY_DEVICE_TO_HOST);
            std::vector<float> got;
            typedToFloat(gxOut.data(), got, dt, xCount);

            std::vector<float> golden(xCount);
            golden_situ_glu_grad(gradYHostFp32.data(), xHostFp32.data(), batch, dimH,
                                 cfg.beta, cfg.linear_beta, cfg.activate_left, golden.data());

            if (dt != 0) {
                std::vector<uint8_t> goldenTyped(xCount * elemSize);
                floatToTyped(golden, goldenTyped.data(), dt, xCount);
                typedToFloat(goldenTyped.data(), golden, dt, xCount);
            }

            float gradRtol = std::max(rtol * 5, 1e-2f);
            float gradAtol = std::max(atol * 5, 1e-1f);
            compare(got, golden, gradRtol, gradAtol, std::string("situ_glu bwd ") + dtypeNames[dt]);

            aclDestroyTensor(gy);
            aclDestroyTensor(x);
            aclDestroyTensor(gx);
            aclrtFree(gyDev);
            aclrtFree(xDev);
            aclrtFree(gxDev);
        }
    }

    printf("\n==================================================\n");
    printf("Results: %d passed, %d failed\n", g_pass, g_fail);
    printf("==================================================\n");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return g_fail > 0 ? 1 : 0;
}
