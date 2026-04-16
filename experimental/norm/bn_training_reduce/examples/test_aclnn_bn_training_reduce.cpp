#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_batch_norm_reduce.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor, aclFormat format)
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
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void compute_ground_truth(const std::vector<float>& x, std::vector<float>& sum, std::vector<float>& squareSum, int C, aclFormat format, const std::vector<int64_t>& shape) {
    for (int c = 0; c < C; ++c) {
        sum[c] = 0;
        squareSum[c] = 0;
    }
    int64_t total = GetShapeSize(shape);
    if (format == aclFormat::ACL_FORMAT_NCHW) {
        int64_t N = shape[0], H = shape[2], W = shape[3];
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < C; ++c) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = x[((n * C + c) * H + h) * W + w];
                        sum[c] += val;
                        squareSum[c] += val * val;
                    }
                }
            }
        }
    } else if (format == aclFormat::ACL_FORMAT_NHWC) {
        int64_t N = shape[0], H = shape[1], W = shape[2];
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    for (int c = 0; c < C; ++c) {
                        float val = x[((n * H + h) * W + w) * C + c];
                        sum[c] += val;
                        squareSum[c] += val * val;
                    }
                }
            }
        }
    } else if (format == aclFormat::ACL_FORMAT_NCDHW) {
        int64_t N = shape[0], D = shape[2], H = shape[3], W = shape[4];
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < C; ++c) {
                for (int d = 0; d < D; ++d) {
                    for (int h = 0; h < H; ++h) {
                        for (int w = 0; w < W; ++w) {
                            float val = x[(((n * C + c) * D + d) * H + h) * W + w];
                            sum[c] += val;
                            squareSum[c] += val * val;
                        }
                    }
                }
            }
        }
    } else if (format == aclFormat::ACL_FORMAT_NC1HWC0) {
        int64_t N = shape[0], C1 = shape[1], H = shape[2], W = shape[3], C0 = shape[4];
        for (int n = 0; n < N; ++n) {
            for (int c1 = 0; c1 < C1; ++c1) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        for (int c0 = 0; c0 < C0; ++c0) {
                            float val = x[((((n * C1 + c1) * H + h) * W + w) * C0 + c0)];
                            int c = c1 * C0 + c0;
                            if (c < C) {
                                sum[c] += val;
                                squareSum[c] += val * val;
                            }
                        }
                    }
                }
            }
        }
    } else if (format == aclFormat::ACL_FORMAT_NDC1HWC0) {
        int64_t N = shape[0], D = shape[1], C1 = shape[2], H = shape[3], W = shape[4], C0 = shape[5];
        for (int n = 0; n < N; ++n) {
            for (int d = 0; d < D; ++d) {
                for (int c1 = 0; c1 < C1; ++c1) {
                    for (int h = 0; h < H; ++h) {
                        for (int w = 0; w < W; ++w) {
                            for (int c0 = 0; c0 < C0; ++c0) {
                                float val = x[(((((n * D + d) * C1 + c1) * H + h) * W + w) * C0 + c0)];
                                int c = c1 * C0 + c0;
                                if (c < C) {
                                    sum[c] += val;
                                    squareSum[c] += val * val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

int bench_format(aclFormat format, std::vector<int64_t> xShape, int C, aclrtStream stream) {
    printf("Starting format %d\n", format); fflush(stdout);aclFormat format, std::vector<int64_t> xShape, int C, aclrtStream stream) {
    void* xDeviceAddr = nullptr;
    void* sumDeviceAddr = nullptr;
    void* squareSumDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* sum = nullptr;
    aclTensor* squareSum = nullptr;

    std::vector<int64_t> sumShape = {C};
    std::vector<int64_t> squareSumShape = {C};

    int total_elements = GetShapeSize(xShape);
    std::vector<float> xHostData(total_elements);
    for (int i = 0; i < total_elements; ++i) {
        xHostData[i] = (i % 100) * 0.01f;
    }
    std::vector<float> sumHostData(C, 0);
    std::vector<float> squareSumHostData(C, 0);

    auto ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x, format);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumHostData, sumShape, &sumDeviceAddr, aclDataType::ACL_FLOAT, &sum, aclFormat::ACL_FORMAT_ND);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(squareSumHostData, squareSumShape, &squareSumDeviceAddr, aclDataType::ACL_FLOAT, &squareSum, aclFormat::ACL_FORMAT_ND);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnBatchNormReduceGetWorkspaceSize(x, sum, squareSum, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret;);
    }

    // Warmup
    ret = aclnnBatchNormReduce(workspaceAddr, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    auto start_time = std::chrono::high_resolution_clock::now();
    int runs = 10;
    for (int i = 0; i < runs; ++i) {
        ret = aclnnBatchNormReduce(workspaceAddr, workspaceSize, executor, stream);
    }
    aclrtSynchronizeStream(stream);
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();

    std::vector<float> resultSum(C, 0);
    std::vector<float> resultSquareSum(C, 0);
    aclrtMemcpy(resultSum.data(), C * sizeof(float), sumDeviceAddr, C * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(resultSquareSum.data(), C * sizeof(float), squareSumDeviceAddr, C * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<float> refSum(C, 0);
    std::vector<float> refSquareSum(C, 0);
    compute_ground_truth(xHostData, refSum, refSquareSum, C, format, xShape);

    float max_err_sum = 0;
    float max_err_sq = 0;
    for (int c = 0; c < C; ++c) {
        max_err_sum = std::max(max_err_sum, std::abs(refSum[c] - resultSum[c]));
        max_err_sq = std::max(max_err_sq, std::abs(refSquareSum[c] - resultSquareSum[c]));
    }

    LOG_PRINT("Format %d - Avg Time: %.2f us - MaxErrSum: %f, MaxErrSq: %f\n", format, (float)duration / runs, max_err_sum, max_err_sq);

    aclDestroyTensor(x);
    aclDestroyTensor(sum);
    aclDestroyTensor(squareSum);
    aclrtFree(xDeviceAddr);
    aclrtFree(sumDeviceAddr);
    aclrtFree(squareSumDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return 0;
}

int main(int argc, char* argv[]) {
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, return ret);

    int N = 2, C = 32, H = 64, W = 64, D = 2;

    LOG_PRINT("--- BN Reduce Benchmark & Precision Check ---\n");
    // NCHW (Format 0)
    bench_format(aclFormat::ACL_FORMAT_NCHW, {N, C, H, W}, C, stream);
    // NHWC (Format 1)
    bench_format(aclFormat::ACL_FORMAT_NHWC, {N, H, W, C}, C, stream);
    // NCDHW (Format 30)
    bench_format(aclFormat::ACL_FORMAT_NCDHW, {N, C, D, H, W}, C, stream);
    // NC1HWC0 (Format 3)
    bench_format(aclFormat::ACL_FORMAT_NC1HWC0, {N, C/16, H, W, 16}, C, stream);
    // NDC1HWC0 (Format 32)
    bench_format(aclFormat::ACL_FORMAT_NDC1HWC0, {N, D, C/16, H, W, 16}, C, stream);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
