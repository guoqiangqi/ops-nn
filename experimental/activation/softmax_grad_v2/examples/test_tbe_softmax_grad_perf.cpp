#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>

#include "acl/acl.h"
#include "acl/acl_op.h"
#include "acl/acl_op_compiler.h"

// ============== 通用工具 ==============

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

template<typename Fn>
double BenchmarkMs(Fn fn, int warmup = 3, int iters = 10)
{
    for (int i = 0; i < warmup; ++i) {
        fn();
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return ms / static_cast<double>(iters);
}

// ============== CPU 参考实现 ==============

// dx = softmax * (grad_softmax - sum(softmax * grad_softmax, axis, keepdims=True))
void SoftmaxGradV2Cpu(const std::vector<int64_t> &shape, int64_t axis,
                    const float *softmax, const float *grad_softmax,
                    float *grad_x)
{
    int64_t rank = static_cast<int64_t>(shape.size());
    if (rank == 0) return;
    if (axis < 0) axis += rank;

    int64_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) {
        outer *= shape[i];
    }

    int64_t dim = shape[axis];

    int64_t inner = 1;
    for (int64_t i = axis + 1; i < rank; ++i) {
        inner *= shape[i];
    }

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            double sum = 0.0;
            for (int64_t j = 0; j < dim; ++j) {
                int64_t idx = ((o * dim + j) * inner + in);
                double y  = static_cast<double>(softmax[idx]);
                double dy = static_cast<double>(grad_softmax[idx]);
                sum += y * dy;
            }
            for (int64_t j = 0; j < dim; ++j) {
                int64_t idx = ((o * dim + j) * inner + in);
                double y  = static_cast<double>(softmax[idx]);
                double dy = static_cast<double>(grad_softmax[idx]);
                double dx = (dy - sum) * y;
                grad_x[idx] = static_cast<float>(dx);
            }
        }
    }
}

std::pair<double,double> CompareTensor(const std::vector<float> &ref,
                                       const std::vector<float> &test,
                                       double atol = 1e-3,
                                       double rtol = 1e-3)
{
    if (ref.size() != test.size()) {
        std::cerr << "Size mismatch: ref=" << ref.size()
                  << ", test=" << test.size() << std::endl;
        return std::make_pair(1e9, 1e9);
    }
    double maxAbs = 0.0;
    double maxRel = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i];
        double b = test[i];
        double absDiff = std::fabs(a - b);
        double denom = std::max(std::fabs(a), 1e-6);
        double relDiff = absDiff / denom;
        if (absDiff > maxAbs) maxAbs = absDiff;
        if (relDiff > maxRel) maxRel = relDiff;
    }
    std::cout << "MaxAbsDiff = " << maxAbs
              << ", MaxRelDiff = " << maxRel
              << " (atol=" << atol << ", rtol=" << rtol << ")\n";
    return std::make_pair(maxAbs, maxRel);
}

// ============== 设备端 Tensor 封装 ==============

struct DevTensor {
    aclTensorDesc *desc;
    aclDataBuffer *buf;
    void *dev;
    size_t size;
    DevTensor() : desc(nullptr), buf(nullptr), dev(nullptr), size(0) {}
};

int CreateDevTensor(const std::vector<int64_t> &shape,
                    const std::vector<float> &host,
                    DevTensor &out)
{
    int64_t elem = GetShapeSize(shape);
    out.size = static_cast<size_t>(elem) * sizeof(float);

    if (host.size() != static_cast<size_t>(elem)) {
        std::cerr << "CreateDevTensor: host size mismatch\n";
        return ACL_ERROR_INVALID_PARAM;
    }

    aclError ret = aclrtMalloc(&out.dev, out.size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc failed, ret=" << ret << std::endl;
        return ret;
    }

    ret = aclrtMemcpy(out.dev, out.size, host.data(), out.size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMemcpy H2D failed, ret=" << ret << std::endl;
        return ret;
    }

    out.desc = aclCreateTensorDesc(ACL_FLOAT, shape.size(), shape.data(), ACL_FORMAT_ND);
    if (out.desc == nullptr) {
        std::cerr << "aclCreateTensorDesc failed" << std::endl;
        return ACL_ERROR_BAD_ALLOC;
    }

    out.buf = aclCreateDataBuffer(out.dev, out.size);
    if (out.buf == nullptr) {
        std::cerr << "aclCreateDataBuffer failed" << std::endl;
        return ACL_ERROR_BAD_ALLOC;
    }
    return ACL_SUCCESS;
}

int CreateOutputDevTensor(const std::vector<int64_t> &shape, DevTensor &out)
{
    int64_t elem = GetShapeSize(shape);
    out.size = static_cast<size_t>(elem) * sizeof(float);

    aclError ret = aclrtMalloc(&out.dev, out.size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc failed (output), ret=" << ret << std::endl;
        return ret;
    }

    out.desc = aclCreateTensorDesc(ACL_FLOAT, shape.size(), shape.data(), ACL_FORMAT_ND);
    if (out.desc == nullptr) {
        std::cerr << "aclCreateTensorDesc failed (output)" << std::endl;
        return ACL_ERROR_BAD_ALLOC;
    }

    out.buf = aclCreateDataBuffer(out.dev, out.size);
    if (out.buf == nullptr) {
        std::cerr << "aclCreateDataBuffer failed (output)" << std::endl;
        return ACL_ERROR_BAD_ALLOC;
    }
    return ACL_SUCCESS;
}

void DestroyDevTensor(DevTensor &t)
{
    if (t.buf != nullptr) {
        (void)aclDestroyDataBuffer(t.buf);
        t.buf = nullptr;
    }
    if (t.desc != nullptr) {
        (void)aclDestroyTensorDesc(t.desc);
        t.desc = nullptr;
    }
    if (t.dev != nullptr) {
        (void)aclrtFree(t.dev);
        t.dev = nullptr;
    }
}

// 只用已有 desc+buffer 调用一次 SoftmaxGradV2（不做 malloc/memcpy）
int RunTbeSoftmaxGradV2Inplace(const DevTensor &softmaxDev,
                             const DevTensor &gradSoftmaxDev,
                             DevTensor &gradXDev,
                             aclopAttr *attr,
                             aclrtStream stream)
{
    const char *opType = "SoftmaxGradV2";

    const aclTensorDesc *inputDesc[2] = { softmaxDev.desc, gradSoftmaxDev.desc };
    const aclDataBuffer *inputBuf[2]  = { softmaxDev.buf,  gradSoftmaxDev.buf  };

    aclTensorDesc *outputDesc[1] = { gradXDev.desc };
    aclDataBuffer *outputBuf[1]  = { gradXDev.buf  };

    aclError ret = aclopCompileAndExecute(
        opType,
        2, inputDesc, inputBuf,
        1, outputDesc, outputBuf,
        attr,
        ACL_ENGINE_SYS,
        ACL_COMPILE_SYS,
        /*opPath*/ nullptr,
        stream);
    return ret;
}

// ============== 主测试：精度 + 端到端 + device-only ==============

int main()
{
    // 几个典型大形状，可以按需要再加
    std::vector<std::pair<std::vector<int64_t>, int64_t>> cases;
    cases.push_back(std::make_pair(std::vector<int64_t>{4096, 1024}, 1));
    cases.push_back(std::make_pair(std::vector<int64_t>{1024, 1024, 64}, -1));
    cases.push_back(std::make_pair(std::vector<int64_t>{64, 128, 1024}, -1));

    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed, ret=" << ret << std::endl;
        return -1;
    }

    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed, ret=" << ret << std::endl;
        return -1;
    }

    aclrtContext ctx;
    ret = aclrtCreateContext(&ctx, 0);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateContext failed, ret=" << ret << std::endl;
        return -1;
    }

    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed, ret=" << ret << std::endl;
        return -1;
    }

    for (size_t idx = 0; idx < cases.size(); ++idx) {
        const std::vector<int64_t> &shape = cases[idx].first;
        int64_t axis = cases[idx].second;

        std::cout << "\n==== [SoftmaxGradV2 PERF] Case " << idx
                  << ": shape=[";
        for (size_t i = 0; i < shape.size(); ++i) {
            std::cout << shape[i] << (i + 1 < shape.size() ? "," : "");
        }
        std::cout << "], axis=" << axis << " ====\n";

        int64_t elem = GetShapeSize(shape);
        std::vector<float> softmax(elem);
        std::vector<float> gradSoftmax(elem);
        std::vector<float> gradCpu(elem);

        // 固定随机种子
        std::mt19937 gen1(123);
        std::uniform_real_distribution<float> distY(0.0f, 1.0f);
        for (int64_t i = 0; i < elem; ++i) {
            softmax[i] = distY(gen1);
        }

        std::mt19937 gen2(456);
        std::uniform_real_distribution<float> distG(-1.0f, 1.0f);
        for (int64_t i = 0; i < elem; ++i) {
            gradSoftmax[i] = distG(gen2);
        }

        // ---------- CPU baseline + warmup ----------
        double cpuMs = BenchmarkMs([&]() {
            SoftmaxGradV2Cpu(shape, axis,
                           softmax.data(), gradSoftmax.data(), gradCpu.data());
        }, /*warmup*/ 2, /*iters*/ 5);
        std::cout << "[CPU] SoftmaxGradV2 avg time: " << cpuMs << " ms\n";

        // ---------- 创建 device tensor & attr ----------
        DevTensor softmaxDev;
        DevTensor gradSoftmaxDev;
        DevTensor gradXDev;

        ret = CreateDevTensor(shape, softmax, softmaxDev);
        if (ret != ACL_SUCCESS) {
            std::cerr << "CreateDevTensor(softmax) failed, ret=" << ret << std::endl;
            continue;
        }
        ret = CreateDevTensor(shape, gradSoftmax, gradSoftmaxDev);
        if (ret != ACL_SUCCESS) {
            std::cerr << "CreateDevTensor(grad_softmax) failed, ret=" << ret << std::endl;
            DestroyDevTensor(softmaxDev);
            continue;
        }
        ret = CreateOutputDevTensor(shape, gradXDev);
        if (ret != ACL_SUCCESS) {
            std::cerr << "CreateOutputDevTensor failed, ret=" << ret << std::endl;
            DestroyDevTensor(softmaxDev);
            DestroyDevTensor(gradSoftmaxDev);
            continue;
        }

        aclopAttr *attr = aclopCreateAttr();
        if (attr == nullptr) {
            std::cerr << "aclopCreateAttr failed\n";
            DestroyDevTensor(softmaxDev);
            DestroyDevTensor(gradSoftmaxDev);
            DestroyDevTensor(gradXDev);
            continue;
        }
        ret = aclopSetAttrListInt(attr, "axes", 1, &axis);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclopSetAttrListInt failed, ret=" << ret << std::endl;
            aclopDestroyAttr(attr);
            DestroyDevTensor(softmaxDev);
            DestroyDevTensor(gradSoftmaxDev);
            DestroyDevTensor(gradXDev);
            continue;
        }

        // ---------- 精度检查（单次） ----------
        {
            ret = RunTbeSoftmaxGradV2Inplace(softmaxDev, gradSoftmaxDev, gradXDev, attr, stream);
            if (ret != ACL_SUCCESS) {
                std::cerr << "RunTbeSoftmaxGradV2Inplace failed, ret=" << ret << std::endl;
            } else {
                ret = aclrtSynchronizeStream(stream);
                if (ret != ACL_SUCCESS) {
                    std::cerr << "aclrtSynchronizeStream failed, ret=" << ret << std::endl;
                } else {
                    std::vector<float> gradTbe(elem);
                    ret = aclrtMemcpy(gradTbe.data(), gradXDev.size,
                                      gradXDev.dev, gradXDev.size,
                                      ACL_MEMCPY_DEVICE_TO_HOST);
                    if (ret != ACL_SUCCESS) {
                        std::cerr << "D2H memcpy failed, ret=" << ret << std::endl;
                    } else {
                        auto diff = CompareTensor(gradCpu, gradTbe, 1e-3, 1e-3);
                        if (diff.first > 1e-3 && diff.second > 1e-3) {
                            std::cerr << "[TBE] Accuracy FAILED for this case\n";
                        } else {
                            std::cout << "[TBE] Accuracy PASSED\n";
                        }
                    }
                }
            }
        }

        // ---------- 端到端性能 (含 H2D + 算子 + D2H) ----------
        double e2eMs = BenchmarkMs([&]() {
            // H2D：输入
            (void)aclrtMemcpy(softmaxDev.dev, softmaxDev.size,
                              softmax.data(), softmaxDev.size,
                              ACL_MEMCPY_HOST_TO_DEVICE);
            (void)aclrtMemcpy(gradSoftmaxDev.dev, gradSoftmaxDev.size,
                              gradSoftmax.data(), gradSoftmaxDev.size,
                              ACL_MEMCPY_HOST_TO_DEVICE);

            // 算子执行
            aclError retInner = RunTbeSoftmaxGradV2Inplace(softmaxDev, gradSoftmaxDev, gradXDev,
                                                         attr, stream);
            if (retInner != ACL_SUCCESS) {
                std::cerr << "RunTbeSoftmaxGradV2Inplace failed in e2e loop, ret=" << retInner << std::endl;
            }
            (void)aclrtSynchronizeStream(stream);

            // D2H：输出
            std::vector<float> tmp(elem);
            (void)aclrtMemcpy(tmp.data(), gradXDev.size,
                              gradXDev.dev, gradXDev.size,
                              ACL_MEMCPY_DEVICE_TO_HOST);
        }, /*warmup*/ 1, /*iters*/ 5);
        std::cout << "[TBE] End-to-End (H2D+op+D2H) avg time: " << e2eMs << " ms, speedup="
                  << (cpuMs / e2eMs) << "x\n";

        // ---------- device-only 性能 (只算子，不含 memcpy) ----------
        // 先把输入拷贝到 device 一次
        (void)aclrtMemcpy(softmaxDev.dev, softmaxDev.size,
                          softmax.data(), softmaxDev.size,
                          ACL_MEMCPY_HOST_TO_DEVICE);
        (void)aclrtMemcpy(gradSoftmaxDev.dev, gradSoftmaxDev.size,
                          gradSoftmax.data(), gradSoftmaxDev.size,
                          ACL_MEMCPY_HOST_TO_DEVICE);

        double devMs = BenchmarkMs([&]() {
            aclError retInner = RunTbeSoftmaxGradV2Inplace(softmaxDev, gradSoftmaxDev, gradXDev,
                                                         attr, stream);
            if (retInner != ACL_SUCCESS) {
                std::cerr << "RunTbeSoftmaxGradV2Inplace failed in device-only loop, ret=" << retInner << std::endl;
            }
            (void)aclrtSynchronizeStream(stream);
        }, /*warmup*/ 2, /*iters*/ 10);
        std::cout << "[TBE] Device-only (op only) avg time: " << devMs << " ms, speedup="
                  << (cpuMs / devMs) << "x\n";

        // ---------- 清理 ----------
        aclopDestroyAttr(attr);
        DestroyDevTensor(softmaxDev);
        DestroyDevTensor(gradSoftmaxDev);
        DestroyDevTensor(gradXDev);
    }

    (void)aclrtDestroyStream(stream);
    (void)aclrtDestroyContext(ctx);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    return 0;
}
