// test_tbe_softmax_grad_perf.cpp
//
// 目标：使本 TBE 性能/精度测试 **严格对标** example:test_aclnn_softmax_grad.cpp 的 case_012
// 对齐点：
// 1) shape = [4096,1024], axis=1
// 2) 数据构造方式：gradOut 周期性，y 每行均匀分布(1/1024)
// 3) 先做一次精度校验（atol=5e-3, rtol=5e-3，判定逻辑与 example 一致：abs>atol 且 rel>rtol 才算失败）
// 4) CPU 性能：warmup=3, iters=10
// 5) TBE End-to-End：每次都走“创建device输入/输出 + H2D + op + sync + D2H + 释放”（对齐 example 的 RunSoftmaxBackwardOnceFloat）
// 6) TBE Device-only：预先建好 device tensor，只反复调用 op+sync（对齐 example 的 device-only 测法）

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstdint>

#include "acl/acl.h"
#include "acl/acl_op.h"
#include "acl/acl_op_compiler.h"

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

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

// ============== CPU 参考实现（对齐 example: SoftmaxBackwardHostRefFloat） ==============
// out = y * (gradOut - sum(gradOut * y, axis, keepdims=True))
void SoftmaxBackwardHostRefFloat(const std::vector<float> &gradOutput,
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
    if (axis < 0) axis += static_cast<int64_t>(rank);
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        LOG_PRINT("SoftmaxBackwardHostRefFloat: invalid dim %ld\n", dim);
        outRef.clear();
        return;
    }

    int64_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= shape[i];

    int64_t axisSize = shape[axis];

    int64_t inner = 1;
    for (int64_t i = axis + 1; i < static_cast<int64_t>(rank); ++i) inner *= shape[i];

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

// 对齐 example 的 diff 统计 + 判定逻辑：abs>atol 且 rel>rtol 才算失败
int CompareLikeExample(const std::vector<float> &ref,
                       const std::vector<float> &test,
                       float atol,
                       float rtol,
                       float &maxAbsDiff,
                       float &maxRelDiff)
{
    if (ref.size() != test.size()) {
        LOG_PRINT("CompareLikeExample: size mismatch ref=%zu test=%zu\n", ref.size(), test.size());
        return -1;
    }

    maxAbsDiff = 0.0f;
    maxRelDiff = 0.0f;

    for (size_t i = 0; i < ref.size(); ++i) {
        float a = ref[i];
        float b = test[i];
        float diff = std::fabs(b - a);
        if (diff > maxAbsDiff) maxAbsDiff = diff;

        float denom = std::fabs(a);
        if (denom > 0.0f) {
            float rel = diff / denom;
            if (rel > maxRelDiff) maxRelDiff = rel;
        }
    }

    LOG_PRINT("maxAbsDiff = %e, maxRelDiff = %e\n", maxAbsDiff, maxRelDiff);
    if (maxAbsDiff > atol && maxRelDiff > rtol) {
        LOG_PRINT("check FAILED: diff exceed tolerance (atol=%e, rtol=%e)\n", atol, rtol);
        return -1;
    }
    LOG_PRINT("check PASSED.\n");
    return 0;
}

// ============== 设备端 Tensor 封装（TBE/acl_op） ==============

struct DevTensor {
    aclTensorDesc *desc = nullptr;
    aclDataBuffer *buf  = nullptr;
    void *dev           = nullptr;
    size_t size         = 0;
};

int CreateDevTensor(const std::vector<int64_t> &shape,
                    const std::vector<float> &host,
                    DevTensor &out)
{
    int64_t elem = GetShapeSize(shape);
    out.size = static_cast<size_t>(elem) * sizeof(float);

    if (host.size() != static_cast<size_t>(elem)) {
        LOG_PRINT("CreateDevTensor: host size mismatch\n");
        return ACL_ERROR_INVALID_PARAM;
    }

    aclError ret = aclrtMalloc(&out.dev, out.size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed, ret=%d\n", ret);
        return ret;
    }

    ret = aclrtMemcpy(out.dev, out.size, host.data(), out.size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy H2D failed, ret=%d\n", ret);
        return ret;
    }

    out.desc = aclCreateTensorDesc(ACL_FLOAT, static_cast<int>(shape.size()), shape.data(), ACL_FORMAT_ND);
    if (out.desc == nullptr) {
        LOG_PRINT("aclCreateTensorDesc failed\n");
        return ACL_ERROR_BAD_ALLOC;
    }

    out.buf = aclCreateDataBuffer(out.dev, out.size);
    if (out.buf == nullptr) {
        LOG_PRINT("aclCreateDataBuffer failed\n");
        return ACL_ERROR_BAD_ALLOC;
    }
    return ACL_SUCCESS;
}

int CreateOutputDevTensor(const std::vector<int64_t> &shape, DevTensor &out)
{
    int64_t elem = GetShapeSize(shape);
    out.size = static_cast<size_t>(elem) * sizeof(float);

    aclError ret = aclrtMalloc(&out.dev, out.size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed (output), ret=%d\n", ret);
        return ret;
    }

    out.desc = aclCreateTensorDesc(ACL_FLOAT, static_cast<int>(shape.size()), shape.data(), ACL_FORMAT_ND);
    if (out.desc == nullptr) {
        LOG_PRINT("aclCreateTensorDesc failed (output)\n");
        return ACL_ERROR_BAD_ALLOC;
    }

    out.buf = aclCreateDataBuffer(out.dev, out.size);
    if (out.buf == nullptr) {
        LOG_PRINT("aclCreateDataBuffer failed (output)\n");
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
    t.size = 0;
}

// 只用已有 desc+buffer 调用一次 SoftmaxGrad（不做 malloc/memcpy）
int RunTbeSoftmaxGradInplace(const DevTensor &softmaxDev,
                             const DevTensor &gradSoftmaxDev,
                             DevTensor &gradXDev,
                             aclopAttr *attr,
                             aclrtStream stream)
{
    const char *opType = "SoftmaxGrad";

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

// 对齐 example 的 “RunSoftmaxBackwardOnceFloat”：
// 每次：创建 device tensor(H2D) + 创建 output + 执行 op + sync + D2H + 销毁
int RunTbeSoftmaxGradOnce(const std::vector<float> &softmaxHost,
                          const std::vector<float> &gradSoftmaxHost,
                          const std::vector<int64_t> &shape,
                          int64_t axis,
                          aclrtStream stream,
                          std::vector<float> &outHost,
                          aclopAttr *attr)
{
    int64_t elem = GetShapeSize(shape);
    if (static_cast<int64_t>(softmaxHost.size()) != elem ||
        static_cast<int64_t>(gradSoftmaxHost.size()) != elem) {
        LOG_PRINT("RunTbeSoftmaxGradOnce: host size mismatch\n");
        return -1;
    }

    DevTensor softmaxDev;
    DevTensor gradSoftmaxDev;
    DevTensor gradXDev;

    aclError ret = CreateDevTensor(shape, softmaxHost, softmaxDev);
    if (ret != ACL_SUCCESS) goto FINAL;

    ret = CreateDevTensor(shape, gradSoftmaxHost, gradSoftmaxDev);
    if (ret != ACL_SUCCESS) goto FINAL;

    ret = CreateOutputDevTensor(shape, gradXDev);
    if (ret != ACL_SUCCESS) goto FINAL;

    ret = RunTbeSoftmaxGradInplace(softmaxDev, gradSoftmaxDev, gradXDev, attr, stream);
    if (ret != ACL_SUCCESS) goto FINAL;

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) goto FINAL;

    outHost.assign(static_cast<size_t>(elem), 0.0f);
    ret = aclrtMemcpy(outHost.data(), gradXDev.size,
                      gradXDev.dev, gradXDev.size,
                      ACL_MEMCPY_DEVICE_TO_HOST);

FINAL:
    DestroyDevTensor(softmaxDev);
    DestroyDevTensor(gradSoftmaxDev);
    DestroyDevTensor(gradXDev);
    return (ret == ACL_SUCCESS) ? 0 : -1;
}

// ============== 主流程：严格对标 example case_012 ==============

int main()
{
    // 对齐 example：单 case，shape=[4096,1024], axis=1
    const std::vector<int64_t> shape = {4096, 1024};
    const int64_t axis = 1;

    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed, ret=%d\n", ret);
        return -1;
    }

    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed, ret=%d\n", ret);
        (void)aclFinalize();
        return -1;
    }

    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed, ret=%d\n", ret);
        (void)aclrtResetDevice(0);
        (void)aclFinalize();
        return -1;
    }

    LOG_PRINT("\n==== [SoftmaxGrad PERF - TBE] Case 0: shape=[%ld,%ld], axis=%ld ====\n",
              shape[0], shape[1], axis);

    const int64_t elemCnt = GetShapeSize(shape);

    // 对齐 example 数据构造：
    // gradOut[i] = ((i % 113) - 56) * 0.01
    // y 每行均匀分布：1/shape[1]
    std::vector<float> gradOut(static_cast<size_t>(elemCnt));
    std::vector<float> y(static_cast<size_t>(elemCnt));

    for (int64_t i = 0; i < elemCnt; ++i) {
        gradOut[static_cast<size_t>(i)] = static_cast<float>((i % 113) - 56) * 0.01f;
    }
    float val = 1.0f / static_cast<float>(shape[1]);
    for (int64_t i = 0; i < elemCnt; ++i) {
        y[static_cast<size_t>(i)] = val;
    }

    // 轴属性（对齐 example：axis=1）
    aclopAttr *attr = aclopCreateAttr();
    if (attr == nullptr) {
        LOG_PRINT("aclopCreateAttr failed\n");
        (void)aclrtDestroyStream(stream);
        (void)aclrtResetDevice(0);
        (void)aclFinalize();
        return -1;
    }
    ret = aclopSetAttrListInt(attr, "axes", 1, &axis);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclopSetAttrListInt failed, ret=%d\n", ret);
        aclopDestroyAttr(attr);
        (void)aclrtDestroyStream(stream);
        (void)aclrtResetDevice(0);
        (void)aclFinalize();
        return -1;
    }

    // 1) 精度先校验一遍（对齐 example：atol=5e-3, rtol=5e-3）
    {
        std::vector<float> outTbe;
        int ok = RunTbeSoftmaxGradOnce(y, gradOut, shape, axis, stream, outTbe, attr);
        if (ok != 0) {
            LOG_PRINT("case_012_like: TBE one-shot run failed.\n");
            aclopDestroyAttr(attr);
            (void)aclrtDestroyStream(stream);
            (void)aclrtResetDevice(0);
            (void)aclFinalize();
            return -1;
        }

        std::vector<float> outCpu;
        SoftmaxBackwardHostRefFloat(gradOut, y, shape, axis, outCpu);

        float maxAbs = 0.0f, maxRel = 0.0f;
        LOG_PRINT("[TBE] Accuracy check:\n");
        if (CompareLikeExample(outCpu, outTbe, 5e-3f, 5e-3f, maxAbs, maxRel) != 0) {
            LOG_PRINT("[TBE] Accuracy FAILED\n");
            aclopDestroyAttr(attr);
            (void)aclrtDestroyStream(stream);
            (void)aclrtResetDevice(0);
            (void)aclFinalize();
            return -1;
        }
        LOG_PRINT("[TBE] Accuracy PASSED\n");
    }

    // 2) CPU 性能（对齐 example：warmup=3, iters=10）
    {
        std::vector<float> outCpu(static_cast<size_t>(elemCnt), 0.0f);
        double cpuMs = BenchmarkMs([&]() {
            SoftmaxBackwardHostRefFloat(gradOut, y, shape, axis, outCpu);
        }, /*warmup*/3, /*iters*/10);
        LOG_PRINT("[CPU] SoftmaxBackward avg time: %.6f ms\n", cpuMs);

        // 3) TBE End-to-End（对齐 example：RunSoftmaxBackwardOnceFloat 的语义：每次都创建/释放 + H2D + op + D2H）
        std::vector<float> outE2E;
        double tbeE2EMs = BenchmarkMs([&]() {
            int ok = RunTbeSoftmaxGradOnce(y, gradOut, shape, axis, stream, outE2E, attr);
            if (ok != 0) {
                LOG_PRINT("TBE E2E run failed inside perf loop.\n");
            }
        }, /*warmup*/3, /*iters*/10);
        LOG_PRINT("[TBE] End-to-End (create+H2D+op+D2H+destroy) avg time: %.6f ms, speedup=%.4fx\n",
                  tbeE2EMs, cpuMs / tbeE2EMs);

        // 4) TBE Device-only（对齐 example：预建好 device tensor，只测 op+sync）
        DevTensor yDev;
        DevTensor gradDev;
        DevTensor outDev;

        ret = CreateDevTensor(shape, y, yDev);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("CreateDevTensor(y) failed, ret=%d\n", ret);
            goto CLEANUP_ALL;
        }
        ret = CreateDevTensor(shape, gradOut, gradDev);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("CreateDevTensor(gradOut) failed, ret=%d\n", ret);
            DestroyDevTensor(yDev);
            goto CLEANUP_ALL;
        }
        ret = CreateOutputDevTensor(shape, outDev);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("CreateOutputDevTensor(out) failed, ret=%d\n", ret);
            DestroyDevTensor(yDev);
            DestroyDevTensor(gradDev);
            goto CLEANUP_ALL;
        }

        // 先跑一次，尽量避免首次编译/初始化抖动（BenchmarkMs 自己也有 warmup）
        (void)RunTbeSoftmaxGradInplace(yDev, gradDev, outDev, attr, stream);
        (void)aclrtSynchronizeStream(stream);

        double tbeDevMs = BenchmarkMs([&]() {
            aclError r = RunTbeSoftmaxGradInplace(yDev, gradDev, outDev, attr, stream);
            if (r != ACL_SUCCESS) {
                LOG_PRINT("RunTbeSoftmaxGradInplace failed in device-only loop, ret=%d\n", r);
            }
            (void)aclrtSynchronizeStream(stream);
        }, /*warmup*/3, /*iters*/10);

        LOG_PRINT("[TBE] Device-only (op only) avg time: %.6f ms, speedup=%.4fx\n",
                  tbeDevMs, cpuMs / tbeDevMs);

        DestroyDevTensor(yDev);
        DestroyDevTensor(gradDev);
        DestroyDevTensor(outDev);
    }

CLEANUP_ALL:
    aclopDestroyAttr(attr);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    return 0;
}
