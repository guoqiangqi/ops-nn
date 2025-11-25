/**
 * TBE LogSoftmaxV2 算子：精度 & 性能测试
 * - 通过 aclopCompileAndExecute("LogSoftmaxV2") 调用 TBE 实现
 * - 使用 CPU 参考 logsoftmax 做结果对比
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cassert>
#include <chrono>
#include <cstdint>

#include "acl/acl.h"
#include "acl/acl_op.h"
#include "acl/acl_op_compiler.h"

// ====================== 通用工具：shape & CPU 参考实现 ======================

struct ShapeInfo {
    std::vector<int64_t> dims;
    int64_t outerSize;
    int64_t axisSize;
    int64_t innerSize;
    int32_t axis;    // 已经转成非负
};

static ShapeInfo MakeShapeInfo(const std::vector<int64_t> &shape, int64_t dim)
{
    ShapeInfo info;
    info.dims = shape;

    int32_t rank = static_cast<int32_t>(shape.size());
    int32_t axis = static_cast<int32_t>(dim);
    if (axis < 0) {
        axis += rank;
    }
    assert(axis >= 0 && axis < rank);
    info.axis = axis;

    int64_t outer = 1;
    for (int i = 0; i < axis; ++i) {
        outer *= shape[i];
    }
    int64_t axisSize = shape[axis];
    int64_t inner = 1;
    for (int i = axis + 1; i < rank; ++i) {
        inner *= shape[i];
    }
    info.outerSize = outer;
    info.axisSize  = axisSize;
    info.innerSize = inner;
    return info;
}

// CPU 参考 logsoftmax：输入/输出都是 float32
static void CpuLogSoftmax(const std::vector<float> &x,
                          std::vector<float> &y,
                          const ShapeInfo &info)
{
    const int64_t outerSize = info.outerSize;
    const int64_t axisSize  = info.axisSize;
    const int64_t innerSize = info.innerSize;

    const int64_t totalSize = outerSize * axisSize * innerSize;
    assert(static_cast<int64_t>(x.size()) == totalSize);
    y.resize(totalSize);

    const int64_t totalLines = outerSize * innerSize;

    for (int64_t line = 0; line < totalLines; ++line) {
        int64_t outerIdx = line / innerSize;
        int64_t innerIdx = line % innerSize;

        int64_t baseOffset = outerIdx * axisSize * innerSize + innerIdx;

        // 1) max
        float maxVal = -1e30f;
        for (int64_t i = 0; i < axisSize; ++i) {
            int64_t idx = baseOffset + i * innerSize;
            float v = x[idx];
            if (v > maxVal) maxVal = v;
        }

        // 2) sum(exp(x - max))
        float sumVal = 0.f;
        for (int64_t i = 0; i < axisSize; ++i) {
            int64_t idx = baseOffset + i * innerSize;
            float t = x[idx] - maxVal;
            sumVal += std::exp(t);
        }
        if (sumVal <= 0.f) sumVal = 1.f;
        float logS = std::log(sumVal);

        // 3) y = x - max - logS
        for (int64_t i = 0; i < axisSize; ++i) {
            int64_t idx = baseOffset + i * innerSize;
            y[idx] = x[idx] - maxVal - logS;
        }
    }
}

// 计算 max |a - b|
static float MaxAbsDiff(const std::vector<float> &a,
                        const std::vector<float> &b)
{
    assert(a.size() == b.size());
    float maxDiff = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > maxDiff) maxDiff = d;
    }
    return maxDiff;
}

// 计算某个 shape 的总元素数
static int64_t Numel(const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// ====================== TBE / aclop 封装 ======================

struct DeviceTensorTBE {
    aclTensorDesc *desc = nullptr;
    aclDataBuffer *buffer = nullptr;
    void *devData = nullptr;
    size_t byteSize = 0;
};

// 用 float32 构造一个连续 ND TensorDesc + DataBuffer（数据在 Device 上）
static DeviceTensorTBE CreateDeviceTensorF32(const std::vector<int64_t> &shape,
                                             const std::vector<float> *hostData, // 输入传指针，输出传 nullptr
                                             bool isInput)
{
    DeviceTensorTBE dt;

    int64_t numel = Numel(shape);
    dt.byteSize = static_cast<size_t>(numel * sizeof(float));

    // 1. 申请 device 内存
    aclError ret = aclrtMalloc(&dt.devData, dt.byteSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtMalloc failed, ret=" << ret << std::endl;
        std::exit(1);
    }

    // 2. 如果是输入，拷贝 Host → Device；如果是输出，清零一下
    if (isInput && hostData != nullptr) {
        ret = aclrtMemcpy(dt.devData, dt.byteSize,
                          hostData->data(), dt.byteSize,
                          ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclrtMemcpy H2D failed, ret=" << ret << std::endl;
            std::exit(1);
        }
    } else {
        ret = aclrtMemset(dt.devData, dt.byteSize, 0, dt.byteSize);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclrtMemset failed, ret=" << ret << std::endl;
            std::exit(1);
        }
    }

    // 3. 创建 TensorDesc（ND，连续）
    dt.desc = aclCreateTensorDesc(ACL_FLOAT,
                                  static_cast<int>(shape.size()),
                                  shape.data(),
                                  ACL_FORMAT_ND);
    if (dt.desc == nullptr) {
        std::cerr << "aclCreateTensorDesc failed." << std::endl;
        std::exit(1);
    }

    // 4. 创建 DataBuffer
    dt.buffer = aclCreateDataBuffer(dt.devData, dt.byteSize);
    if (dt.buffer == nullptr) {
        std::cerr << "aclCreateDataBuffer failed." << std::endl;
        std::exit(1);
    }

    return dt;
}

// 从 device 拷数据回 host
static void CopyDeviceToHostF32(const DeviceTensorTBE &dt,
                                std::vector<float> &hostData)
{
    hostData.resize(dt.byteSize / sizeof(float));
    aclError ret = aclrtMemcpy(hostData.data(), dt.byteSize,
                               dt.devData, dt.byteSize,
                               ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtMemcpy D2H failed, ret=" << ret << std::endl;
        std::exit(1);
    }
}

// 释放 TBE DeviceTensor
static void DestroyDeviceTensor(DeviceTensorTBE &dt)
{
    if (dt.buffer != nullptr) {
        (void)aclDestroyDataBuffer(dt.buffer);
        dt.buffer = nullptr;
    }
    if (dt.desc != nullptr) {
        (void)aclDestroyTensorDesc(dt.desc);
        dt.desc = nullptr;
    }
    if (dt.devData != nullptr) {
        (void)aclrtFree(dt.devData);
        dt.devData = nullptr;
    }
    dt.byteSize = 0;
}

// ====================== 单个用例：调用 TBE LogSoftmaxV2 ======================

struct LogSoftmaxCase {
    std::string name;
    std::vector<int64_t> shape;
    int64_t dim;
};

static bool RunOneCaseTBE(const LogSoftmaxCase &cfg,
                          aclrtStream stream,
                          int repeat = 50,
                          float atol = 1e-4f)
{
    std::cout << "==== [TBE] Case: " << cfg.name
              << ", shape=";
    for (auto d : cfg.shape) std::cout << d << " ";
    std::cout << ", dim=" << cfg.dim << " ====" << std::endl;

    // 1. 生成 Host 输入数据
    int64_t numel = Numel(cfg.shape);
    std::vector<float> xHost(numel);
    for (int64_t i = 0; i < numel; ++i) {
        xHost[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.f
                 + std::cos(static_cast<float>(i) * 0.07f) * 0.5f;
    }

    // 2. 创建 device 输入/输出
    DeviceTensorTBE xDev = CreateDeviceTensorF32(cfg.shape, &xHost, /*isInput=*/true);
    DeviceTensorTBE yDev = CreateDeviceTensorF32(cfg.shape, nullptr, /*isInput=*/false);

    // 3. 构造属性：axes（listInt）
    std::vector<int64_t> axes = { cfg.dim };  // dim 允许为负，TBE 内部自己做归一化
    aclopAttr *attr = aclopCreateAttr();
    if (attr == nullptr) {
        std::cerr << "aclopCreateAttr failed." << std::endl;
        DestroyDeviceTensor(xDev);
        DestroyDeviceTensor(yDev);
        return false;
    }

    aclError ret = aclopSetAttrListInt(attr, "axes",
                                       static_cast<int>(axes.size()),
                                       axes.data());
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclopSetAttrListInt failed, ret=" << ret << std::endl;
        aclopDestroyAttr(attr);
        DestroyDeviceTensor(xDev);
        DestroyDeviceTensor(yDev);
        return false;
    }

    const aclTensorDesc *inputDescs[1] = { xDev.desc };
    const aclDataBuffer *inputBuffers[1] = { xDev.buffer };
    const aclTensorDesc *outputDescs[1] = { yDev.desc };
    aclDataBuffer *outputBuffers[1] = { yDev.buffer };

    // 4. 多次执行，统一性能基准：
    const int warmup = 5;  // 预热次数（不计时）

    // 4.1 warmup（只跑不计时，避免首轮 cache / 上电抖动）
    for (int i = 0; i < warmup; ++i) {
        ret = aclopCompileAndExecute(
            "LogSoftmaxV2",
            /*numInputs=*/1, inputDescs, inputBuffers,
            /*numOutputs=*/1, outputDescs, outputBuffers,
            attr,
            ACL_ENGINE_SYS,
            ACL_COMPILE_SYS,
            /*opPath=*/nullptr,
            stream);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclopCompileAndExecute (warmup) failed, ret=" << ret << std::endl;
            aclopDestroyAttr(attr);
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }

        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclrtSynchronizeStream (warmup) failed, ret=" << ret << std::endl;
            aclopDestroyAttr(attr);
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }
    }

    // 4.2 正式计时：repeat 次
    double totalMs = 0.0;
    for (int i = 0; i < repeat; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();

        ret = aclopCompileAndExecute(
            "LogSoftmaxV2",
            /*numInputs=*/1, inputDescs, inputBuffers,
            /*numOutputs=*/1, outputDescs, outputBuffers,
            attr,
            ACL_ENGINE_SYS,
            ACL_COMPILE_SYS,
            /*opPath=*/nullptr,
            stream);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclopCompileAndExecute failed, ret=" << ret << std::endl;
            aclopDestroyAttr(attr);
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }

        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclrtSynchronizeStream failed, ret=" << ret << std::endl;
            aclopDestroyAttr(attr);
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        totalMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double avgMs = totalMs / static_cast<double>(repeat);
    std::cout << "  [TBE] avg time over " << repeat
              << " runs = " << avgMs << " ms" << std::endl;

    // 5. 拷回 Host，做 CPU 参考对比
    std::vector<float> yHost;
    CopyDeviceToHostF32(yDev, yHost);

    ShapeInfo info = MakeShapeInfo(cfg.shape, cfg.dim);
    std::vector<float> yRef;
    CpuLogSoftmax(xHost, yRef, info);

    float maxDiff = MaxAbsDiff(yHost, yRef);
    std::cout << "  max |y_tbe - y_ref| = " << maxDiff << std::endl;

    bool pass = maxDiff <= atol;
    std::cout << "  ==> " << (pass ? "PASS" : "FAIL") << std::endl;

    // 6. 资源清理
    (void)aclopDestroyAttr(attr);
    DestroyDeviceTensor(xDev);
    DestroyDeviceTensor(yDev);

    return pass;
}

// ====================== main：汇总多组用例 ======================

int main()
{
    // 1. 初始化 ACL 运行时
    aclError ret = aclInit(nullptr);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclInit failed, ret=" << ret << std::endl;
        return 1;
    }

    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtSetDevice failed, ret=" << ret << std::endl;
        (void)aclFinalize();
        return 1;
    }

    aclrtContext context;
    ret = aclrtCreateContext(&context, deviceId);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtCreateContext failed, ret=" << ret << std::endl;
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }

    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtCreateStream failed, ret=" << ret << std::endl;
        (void)aclrtDestroyContext(context);
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }

    // 2. 构造一组测试用例（和 ACLNN/AscendC 一致）
    std::vector<LogSoftmaxCase> cases = {
        {"1D_dim0",     {5},                 0},
        {"2D_dim0",     {2, 3},              0},
        {"2D_dim1",     {2, 3},              1},
        {"3D_dim0",     {2, 3, 4},           0},
        {"3D_dim1",     {2, 3, 4},           1},
        {"3D_dim2",     {2, 3, 4},           2},
        {"3D_dim-1",    {2, 3, 4},          -1},
        {"4D_dim1",     {2, 3, 4, 5},        1},
        {"4D_dim-2",    {2, 3, 4, 5},       -2},
        {"5D_dim3",     {1, 2, 3, 4, 5},     3},
        {"5D_dim-1",    {1, 2, 3, 4, 5},    -1},
    };

    const int repeat = 50;  // 统一性能基准
    bool allPass = true;
    for (const auto &c : cases) {
        bool ok = RunOneCaseTBE(c, stream, /*repeat=*/repeat, /*atol=*/1e-4f);
        if (!ok) {
            allPass = false;
        }
    }

    std::cout << "===============================" << std::endl;
    std::cout << "[TBE] All cases " << (allPass ? "PASS" : "FAIL") << std::endl;

    // 3. 清理资源
    (void)aclrtDestroyStream(stream);
    (void)aclrtDestroyContext(context);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return allPass ? 0 : 1;
}
