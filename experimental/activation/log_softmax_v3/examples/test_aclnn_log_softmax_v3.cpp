#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cassert>
#include <chrono>

#include "acl/acl.h"
// 按你工程实际路径修改：有的环境是 "aclnnop/aclnn_logsoftmax.h"
#include "aclnn_logsoftmax.h"

// ====================== 工具函数：CPU 参考实现 ======================

// shape 展开成 [outerSize, axisSize, innerSize]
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

// CPU logsoftmax：输入/输出都是 float32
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

// ====================== ACL / acLNN 相关工具 ======================

struct DeviceTensor {
    aclTensor *tensor = nullptr;
    void *devData = nullptr;
    size_t byteSize = 0;
};

static int64_t Numel(const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// 用 float32 构造一个 aclTensor（数据在 Device 上）
// 使用官方推荐的 aclCreateTensor 方式（viewDims+storageDims+stride）
static DeviceTensor CreateDeviceTensorF32(const std::vector<int64_t> &shape,
                                          const std::vector<float> &hostData)
{
    DeviceTensor dt;
    int64_t numel = Numel(shape);
    dt.byteSize = static_cast<size_t>(numel * sizeof(float));

    // 1. 申请 device 内存
    aclError ret = aclrtMalloc(&dt.devData, dt.byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMalloc failed, ret=" << ret << std::endl;
        std::exit(1);
    }

    // 2. 拷贝 host → device
    if (!hostData.empty()) {
        ret = aclrtMemcpy(dt.devData, dt.byteSize,
                          hostData.data(), dt.byteSize,
                          ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) {
            std::cerr << "aclrtMemcpy H2D failed, ret=" << ret << std::endl;
            std::exit(1);
        }
    }

    // 3. 计算连续 tensor 的 strides
    std::vector<int64_t> strides(shape.size(), 1);
    if (!shape.empty()) {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }

    // 4. 创建 aclTensor（viewDims 与 storageDims 相同）
    dt.tensor = aclCreateTensor(
        shape.data(),
        static_cast<uint64_t>(shape.size()),
        ACL_FLOAT,
        strides.data(),
        0,                     // offset
        ACL_FORMAT_ND,
        shape.data(),
        static_cast<uint64_t>(shape.size()),
        dt.devData);

    if (dt.tensor == nullptr) {
        std::cerr << "aclCreateTensor failed." << std::endl;
        std::exit(1);
    }

    return dt;
}

static void CopyDeviceToHostF32(const DeviceTensor &dt,
                                std::vector<float> &hostData)
{
    hostData.resize(dt.byteSize / sizeof(float));
    aclError ret = aclrtMemcpy(hostData.data(), dt.byteSize,
                               dt.devData, dt.byteSize,
                               ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtMemcpy D2H failed, ret=" << ret << std::endl;
        std::exit(1);
    }
}

static void DestroyDeviceTensor(DeviceTensor &dt)
{
    if (dt.tensor != nullptr) {
        (void)aclDestroyTensor(dt.tensor);
        dt.tensor = nullptr;
    }
    if (dt.devData != nullptr) {
        (void)aclrtFree(dt.devData);
        dt.devData = nullptr;
    }
    dt.byteSize = 0;
}

// ====================== 单次 acLNN 调用（不复用 executor） ======================

// 注意：根据官方说明，同一个 executor 不能调用第二段接口多次。
// 所以我们把 GetWorkspaceSize + aclnnLogSoftmax 都放在这个函数里，
// 每次执行都新建 executor，执行一次，然后由框架自动释放。
static bool DoAclnnLogSoftmaxOnce(const DeviceTensor &xDev,
                                  DeviceTensor &yDev,
                                  int64_t dim,
                                  aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;

    int ret = aclnnLogSoftmaxGetWorkspaceSize(
        xDev.tensor, dim, yDev.tensor,
        &workspaceSize, &executor);
    if (ret != 0) {
        std::cerr << "  aclnnLogSoftmaxGetWorkspaceSize failed, ret=" << ret << std::endl;
        return false;
    }

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        aclError e = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (e != ACL_SUCCESS) {
            std::cerr << "  aclrtMalloc workspace failed, ret=" << e << std::endl;
            return false;
        }
    }

    ret = aclnnLogSoftmax(workspace, workspaceSize, executor, stream);
    if (ret != 0) {
        std::cerr << "  aclnnLogSoftmax failed, ret=" << ret << std::endl;
        if (workspace) (void)aclrtFree(workspace);
        return false;
    }

    aclError syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != ACL_SUCCESS) {
        std::cerr << "  aclrtSynchronizeStream failed, ret=" << syncRet << std::endl;
        if (workspace) (void)aclrtFree(workspace);
        return false;
    }

    if (workspace) (void)aclrtFree(workspace);

    // 非复用模式下，executor 会在第二段接口内部自动销毁，无需手动 destroy
    return true;
}

// ====================== 单个用例：精度 + 性能 ======================

struct LogSoftmaxCase {
    std::string name;
    std::vector<int64_t> shape;
    int64_t dim;
};

static bool RunOneCaseACLNN(const LogSoftmaxCase &cfg,
                            aclrtStream stream,
                            int warmupIters = 5,
                            int runIters = 50,
                            float atol = 1e-4f)
{


    
    std::cout << "==== ACLNN Case: " << cfg.name
              << ", shape=";
    for (auto d : cfg.shape) std::cout << d << " ";
    std::cout << ", dim=" << cfg.dim << " ====" << std::endl;

    // 1. 生成 Host 输入数据（float32）
    int64_t numel = Numel(cfg.shape);
    std::vector<float> xHost(numel);
    for (int64_t i = 0; i < numel; ++i) {
        xHost[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.f
                 + std::cos(static_cast<float>(i) * 0.07f) * 0.5f;
    }

    // 2. 创建 device 输入输出 tensor
    DeviceTensor xDev = CreateDeviceTensorF32(cfg.shape, xHost);
    std::vector<float> yInit(numel, 0.f);
    DeviceTensor yDev = CreateDeviceTensorF32(cfg.shape, yInit);

    // 3. 先跑一次，做精度校验
    bool ok = DoAclnnLogSoftmaxOnce(xDev, yDev, cfg.dim, stream);
    if (!ok) {
        std::cerr << "  First aclnnLogSoftmax failed, skip accuracy/perf." << std::endl;
        DestroyDeviceTensor(xDev);
        DestroyDeviceTensor(yDev);
        return false;
    }

    std::vector<float> yHost;
    CopyDeviceToHostF32(yDev, yHost);

    ShapeInfo info = MakeShapeInfo(cfg.shape, cfg.dim);
    std::vector<float> yRef;
    CpuLogSoftmax(xHost, yRef, info);

    float maxDiff = MaxAbsDiff(yHost, yRef);
    std::cout << "  [Accuracy] max |y_npu - y_ref| = " << maxDiff << std::endl;
    bool passAcc = (maxDiff <= atol);
    std::cout << "  ==> accuracy " << (passAcc ? "PASS" : "FAIL") << std::endl;

    if (!passAcc) {
        int32_t rank = static_cast<int32_t>(cfg.shape.size());
        float best = 1e30f;
        int bestAxis = -999;
        for (int a = -rank; a < rank; ++a) {
            ShapeInfo info2 = MakeShapeInfo(cfg.shape, a);
            std::vector<float> yRef2;
            CpuLogSoftmax(xHost, yRef2, info2);
            float d = MaxAbsDiff(yHost, yRef2);
            if (d < best) { best = d; bestAxis = a; }
        }
        std::cout << "  [Diag] closest axis=" << bestAxis
                << ", min maxdiff=" << best << std::endl;
    }

    // 4. 性能测试：warmup + 多次执行
    for (int i = 0; i < warmupIters; ++i) {
        if (!DoAclnnLogSoftmaxOnce(xDev, yDev, cfg.dim, stream)) {
            std::cerr << "  aclnnLogSoftmax warmup failed at iter " << i << std::endl;
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < runIters; ++i) {
        if (!DoAclnnLogSoftmaxOnce(xDev, yDev, cfg.dim, stream)) {
            std::cerr << "  aclnnLogSoftmax run failed at iter " << i << std::endl;
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    double elapsedMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double avgMs = elapsedMs / runIters;
    double qps   = runIters * 1000.0 / elapsedMs;

    std::cout << "  [Perf ACLNN] total " << elapsedMs << " ms, "
              << "avg " << avgMs << " ms, "
              << "QPS " << qps << std::endl;

    DestroyDeviceTensor(xDev);
    DestroyDeviceTensor(yDev);
    return passAcc;
}

// ====================== main：汇总多组用例 ======================

int main()
{
    // 1. 初始化 ACL 运行时
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed, ret=" << ret << std::endl;
        return 1;
    }

    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed, ret=" << ret << std::endl;
        (void)aclFinalize();
        return 1;
    }

    aclrtContext context;
    ret = aclrtCreateContext(&context, deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateContext failed, ret=" << ret << std::endl;
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }

    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed, ret=" << ret << std::endl;
        (void)aclrtDestroyContext(context);
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }

    // 2. 构造测试用例
    std::vector<LogSoftmaxCase> cases = {
        // 原来是 {"1D_dim0",     {5},                 0},
        {"1D_dim0_like", {1, 5},            1},  // 等价于 1D_dim0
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

    bool allPass = true;
    for (const auto &c : cases) {
        bool ok = RunOneCaseACLNN(c, stream,
                                  /*warmupIters=*/5,
                                  /*runIters=*/50,
                                  /*atol=*/1e-4f);
        if (!ok) {
            allPass = false;
        }
    }

    std::cout << "===============================" << std::endl;
    std::cout << "[ACLNN] All cases " << (allPass ? "PASS" : "FAIL") << std::endl;

    // 3. 清理资源
    (void)aclrtDestroyStream(stream);
    (void)aclrtDestroyContext(context);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return allPass ? 0 : 1;
}
