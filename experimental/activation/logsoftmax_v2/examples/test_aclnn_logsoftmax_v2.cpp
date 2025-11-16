#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cassert>

#include "acl/acl.h"
#include "aclnn_logsoftmax.h"  // 你工程里的 acLNN 头文件路径，按实际改一下

// ====================== 工具函数：CPU 参考实现 ======================

// 把下标 (flatIdx) 映射回 shape 上的坐标，然后按 dim 聚合太复杂，
// 我们直接复用你算子里的展开逻辑：
//   shape -> [outerSize, axisSize, innerSize]
// 对每个 (outer, inner) 的 axisSize 长度向量做 logsoftmax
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
    info.axisSize = axisSize;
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

// ====================== ACL / acLNN 封装 ======================

struct DeviceTensor {
    aclTensor *tensor = nullptr;
    void *devData = nullptr;
    size_t byteSize = 0;
};

// 计算某个 shape 的总元素数
static int64_t Numel(const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// 用 float32 构造一个 aclTensor（数据在 Device 上）
// 注意：这里使用的是你当前 ACL 版本的旧接口签名：
// aclCreateTensor(const int64_t* dims, uint64_t dimNum, aclDataType dataType,
//                 const int64_t* strides, int64_t strideNum,
//                 aclFormat format,
//                 const int64_t* shapeRange, uint64_t shapeRangeNum,
//                 void* data);
static DeviceTensor CreateDeviceTensorF32(const std::vector<int64_t> &shape,
                                          const std::vector<float> &hostData)
{
    DeviceTensor dt;
    int64_t numel = Numel(shape);
    dt.byteSize = static_cast<size_t>(numel * sizeof(float));

    // 1. 申请 device 内存
    aclError ret = aclrtMalloc(&dt.devData, dt.byteSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtMalloc failed, ret=" << ret << std::endl;
        std::exit(1);
    }

    // 2. 拷贝 host → device
    ret = aclrtMemcpy(dt.devData, dt.byteSize,
                      hostData.data(), dt.byteSize,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtMemcpy H2D failed, ret=" << ret << std::endl;
        std::exit(1);
    }

    // 3. 直接用旧版 aclCreateTensor 接口（dims + data）
    std::vector<int64_t> dims = shape;
    dt.tensor = aclCreateTensor(
        dims.data(),
        static_cast<uint64_t>(dims.size()),
        ACL_FLOAT,
        nullptr, 0,           // strides：连续存储
        ACL_FORMAT_ND,
        nullptr, 0,           // shapeRange：不指定
        dt.devData);          // 设备数据指针

    if (dt.tensor == nullptr) {
        std::cerr << "aclCreateTensor failed." << std::endl;
        std::exit(1);
    }

    return dt;
}

// 从 device tensor 拷贝数据回 host
static void CopyDeviceToHostF32(const DeviceTensor &dt,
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

// 释放 device tensor 相关资源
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

// ====================== 单个用例：构造输入 & 调用 acLNN ======================

struct LogSoftmaxCase {
    std::string name;
    std::vector<int64_t> shape;
    int64_t dim;
};

static bool RunOneCase(const LogSoftmaxCase &cfg,
                       aclrtStream stream,
                       float atol = 1e-4f,
                       float rtol = 1e-4f)
{
    std::cout << "==== Case: " << cfg.name
              << ", shape=";
    for (auto d : cfg.shape) std::cout << d << " ";
    std::cout << ", dim=" << cfg.dim << " ====" << std::endl;

    // 1. 生成 Host 输入数据（float32）
    int64_t numel = Numel(cfg.shape);
    std::vector<float> xHost(numel);
    // 用一个稳定、非对称的分布，避免数值太极端：
    for (int64_t i = 0; i < numel; ++i) {
        xHost[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.f
                 + std::cos(static_cast<float>(i) * 0.07f) * 0.5f;
    }

    // 2. 创建 device 输入 tensor
    DeviceTensor xDev = CreateDeviceTensorF32(cfg.shape, xHost);

    // 3. 准备输出 tensor：shape 相同，dtype 为 float32
    DeviceTensor yDev;
    yDev.byteSize = numel * sizeof(float);
    aclError ret = aclrtMalloc(&yDev.devData, yDev.byteSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtMalloc out failed, ret=" << ret << std::endl;
        std::exit(1);
    }
    {
        std::vector<int64_t> dims = cfg.shape;
        yDev.tensor = aclCreateTensor(
            dims.data(),
            static_cast<uint64_t>(dims.size()),
            ACL_FLOAT,
            nullptr, 0,           // strides
            ACL_FORMAT_ND,
            nullptr, 0,           // shapeRange
            yDev.devData);        // 设备数据指针

        if (yDev.tensor == nullptr) {
            std::cerr << "aclCreateTensor for output failed." << std::endl;
            std::exit(1);
        }
    }

    // 4. 调用 acLNN 接口
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;   // 注意：aclnn 里是 aclOpExecutor*，按你工程里的类型改
    // 4.1 获取 workspace + executor
    ret = aclnnLogSoftmaxGetWorkspaceSize(
        xDev.tensor, cfg.dim, yDev.tensor,
        &workspaceSize, &executor);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclnnLogSoftmaxGetWorkspaceSize failed, ret=" << ret << std::endl;
        DestroyDeviceTensor(xDev);
        DestroyDeviceTensor(yDev);
        return false;
    }

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "aclrtMalloc workspace failed, ret=" << ret << std::endl;
            DestroyDeviceTensor(xDev);
            DestroyDeviceTensor(yDev);
            return false;
        }
    }

    // 4.2 真正执行
    ret = aclnnLogSoftmax(workspace, workspaceSize, executor, stream);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclnnLogSoftmax failed, ret=" << ret << std::endl;
        if (workspace) aclrtFree(workspace);
        DestroyDeviceTensor(xDev);
        DestroyDeviceTensor(yDev);
        return false;
    }

    // 需要同步一下 stream，确保计算结束
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_ERROR_NONE) {
        std::cerr << "aclrtSynchronizeStream failed, ret=" << ret << std::endl;
        if (workspace) aclrtFree(workspace);
        DestroyDeviceTensor(xDev);
        DestroyDeviceTensor(yDev);
        return false;
    }

    if (workspace) aclrtFree(workspace);

    // 5. 拷回 Host，做 CPU 参考对比
    std::vector<float> yHost;
    CopyDeviceToHostF32(yDev, yHost);

    ShapeInfo info = MakeShapeInfo(cfg.shape, cfg.dim);
    std::vector<float> yRef;
    CpuLogSoftmax(xHost, yRef, info);

    // 6. 计算误差
    float maxDiff = MaxAbsDiff(yHost, yRef);
    std::cout << "  max |y_npu - y_ref| = " << maxDiff << std::endl;

    // 简化：这里直接用绝对误差阈值
    bool pass = maxDiff <= atol;
    std::cout << "  ==> " << (pass ? "PASS" : "FAIL") << std::endl;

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

    // 2. 构造一组“完备一点”的测试用例（你可以按需要继续加）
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

    bool allPass = true;
    for (const auto &c : cases) {
        bool ok = RunOneCase(c, stream, /*atol=*/1e-4f, /*rtol=*/1e-4f);
        if (!ok) {
            allPass = false;
        }
    }

    std::cout << "===============================" << std::endl;
    std::cout << "All cases " << (allPass ? "PASS" : "FAIL") << std::endl;

    // 3. 清理资源
    (void)aclrtDestroyStream(stream);
    (void)aclrtDestroyContext(context);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return allPass ? 0 : 1;
}
