/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*
 * Conv3D 一致性验证用例(不加压, 单接口):
 *   1. 单 stream 以 aclnn 直调方式执行 aclnnConvolution;
 *   2. 循环执行 100 次;
 *   3. 首轮 dump 结果作为基线, 后续每轮 dump 本轮结果在 host 侧与基线做位级比对;
 *   4. 全部一致输出 PASS, 任一轮不一致输出 FAIL 并给出不一致数值的索引(全部条目落盘 err.log).
 * 输入: input (4,64,16,224,224) fp16 NCDHW, weight (128,64,3,3,3) fp16;
 *       stride=[1,1,1], padding=[1,1,1](kernel 3, stride 1, pad 1 -> 输出空间尺寸与输入一致),
 *       dilation=[1,1,1], transposed=false, groups=1, 不使用 bias;
 * 输出: (4,128,16,224,224) fp16 NCDHW.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <chrono>
#include <random>
#include <vector>

#include "acl/acl.h"
#include "aclnn/opdev/fp16_t.h"
#include "aclnn_convolution.h"

/* ------------------------- 可配置参数 ------------------------- */
static constexpr int32_t kDeviceId = 0;   // 使用的设备号
static constexpr int64_t kLoopCount = 100; // 循环执行次数
static constexpr int64_t kMaxDiffPrint = 10; // FAIL 时终端最多打印的不一致条目数(全部条目另写入 err.log)
static const char* kErrLogPath = "err.log";  // FAIL 时所有不一致条目的落盘文件(相对运行目录, 每次运行前清空)

/* 输入 input: NCDHW */
static constexpr int64_t kN = 4;
static constexpr int64_t kInC = 64;
static constexpr int64_t kInD = 16;
static constexpr int64_t kInH = 224;
static constexpr int64_t kInW = 224;
/* 卷积核 weight: (outC, inC/groups, kD, kH, kW) */
static constexpr int64_t kOutC = 128;
static constexpr int64_t kKD = 3;
static constexpr int64_t kKH = 3;
static constexpr int64_t kKW = 3;
/* 卷积属性: stride/padding 长度 = 输入维度 - 2 = 3 */
static constexpr int64_t kStride[3] = {1, 1, 1};
static constexpr int64_t kPadding[3] = {1, 1, 1}; // k=3,s=1,p=1 -> 输出 D/H/W 与输入一致
static constexpr int64_t kDilation[3] = {1, 1, 1};
static constexpr int64_t kOutputPadding[3] = {0, 0, 0}; // 非转置卷积, 忽略
static constexpr bool kTransposed = false;
static constexpr int64_t kGroups = 1;
static constexpr int8_t kCubeMathType = 0; // KEEP_DTYPE: 保持输入数据类型计算

/* 输出尺寸推导: out = (in + 2*pad - dil*(k-1) - 1)/stride + 1 */
static constexpr int64_t kOutD = (kInD + 2 * kPadding[0] - kDilation[0] * (kKD - 1) - 1) / kStride[0] + 1;
static constexpr int64_t kOutH = (kInH + 2 * kPadding[1] - kDilation[1] * (kKH - 1) - 1) / kStride[1] + 1;
static constexpr int64_t kOutW = (kInW + 2 * kPadding[2] - kDilation[2] * (kKW - 1) - 1) / kStride[2] + 1;

static constexpr int64_t kInNumEl = kN * kInC * kInD * kInH * kInW;
static constexpr int64_t kWNumEl = kOutC * (kInC / kGroups) * kKD * kKH * kKW;
static constexpr int64_t kOutNumEl = kN * kOutC * kOutD * kOutH * kOutW;

/* ------------------------- 通用检查宏 ------------------------- */
#define CHECK_RET(cond, return_expr, ...)                                            \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("[ERROR] %s:%d check failed: ", __FILE__, __LINE__);              \
            printf(__VA_ARGS__);                                                     \
            printf("\n");                                                            \
            return_expr;                                                             \
        }                                                                            \
    } while (0)

/* ------------------------- fp16 工具(使用 CANN 官方 op::fp16_t 标准实现) ------------------------- */
/* 打印毫秒级时间戳前缀, 格式与 aximrd_monitor.sh 对齐: [YYYY-MM-DD HH:MM:SS.mmm] */
static inline void PrintTimestamp()
{
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    time_t sec = static_cast<time_t>(ms / 1000);
    int msec = static_cast<int>(ms % 1000);
    struct tm tmBuf;
    (void)localtime_r(&sec, &tmBuf);
    char timeStr[24];
    (void)strftime(timeStr, sizeof(timeStr), "%F %T", &tmBuf);
    printf("[%s.%03d] ", timeStr, msec);
}

/* uint16 位模式 -> 16 位二进制串, 如 0x3C00 -> "0011110000000000" */
static inline void U16ToBitStr(uint16_t v, char out[17])
{
    for (int i = 15; i >= 0; i--) {
        out[15 - i] = ((v >> i) & 1U) != 0U ? '1' : '0';
    }
    out[16] = '\0';
}

/* 生成 [lo, hi] 均匀分布的随机 fp16 数据 */
static void GenRandomFp16(std::vector<uint16_t>& dst, float lo, float hi, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = op::fp16_t(dist(rng)).val;
    }
}

/* 生成均值 mean、标准差 stddev 的高斯(正态)分布随机 fp16 数据 */
static void GenRandomFp16Normal(std::vector<uint16_t>& dst, float mean, float stddev, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(mean, stddev);
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = op::fp16_t(dist(rng)).val;
    }
}

/* ------------------------- aclTensor 构造 ------------------------- */
static aclTensor* CreateFp16Tensor(void* devAddr, const std::vector<int64_t>& shape, aclFormat format)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, format, shape.data(),
                           shape.size(), devAddr);
}

/* ------------------------- workspace 管理 ------------------------- */
static aclError EnsureWorkspace(void** ws, size_t* allocated, uint64_t need)
{
    if (need <= *allocated) {
        return ACL_SUCCESS;
    }
    if (*ws != nullptr) {
        (void)aclrtFree(*ws);
        *ws = nullptr;
        *allocated = 0;
    }
    aclError ret = aclrtMalloc(ws, need, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret, "aclrtMalloc workspace(%lu) failed, ret=%d",
              static_cast<unsigned long>(need), static_cast<int>(ret));
    *allocated = need;
    return ACL_SUCCESS;
}

/* ------------------------- 比对与结果输出 ------------------------- */
/* 位级比对 current 与 baseline, 一致返回 true;
 * 不一致时: 终端打印 diffCount 与前 kMaxDiffPrint 条明细, 全部不一致条目追加写入 err.log(CSV 格式, 五维坐标) */
static bool CompareWithBaseline(int64_t iter, const std::vector<uint16_t>& current,
                                const std::vector<uint16_t>& baseline)
{
    size_t bytes = current.size() * sizeof(uint16_t);
    if (std::memcmp(current.data(), baseline.data(), bytes) == 0) {
        return true;
    }

    FILE* errFile = std::fopen(kErrLogPath, "a");
    if (errFile != nullptr) {
        (void)std::setvbuf(errFile, nullptr, _IOFBF, 1 << 20); // 1MB 写缓冲, 支撑大量 diff 条目
        std::fprintf(errFile,
                     "# iter=%ld, columns: idx,n,c,d,h,w,baseline_hex,baseline_bits,current_hex,current_bits\n",
                     static_cast<long>(iter));
    }

    const int64_t planeDHW = kOutD * kOutH * kOutW;
    const int64_t planeHW = kOutH * kOutW;
    int64_t diffCount = 0;
    int64_t printed = 0;
    for (size_t i = 0; i < current.size(); i++) {
        if (current[i] == baseline[i]) {
            continue;
        }
        int64_t idx = static_cast<int64_t>(i);
        int64_t n = idx / (kOutC * planeDHW);
        int64_t rem = idx % (kOutC * planeDHW);
        int64_t c = rem / planeDHW;
        rem = rem % planeDHW;
        int64_t d = rem / planeHW;
        rem = rem % planeHW;
        int64_t h = rem / kOutW;
        int64_t w = rem % kOutW;
        if (errFile != nullptr) {
            char baseBits[17];
            char curBits[17];
            U16ToBitStr(baseline[i], baseBits);
            U16ToBitStr(current[i], curBits);
            std::fprintf(errFile, "%zu,%ld,%ld,%ld,%ld,%ld,0x%04X,0b%s,0x%04X,0b%s\n", i,
                         static_cast<long>(n), static_cast<long>(c), static_cast<long>(d), static_cast<long>(h),
                         static_cast<long>(w), static_cast<unsigned>(baseline[i]), baseBits,
                         static_cast<unsigned>(current[i]), curBits);
        }
        diffCount++;
        if (printed < kMaxDiffPrint) {
            char baseBits[17];
            char curBits[17];
            U16ToBitStr(baseline[i], baseBits);
            U16ToBitStr(current[i], curBits);
            printf("  diff[%ld]: idx=%zu (n=%ld, c=%ld, d=%ld, h=%ld, w=%ld): baseline=0x%04X(0b%s) current=0x%04X(0b%s)\n",
                   static_cast<long>(printed), i, static_cast<long>(n), static_cast<long>(c), static_cast<long>(d),
                   static_cast<long>(h), static_cast<long>(w), static_cast<unsigned>(baseline[i]), baseBits,
                   static_cast<unsigned>(current[i]), curBits);
            printed++;
        }
    }
    if (diffCount > kMaxDiffPrint) {
        printf("  ... and %ld more inconsistent elements (not printed)\n",
               static_cast<long>(diffCount - kMaxDiffPrint));
    }
    if (errFile != nullptr) {
        std::fprintf(errFile, "# iter=%ld, total inconsistent elements = %ld\n\n", static_cast<long>(iter),
                     static_cast<long>(diffCount));
        (void)std::fclose(errFile);
    }
    printf("  all %ld inconsistent elements written to %s\n", static_cast<long>(diffCount), kErrLogPath);
    PrintTimestamp();
    printf("iter %03ld: FAIL, inconsistent element count = %ld\n", static_cast<long>(iter),
           static_cast<long>(diffCount));
    return false;
}

/* ------------------------- 主流程 ------------------------- */
int main(int argc, char* argv[])
{
    /* device id 解析: -d <id> 或 --device <id>, 可选, 默认 kDeviceId(0), 如 ./conv3d_test -d 1 */
    int32_t deviceId = kDeviceId;
    for (int i = 1; i < argc; i++) {
        if ((std::strcmp(argv[i], "-d") == 0 || std::strcmp(argv[i], "--device") == 0) && i + 1 < argc) {
            char* end = nullptr;
            long val = std::strtol(argv[i + 1], &end, 10);
            CHECK_RET(end != nullptr && *end == '\0' && val >= 0, return -1,
                      "invalid device id: %s (expected a non-negative integer)", argv[i + 1]);
            deviceId = static_cast<int32_t>(val);
            i++;
        } else {
            CHECK_RET(false, return -1, "unknown or incomplete argument: %s\nusage: %s [-d <device_id> | --device <device_id>]",
                      argv[i], argv[0]);
        }
    }

    const size_t kInBytes = static_cast<size_t>(kInNumEl) * sizeof(uint16_t);
    const size_t kWBytes = static_cast<size_t>(kWNumEl) * sizeof(uint16_t);
    const size_t kOutBytes = static_cast<size_t>(kOutNumEl) * sizeof(uint16_t);
    (void)std::remove(kErrLogPath); // 清理上次运行残留的 err.log, 全 PASS 时本次运行不生成该文件
    printf("[INFO] Conv3D consistency case start (no stress)\n");
    printf("[INFO] device=%d, loop=%ld, dtype=fp16, format=NCDHW\n", static_cast<int>(deviceId),
           static_cast<long>(kLoopCount));
    printf("[INFO] input=(%ld,%ld,%ld,%ld,%ld), weight=(%ld,%ld,%ld,%ld,%ld), stride=[1,1,1], padding=[1,1,1], "
           "dilation=[1,1,1], transposed=false, groups=%ld, no bias\n",
           static_cast<long>(kN), static_cast<long>(kInC), static_cast<long>(kInD), static_cast<long>(kInH),
           static_cast<long>(kInW), static_cast<long>(kOutC), static_cast<long>(kInC / kGroups),
           static_cast<long>(kKD), static_cast<long>(kKH), static_cast<long>(kKW), static_cast<long>(kGroups));
    printf("[INFO] output=(%ld,%ld,%ld,%ld,%ld), in=%.2f MB, weight=%.2f MB, out=%.2f MB\n",
           static_cast<long>(kN), static_cast<long>(kOutC), static_cast<long>(kOutD), static_cast<long>(kOutH),
           static_cast<long>(kOutW), kInBytes / (1024.0 * 1024.0), kWBytes / (1024.0 * 1024.0),
           kOutBytes / (1024.0 * 1024.0));

    /* 1. 初始化: device 与单 stream(不加压) */
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "aclInit failed, ret=%d", static_cast<int>(ret));
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "aclrtSetDevice(%d) failed, ret=%d", static_cast<int>(deviceId),
              static_cast<int>(ret));

    aclrtStream streamConv = nullptr;
    ret = aclrtCreateStream(&streamConv);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "create streamConv failed, ret=%d", static_cast<int>(ret));

    /* 2. device 侧内存: input / weight / output */
    void* inDev = nullptr;
    void* wDev = nullptr;
    void* outDev = nullptr;
    ret = aclrtMalloc(&inDev, kInBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc input failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&wDev, kWBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc weight failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&outDev, kOutBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc output failed, ret=%d", static_cast<int>(ret));

    /* 3. host 侧构造输入数据并下发到 device */
    // input: 标准高斯分布 N(0,1); weight: [-0.2, 0.2] 均匀, 64*27=1728 项累加控制在 fp16 安全范围内
    std::vector<uint16_t> inHost(kInNumEl);
    GenRandomFp16Normal(inHost, 0.0f, 1.0f, 42UL);
    std::vector<uint16_t> wHost(kWNumEl);
    GenRandomFp16(wHost, -0.2f, 0.2f, 2026UL);
    ret = aclrtMemcpy(inDev, kInBytes, inHost.data(), kInBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy input H2D failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMemcpy(wDev, kWBytes, wHost.data(), kWBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy weight H2D failed, ret=%d", static_cast<int>(ret));
    inHost.clear();
    inHost.shrink_to_fit();
    wHost.clear();
    wHost.shrink_to_fit();

    /* 4. 创建 aclTensor 描述(全程复用, 与 executor 生命周期无关) */
    aclTensor* inTensor = CreateFp16Tensor(inDev, {kN, kInC, kInD, kInH, kInW}, ACL_FORMAT_NCDHW);
    aclTensor* wTensor = CreateFp16Tensor(wDev, {kOutC, kInC / kGroups, kKD, kKH, kKW}, ACL_FORMAT_NCDHW);
    aclTensor* outTensor = CreateFp16Tensor(outDev, {kN, kOutC, kOutD, kOutH, kOutW}, ACL_FORMAT_NCDHW);
    CHECK_RET(inTensor != nullptr && wTensor != nullptr && outTensor != nullptr, return -1,
              "create fp16 aclTensor failed");

    aclIntArray* strideArray = aclCreateIntArray(kStride, 3);
    aclIntArray* paddingArray = aclCreateIntArray(kPadding, 3);
    aclIntArray* dilationArray = aclCreateIntArray(kDilation, 3);
    aclIntArray* outputPaddingArray = aclCreateIntArray(kOutputPadding, 3);
    CHECK_RET(strideArray != nullptr && paddingArray != nullptr && dilationArray != nullptr &&
                  outputPaddingArray != nullptr,
              return -1, "aclCreateIntArray failed");

    /* 5. host 侧基线与当前轮结果缓冲 */
    std::vector<uint16_t> baseline(kOutNumEl);
    std::vector<uint16_t> current(kOutNumEl);

    /* 6. 循环执行: 首轮 dump 基线, 之后逐轮比对 */
    void* wsConv = nullptr;
    size_t wsConvAlloc = 0;
    bool allPass = true;
    bool loopCompleted = false; // 循环是否完整执行(中途出错 goto CLEANUP 时保持 false, 最终按 FAIL 退出)
    std::vector<int64_t> failedIters;

    for (int64_t iter = 0; iter < kLoopCount; iter++) {
        /* 6.1 aclnnConvolution 两段式调用(每轮重建 executor) */
        uint64_t wsConvSize = 0;
        aclOpExecutor* convExecutor = nullptr;
        aclnnStatus convSt =
            aclnnConvolutionGetWorkspaceSize(inTensor, wTensor, nullptr, strideArray, paddingArray, dilationArray,
                                             kTransposed, outputPaddingArray, kGroups, outTensor, kCubeMathType,
                                             &wsConvSize, &convExecutor);
        CHECK_RET(convSt == 0 && convExecutor != nullptr, goto CLEANUP,
                  "iter %ld aclnnConvolutionGetWorkspaceSize failed, ret=%d", static_cast<long>(iter),
                  static_cast<int>(convSt));
        ret = EnsureWorkspace(&wsConv, &wsConvAlloc, wsConvSize);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld conv workspace failed", static_cast<long>(iter));
        convSt = aclnnConvolution(wsConv, wsConvSize, convExecutor, streamConv);
        CHECK_RET(convSt == 0, goto CLEANUP, "iter %ld aclnnConvolution failed, ret=%d", static_cast<long>(iter),
                  static_cast<int>(convSt));

        /* 6.2 等待执行完成 */
        ret = aclrtSynchronizeStream(streamConv);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld sync streamConv failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.3 dump 本轮结果到 host */
        ret = aclrtMemcpy(current.data(), kOutBytes, outDev, kOutBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld dump result D2H failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.4 首轮保存基线; 后续轮次与基线比对 */
        if (iter == 0) {
            baseline = current;
            PrintTimestamp();
            printf("iter %03ld: baseline dumped (first execution result)\n", static_cast<long>(iter));
            continue;
        }
        if (CompareWithBaseline(iter, current, baseline)) {
            PrintTimestamp();
            printf("iter %03ld: PASS\n", static_cast<long>(iter));
        } else {
            allPass = false;
            failedIters.push_back(iter);
        }
    }

    loopCompleted = true;

    /* 7. 汇总输出 */
    printf(" ============================= RESULT =============================\n");
    if (allPass) {
        printf(" FINAL: PASS, %ld iterations executed, %ld compared with baseline, all consistent\n",
               static_cast<long>(kLoopCount), static_cast<long>(kLoopCount - 1));
    } else {
        printf(" FINAL: FAIL, %ld iterations executed, failed iters:", static_cast<long>(kLoopCount));
        for (size_t i = 0; i < failedIters.size(); i++) {
            printf(" %ld", static_cast<long>(failedIters[i]));
        }
        printf("\n");
        printf(" FINAL: all inconsistent elements of failed iters are listed in %s\n", kErrLogPath);
    }

CLEANUP:
    /* 8. 资源清理 */
    if (wsConv != nullptr) {
        (void)aclrtFree(wsConv);
    }
    if (strideArray != nullptr) {
        (void)aclDestroyIntArray(strideArray);
    }
    if (paddingArray != nullptr) {
        (void)aclDestroyIntArray(paddingArray);
    }
    if (dilationArray != nullptr) {
        (void)aclDestroyIntArray(dilationArray);
    }
    if (outputPaddingArray != nullptr) {
        (void)aclDestroyIntArray(outputPaddingArray);
    }
    if (inTensor != nullptr) {
        (void)aclDestroyTensor(inTensor);
    }
    if (wTensor != nullptr) {
        (void)aclDestroyTensor(wTensor);
    }
    if (outTensor != nullptr) {
        (void)aclDestroyTensor(outTensor);
    }
    if (inDev != nullptr) {
        (void)aclrtFree(inDev);
    }
    if (wDev != nullptr) {
        (void)aclrtFree(wDev);
    }
    if (outDev != nullptr) {
        (void)aclrtFree(outDev);
    }
    if (streamConv != nullptr) {
        (void)aclrtDestroyStream(streamConv);
    }
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return (allPass && loopCompleted) ? 0 : 1;
}
