/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*
 * SoftmaxAndAll 压力测试用例:
 *   1. 双 stream 分别以 aclnn 直调方式并发执行 aclnnSoftmax(关注对象) 与 aclnnAll(背景加压用例);
 *   2. 循环执行 100 次;
 *   3. 首轮 dump aclnnSoftmax 结果作为基线, 后续每轮 dump 结果在 host 侧与基线做位级比对;
 *   4. 全部一致输出 PASS, 任一轮不一致输出 FAIL 并给出不一致数值的索引.
 * 输入: aclnnSoftmax 与 aclnnAll 的输入均为 (9216, 13312), dtype = float16.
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
#include "aclnnop/aclnn_all.h"
#include "aclnnop/aclnn_softmax.h"

/* ------------------------- 可配置参数 ------------------------- */
/* aclnnSoftmax 的 dim 参数, 按需修改, 负数表示从最后一维计数 */
#define SOFTMAX_DIM (-1)

static constexpr int32_t kDeviceId = 0;          // 使用的设备号
static constexpr int64_t kRows = 9216;           // 输入 shape 第 0 维
static constexpr int64_t kCols = 13312;          // 输入 shape 第 1 维
static constexpr int64_t kNumEl = kRows * kCols; // 输入元素总数
static constexpr int64_t kLoopCount = 100;       // 循环执行次数
static constexpr int64_t kMaxDiffPrint = 10;     // FAIL 时终端最多打印的不一致条目数(全部条目另写入 err.log)
static const char* kErrLogPath = "err.log";      // FAIL 时所有不一致条目的落盘文件(相对运行目录, 每次运行前清空)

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

/* ------------------------- aclTensor 构造 ------------------------- */
static aclTensor* CreateFp16Tensor(void* devAddr, const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, ACL_FORMAT_ND,
                           shape.data(), shape.size(), devAddr);
}

/* ------------------------- workspace 管理 ------------------------- */
/* workspace 容量不足时重新申请, 容量足够时复用 */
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
 * 不一致时: 终端打印 diffCount 与前 kMaxDiffPrint 条明细, 全部不一致条目追加写入 err.log(CSV 格式) */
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
                     "# iter=%ld, columns: idx,row,col,baseline_hex,baseline_bits,current_hex,current_bits\n",
                     static_cast<long>(iter));
    }

    int64_t diffCount = 0;
    int64_t printed = 0;
    for (size_t i = 0; i < current.size(); i++) {
        if (current[i] == baseline[i]) {
            continue;
        }
        if (errFile != nullptr) {
            char baseBits[17];
            char curBits[17];
            U16ToBitStr(baseline[i], baseBits);
            U16ToBitStr(current[i], curBits);
            std::fprintf(errFile, "%zu,%ld,%ld,0x%04X,0b%s,0x%04X,0b%s\n", i,
                         static_cast<long>(i / kCols), static_cast<long>(i % kCols),
                         static_cast<unsigned>(baseline[i]), baseBits,
                         static_cast<unsigned>(current[i]), curBits);
        }
        diffCount++;
        if (printed < kMaxDiffPrint) {
            int64_t row = static_cast<int64_t>(i) / kCols;
            int64_t col = static_cast<int64_t>(i) % kCols;
            char baseBits[17];
            char curBits[17];
            U16ToBitStr(baseline[i], baseBits);
            U16ToBitStr(current[i], curBits);
            printf("  diff[%ld]: idx=%zu (row=%ld, col=%ld): baseline=0x%04X(0b%s) current=0x%04X(0b%s)\n",
                   static_cast<long>(printed), i, static_cast<long>(row), static_cast<long>(col),
                   static_cast<unsigned>(baseline[i]), baseBits,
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
    /* device id 解析: -d <id> 或 --device <id>, 可选, 默认 kDeviceId(0), 如 ./softmax_and_all -d 1 */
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

    const size_t kBytes = static_cast<size_t>(kNumEl) * sizeof(uint16_t);
    (void)std::remove(kErrLogPath); // 清理上次运行残留的 err.log, 全 PASS 时本次运行不生成该文件
    printf("[INFO] SoftmaxAndAll stress case start\n");
    printf("[INFO] device=%d, loop=%ld, softmax dim=%d, shape=(%ld,%ld), dtype=fp16, elems=%ld (%.2f MB per tensor)\n",
           static_cast<int>(deviceId), static_cast<long>(kLoopCount), SOFTMAX_DIM, static_cast<long>(kRows),
           static_cast<long>(kCols), static_cast<long>(kNumEl), kBytes / (1024.0 * 1024.0));

    /* 1. 初始化: device 与双 stream */
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "aclInit failed, ret=%d", static_cast<int>(ret));
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "aclrtSetDevice(%d) failed, ret=%d", static_cast<int>(deviceId),
              static_cast<int>(ret));

    aclrtStream streamSoftmax = nullptr;
    aclrtStream streamAll = nullptr;
    ret = aclrtCreateStream(&streamSoftmax);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "create streamSoftmax failed, ret=%d", static_cast<int>(ret));
    ret = aclrtCreateStream(&streamAll);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "create streamAll failed, ret=%d", static_cast<int>(ret));

    /* 2. device 侧内存: softmax 输入/输出, all 输入/输出 */
    void* smInDev = nullptr;
    void* smOutDev = nullptr;
    void* allInDev = nullptr;
    void* allOutDev = nullptr;
    ret = aclrtMalloc(&smInDev, kBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc smIn failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&smOutDev, kBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc smOut failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&allInDev, kBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc allIn failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&allOutDev, static_cast<size_t>(kCols) * sizeof(uint8_t),
                      ACL_MEM_MALLOC_HUGE_FIRST); // all 输出为 (1, kCols) bool
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc allOut failed, ret=%d", static_cast<int>(ret));

    /* 3. host 侧构造输入数据并下发到 device */
    // softmax 输入: [-10, 10] 随机值, 控制 exp 输入范围避免溢出
    std::vector<uint16_t> smInHost(kNumEl);
    GenRandomFp16(smInHost, -10.0f, 10.0f, 42UL);
    // all 输入: [0.5, 2.0] 非零随机值(仅作背景加压, 语义上非零即 true)
    std::vector<uint16_t> allInHost(kNumEl);
    GenRandomFp16(allInHost, 0.5f, 2.0f, 2026UL);
    ret = aclrtMemcpy(smInDev, kBytes, smInHost.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy smIn H2D failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMemcpy(allInDev, kBytes, allInHost.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy allIn H2D failed, ret=%d", static_cast<int>(ret));
    smInHost.clear();
    smInHost.shrink_to_fit();
    allInHost.clear();
    allInHost.shrink_to_fit();

    /* 4. 创建 aclTensor 描述(全程复用, 与 executor 生命周期无关) */
    const std::vector<int64_t> inShape = {kRows, kCols};
    aclTensor* smInTensor = CreateFp16Tensor(smInDev, inShape);
    aclTensor* smOutTensor = CreateFp16Tensor(smOutDev, inShape);
    aclTensor* allInTensor = CreateFp16Tensor(allInDev, inShape);
    CHECK_RET(smInTensor != nullptr && smOutTensor != nullptr && allInTensor != nullptr, return -1,
              "create fp16 aclTensor failed");

    // all 输出: dim={0}, keepdim=true -> 仅对第 0 维(9216)归约, shape {1, kCols}, dtype bool
    const std::vector<int64_t> allOutShape = {1, kCols};
    const std::vector<int64_t> allOutStrides = {kCols, 1};
    aclTensor* allOutTensor =
        aclCreateTensor(allOutShape.data(), allOutShape.size(), ACL_BOOL, allOutStrides.data(), 0, ACL_FORMAT_ND,
                        allOutShape.data(), allOutShape.size(), allOutDev);
    CHECK_RET(allOutTensor != nullptr, return -1, "create allOut aclTensor failed");
    const int64_t allDims[] = {0};
    aclIntArray* allDimArray = aclCreateIntArray(allDims, 1);
    CHECK_RET(allDimArray != nullptr, return -1, "aclCreateIntArray failed");

    /* 5. host 侧基线与当前轮结果缓冲 */
    std::vector<uint16_t> baseline(kNumEl);
    std::vector<uint16_t> current(kNumEl);

    /* 6. 循环执行: 双流并发, 首轮 dump 基线, 之后逐轮比对 */
    void* wsSoftmax = nullptr;
    size_t wsSoftmaxAlloc = 0;
    void* wsAll = nullptr;
    size_t wsAllAlloc = 0;
    bool allPass = true;
    bool loopCompleted = false; // 循环是否完整执行(中途出错 goto CLEANUP 时保持 false, 最终按 FAIL 退出)
    std::vector<int64_t> failedIters;

    for (int64_t iter = 0; iter < kLoopCount; iter++) {
        /* 6.1 aclnnSoftmax 两段式调用(每轮重建 executor, 贴近真实调用压力) */
        uint64_t wsSoftmaxSize = 0;
        aclOpExecutor* smExecutor = nullptr;
        aclnnStatus smSt = aclnnSoftmaxGetWorkspaceSize(smInTensor, SOFTMAX_DIM, smOutTensor, &wsSoftmaxSize,
                                                        &smExecutor);
        CHECK_RET(smSt == 0 && smExecutor != nullptr, goto CLEANUP,
                  "iter %ld aclnnSoftmaxGetWorkspaceSize failed, ret=%d", static_cast<long>(iter),
                  static_cast<int>(smSt));
        ret = EnsureWorkspace(&wsSoftmax, &wsSoftmaxAlloc, wsSoftmaxSize);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld softmax workspace failed", static_cast<long>(iter));
        smSt = aclnnSoftmax(wsSoftmax, wsSoftmaxSize, smExecutor, streamSoftmax);
        CHECK_RET(smSt == 0, goto CLEANUP, "iter %ld aclnnSoftmax failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(smSt));

        /* 6.2 aclnnAll 两段式调用(背景加压) */
        uint64_t wsAllSize = 0;
        aclOpExecutor* allExecutor = nullptr;
        aclnnStatus allSt = aclnnAllGetWorkspaceSize(allInTensor, allDimArray, true, allOutTensor, &wsAllSize,
                                                     &allExecutor);
        CHECK_RET(allSt == 0 && allExecutor != nullptr, goto CLEANUP,
                  "iter %ld aclnnAllGetWorkspaceSize failed, ret=%d", static_cast<long>(iter),
                  static_cast<int>(allSt));
        ret = EnsureWorkspace(&wsAll, &wsAllAlloc, wsAllSize);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld all workspace failed", static_cast<long>(iter));
        allSt = aclnnAll(wsAll, wsAllSize, allExecutor, streamAll);
        CHECK_RET(allSt == 0, goto CLEANUP, "iter %ld aclnnAll failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(allSt));

        /* 6.3 等待双流执行完成 */
        ret = aclrtSynchronizeStream(streamSoftmax);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld sync streamSoftmax failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));
        ret = aclrtSynchronizeStream(streamAll);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld sync streamAll failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.4 dump 本轮 aclnnSoftmax 结果到 host */
        ret = aclrtMemcpy(current.data(), kBytes, smOutDev, kBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld dump softmax result D2H failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.5 首轮保存基线; 后续轮次与基线比对 */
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
    if (wsSoftmax != nullptr) {
        (void)aclrtFree(wsSoftmax);
    }
    if (wsAll != nullptr) {
        (void)aclrtFree(wsAll);
    }
    if (allDimArray != nullptr) {
        (void)aclDestroyIntArray(allDimArray);
    }
    if (smInTensor != nullptr) {
        (void)aclDestroyTensor(smInTensor);
    }
    if (smOutTensor != nullptr) {
        (void)aclDestroyTensor(smOutTensor);
    }
    if (allInTensor != nullptr) {
        (void)aclDestroyTensor(allInTensor);
    }
    if (allOutTensor != nullptr) {
        (void)aclDestroyTensor(allOutTensor);
    }
    if (smInDev != nullptr) {
        (void)aclrtFree(smInDev);
    }
    if (smOutDev != nullptr) {
        (void)aclrtFree(smOutDev);
    }
    if (allInDev != nullptr) {
        (void)aclrtFree(allInDev);
    }
    if (allOutDev != nullptr) {
        (void)aclrtFree(allOutDev);
    }
    if (streamSoftmax != nullptr) {
        (void)aclrtDestroyStream(streamSoftmax);
    }
    if (streamAll != nullptr) {
        (void)aclrtDestroyStream(streamAll);
    }
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return (allPass && loopCompleted) ? 0 : 1;
}
