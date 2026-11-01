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
 * SoftmaxAndAll 压力测试用例(多 case):
 *   1. 双 stream 分别以 aclnn 直调方式并发执行 aclnnSoftmax(关注对象)与 aclnnAll(背景加压用例);
 *   2. 循环执行 100 次;
 *   3. 首轮 dump aclnnSoftmax 结果作为基线, 后续每轮 dump 本轮结果在 host 侧与基线做位级比对;
 *   4. 全部一致输出 PASS, 任一轮不一致输出 FAIL 并给出不一致数值的索引(全部条目落盘 err.log).
 * 用例选择: 命令行参数 -c <case_id>, 默认 case 0; 不同 case 的输入/输出 shape、dtype 与数据分布
 *           由 kCaseTable 定义.
 * 注意: aclnnAll 的输入 dtype 需在其支持列表内(float16/bfloat16/float32 在 910B/910_93/950PR 上
 *       支持, hifloat8 不支持), 配置 case 时需保证 dtype 兼容; 比对所有 dtype 均按位级精度.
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
#include "aclnn/opdev/bfloat16.h"
#include "aclnn/opdev/hifloat8.h"
#include "aclnnop/aclnn_all.h"
#include "aclnnop/aclnn_softmax.h"

/* ------------------------- 可配置参数 ------------------------- */
/* aclnnSoftmax 的 dim 参数, 按需修改, 负数表示从最后一维计数 */
#define SOFTMAX_DIM (-1)

static constexpr int32_t kDeviceId = 0;          // 使用的设备号(默认值, 可被 -d 命令行选项覆盖)
static constexpr int64_t kLoopCount = 100;       // 循环执行次数
static constexpr int64_t kMaxDiffPrint = 10;     // FAIL 时终端最多打印的不一致条目数(全部条目另写入 err.log)
static const char* kErrLogPath = "err.log";      // FAIL 时所有不一致条目的落盘文件(相对运行目录, 每次运行前清空)

/* ------------------------- dtype 与 case 定义 ------------------------- */
enum CaseDType : int32_t {
    DT_FLOAT16 = 0,
    DT_FLOAT32,
    DT_BFLOAT16,
    DT_HIFLOAT8,
};

/* 数据分布模式: softmax 输入与 all 输入共用 */
enum CasePattern : int32_t {
    PATTERN_UNIFORM = 0,  // 均匀分布 U(distLo, distHi)
    PATTERN_GAUSSIAN,     // 高斯分布 N(distLo, distHi^2), 即 distLo=均值, distHi=标准差
};

/*
 * 用例配置表条目(kCaseTable 元素)的字段定义, 每个条目完整描述一个用例的输入输出规格:
 *   name    : case 名称, 用于打屏与日志标识(建议体现 dtype/分布等关键信息);
 *   dtype   : aclnnSoftmax 输入/输出与 aclnnAll 输入共用的数据类型,
 *             取值 float16/float32/bfloat16/hifloat8(对应 ACL_FLOAT16/ACL_FLOAT/ACL_BF16/ACL_HIFLOAT8),
 *             其中 hifloat8 不被 aclnnAll 支持, 请勿在此工程配置;
 *   pattern : softmax 输入与 all 输入共用的数据分布模式(均匀/高斯);
 *   distLo  : 分布参数一: 均匀分布时为下界, 高斯分布时为均值;
 *   distHi  : 分布参数二: 均匀分布时为上界, 高斯分布时为标准差(须为正);
 *   shape   : 二维 shape (rows, cols), aclnnSoftmax 输入/输出与 aclnnAll 输入共用;
 *             aclnnSoftmax 按 SOFTMAX_DIM 最后一维归一化, aclnnAll 仅对第 0 维归约(输出 (1, cols) bool).
 * 输入数值范围应控制在 dtype 安全域内(softmax 内部减最大值, 常规范围无溢出风险);
 * 数据生成使用固定随机种子(softmax 输入=42, all 输入=2026), 每次运行逐位一致.
 */
struct CaseConfig {
    const char* name;
    CaseDType dtype;
    CasePattern pattern;
    float distLo;
    float distHi;
    int64_t shape[2];
};

/* 基准 shape */
static constexpr int64_t kRows = 9216;
static constexpr int64_t kCols = 13312;

/* 用例配置表: 命令行 -c <case_id> 按数组下标选择(从 0 起); 新增 case 按相同注释格式在末尾追加条目 */
static const CaseConfig kCaseTable[] = {
    /* ---- case 0: float16 + 均匀分布 U(-10,10) 基准 ---- */
    {
        "case0_fp16_uniform",             /* name: case 名称 */
        DT_FLOAT16,                       /* dtype: softmax输入/输出与all输入的数据类型 */
        PATTERN_UNIFORM,                  /* pattern: 输入数据分布模式 */
        -10.0f,                           /* distLo: 均匀分布下界(高斯分布时为均值) */
        10.0f,                            /* distHi: 均匀分布上界(高斯分布时为标准差) */
        {kRows, kCols},                   /* shape: (rows, cols) */
    },
    /* ---- case 1: 仅数据分布不同(高斯 N(0,1)), dtype/shape 与 case 0 完全相同 ---- */
    {
        "case1_fp16_gaussian",            /* name: case 名称 */
        DT_FLOAT16,                       /* dtype: softmax输入/输出与all输入的数据类型 */
        PATTERN_GAUSSIAN,                 /* pattern: 输入数据分布模式 */
        0.0f,                             /* distLo: 高斯分布均值(均匀分布时为下界) */
        1.0f,                             /* distHi: 高斯分布标准差(均匀分布时为上界) */
        {kRows, kCols},                   /* shape: (rows, cols) */
    },
};
static constexpr int32_t kCaseCount = static_cast<int32_t>(sizeof(kCaseTable) / sizeof(kCaseTable[0]));

static int32_t caseIdGlobal = 0; // 当前 case 编号(由 -c 参数解析, 打屏与 err.log 标识用)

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

/* ------------------------- 时间戳工具(格式与监控日志对齐) ------------------------- */
static inline void FormatTimestamp(char* buf, size_t bufLen)
{
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    time_t sec = static_cast<time_t>(ms / 1000);
    int msec = static_cast<int>(ms % 1000);
    struct tm tmBuf;
    (void)localtime_r(&sec, &tmBuf);
    char timeStr[24];
    (void)strftime(timeStr, sizeof(timeStr), "%F %T", &tmBuf);
    (void)snprintf(buf, bufLen, "[%s.%03d]", timeStr, msec);
}

static inline void PrintTimestamp()
{
    char ts[40];
    FormatTimestamp(ts, sizeof(ts));
    printf("%s ", ts);
}

/* ------------------------- dtype 工具(使用 CANN 官方标准类型) ------------------------- */
static const char* DTypeName(CaseDType t)
{
    switch (t) {
        case DT_FLOAT16: return "float16";
        case DT_FLOAT32: return "float32";
        case DT_BFLOAT16: return "bfloat16";
        case DT_HIFLOAT8: return "hifloat8";
    }
    return "unknown";
}

static aclDataType AclDType(CaseDType t)
{
    switch (t) {
        case DT_FLOAT16: return ACL_FLOAT16;
        case DT_FLOAT32: return ACL_FLOAT;
        case DT_BFLOAT16: return ACL_BF16;
        case DT_HIFLOAT8: return ACL_HIFLOAT8;
    }
    return ACL_FLOAT16;
}

static size_t DTypeBytes(CaseDType t)
{
    switch (t) {
        case DT_FLOAT16: return 2;
        case DT_FLOAT32: return 4;
        case DT_BFLOAT16: return 2;
        case DT_HIFLOAT8: return 1;
    }
    return 2;
}

/* 将一个 float 数值按 case dtype 打包为字节模式 */
static void GenElemBytes(CaseDType t, float v, uint8_t* out)
{
    switch (t) {
        case DT_FLOAT16: {
            op::fp16_t h(v);
            uint16_t bits = h.val;
            std::memcpy(out, &bits, sizeof(bits));
            return;
        }
        case DT_FLOAT32: {
            std::memcpy(out, &v, sizeof(v));
            return;
        }
        case DT_BFLOAT16: {
            op::bfloat16 bf(v);
            std::memcpy(out, &bf.value, sizeof(bf.value));
            return;
        }
        case DT_HIFLOAT8: {
            op::HiFloat8 hf(v);
            std::memcpy(out, &hf.value, sizeof(hf.value));
            return;
        }
    }
}

/* n 字节 -> 十六进制串(高字节在前), 写入 out(需 >= 2n+1 字节) */
static void BytesToHexStr(const uint8_t* p, size_t n, char* out)
{
    size_t pos = 0;
    for (size_t i = n; i > 0; i--) {
        pos += static_cast<size_t>(snprintf(out + pos, 2 * n + 1 - pos, "%02X", p[i - 1]));
    }
    out[pos] = '\0';
}

/* n 字节 -> 二进制位串(高字节高位在前, 共 8n 字符), 写入 out(需 >= 8n+1 字节) */
static void BytesToBitStr(const uint8_t* p, size_t n, char* out)
{
    size_t pos = 0;
    for (size_t i = n; i > 0; i--) {
        for (int b = 7; b >= 0; b--) {
            out[pos++] = ((p[i - 1] >> b) & 1U) != 0U ? '1' : '0';
        }
    }
    out[pos] = '\0';
}

/* ------------------------- 随机数据生成(固定种子, 逐位一致) -------------------------
 * 按 pattern 生成随机数据: 均匀分布 U(distLo, distHi) 或 高斯分布 N(distLo, distHi^2) */
static void GenRandomData(CaseDType dtype, CasePattern pattern, std::vector<uint8_t>& dst, int64_t numEl,
                          float distLo, float distHi, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    size_t eb = DTypeBytes(dtype);
    if (pattern == PATTERN_GAUSSIAN) {
        std::normal_distribution<float> dist(distLo, distHi);
        for (int64_t i = 0; i < numEl; i++) {
            GenElemBytes(dtype, dist(rng), dst.data() + static_cast<size_t>(i) * eb);
        }
    } else {
        std::uniform_real_distribution<float> dist(distLo, distHi);
        for (int64_t i = 0; i < numEl; i++) {
            GenElemBytes(dtype, dist(rng), dst.data() + static_cast<size_t>(i) * eb);
        }
    }
}

/* ------------------------- aclTensor 构造 ------------------------- */
static aclTensor* CreateTensor(void* devAddr, const int64_t* shape, int64_t dimNum, aclDataType dtype,
                               aclFormat format)
{
    std::vector<int64_t> strides(dimNum, 1);
    for (int64_t i = dimNum - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape, dimNum, dtype, strides.data(), 0, format, shape, dimNum, devAddr);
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

/* ------------------------- 比对与结果输出(按 dtype 字节宽度的位级比对) ------------------------- */
static bool CompareWithBaseline(int64_t iter, const CaseConfig& cfg, const std::vector<uint8_t>& current,
                                const std::vector<uint8_t>& baseline, int64_t numEl, size_t elemBytes)
{
    size_t bytes = static_cast<size_t>(numEl) * elemBytes;
    if (std::memcmp(current.data(), baseline.data(), bytes) == 0) {
        return true;
    }

    const int64_t cols = cfg.shape[1];

    FILE* errFile = std::fopen(kErrLogPath, "a");
    if (errFile != nullptr) {
        (void)std::setvbuf(errFile, nullptr, _IOFBF, 1 << 20); // 1MB 写缓冲, 支撑大量 diff 条目
        std::fprintf(errFile,
                     "# case_id=%d(%s) iter=%ld, columns: idx,row,col,baseline_hex,baseline_bits,current_hex,"
                     "current_bits (dtype=%s, %zu bytes/element)\n",
                     caseIdGlobal, cfg.name, static_cast<long>(iter), DTypeName(cfg.dtype), elemBytes);
    }

    int64_t diffCount = 0;
    int64_t printed = 0;
    const size_t hexBufLen = 2 * elemBytes + 1;
    const size_t bitBufLen = 8 * elemBytes + 1;
    std::vector<char> baseHex(hexBufLen);
    std::vector<char> curHex(hexBufLen);
    std::vector<char> baseBits(bitBufLen);
    std::vector<char> curBits(bitBufLen);
    for (int64_t i = 0; i < numEl; i++) {
        const uint8_t* cur = current.data() + static_cast<size_t>(i) * elemBytes;
        const uint8_t* base = baseline.data() + static_cast<size_t>(i) * elemBytes;
        if (std::memcmp(cur, base, elemBytes) == 0) {
            continue;
        }
        int64_t row = i / cols;
        int64_t col = i % cols;
        BytesToHexStr(base, elemBytes, baseHex.data());
        BytesToHexStr(cur, elemBytes, curHex.data());
        BytesToBitStr(base, elemBytes, baseBits.data());
        BytesToBitStr(cur, elemBytes, curBits.data());
        if (errFile != nullptr) {
            std::fprintf(errFile, "%ld,%ld,%ld,0x%s,0b%s,0x%s,0b%s\n", i,
                         static_cast<long>(row), static_cast<long>(col), baseHex.data(), baseBits.data(),
                         curHex.data(), curBits.data());
        }
        diffCount++;
        if (printed < kMaxDiffPrint) {
            printf("  diff[%ld]: idx=%ld (row=%ld, col=%ld): baseline=0x%s(0b%s) current=0x%s(0b%s)\n",
                   static_cast<long>(printed), i, static_cast<long>(row), static_cast<long>(col),
                   baseHex.data(), baseBits.data(), curHex.data(), curBits.data());
            printed++;
        }
    }
    if (diffCount > kMaxDiffPrint) {
        printf("  ... and %ld more inconsistent elements (not printed)\n",
               static_cast<long>(diffCount - kMaxDiffPrint));
    }
    if (errFile != nullptr) {
        std::fprintf(errFile, "# case_id=%d(%s) iter=%ld, total inconsistent elements = %ld\n\n",
                     caseIdGlobal, cfg.name, static_cast<long>(iter), static_cast<long>(diffCount));
        (void)std::fclose(errFile);
    }
    printf("  all %ld inconsistent elements written to %s\n", static_cast<long>(diffCount), kErrLogPath);
    printf("iter %03ld: FAIL, inconsistent element count = %ld\n", static_cast<long>(iter),
           static_cast<long>(diffCount));
    return false;
}

/* ------------------------- 主流程 ------------------------- */
int main(int argc, char* argv[])
{
    /* 参数解析: -d <device_id> / -c <case_id> / --fail-fast, 均可选, 默认 kDeviceId / case 0 / 关闭 */
    int32_t deviceId = kDeviceId;
    bool failFast = false; // --fail-fast: 比对发现首个 FAIL 即停止剩余轮次(用于快速排除复现核)
    for (int i = 1; i < argc; i++) {
        if ((std::strcmp(argv[i], "-d") == 0 || std::strcmp(argv[i], "--device") == 0) && i + 1 < argc) {
            char* end = nullptr;
            long val = std::strtol(argv[i + 1], &end, 10);
            CHECK_RET(end != nullptr && *end == '\0' && val >= 0, return -1,
                      "invalid device id: %s (expected a non-negative integer)", argv[i + 1]);
            deviceId = static_cast<int32_t>(val);
            i++;
        } else if ((std::strcmp(argv[i], "-c") == 0 || std::strcmp(argv[i], "--case") == 0) && i + 1 < argc) {
            char* end = nullptr;
            long val = std::strtol(argv[i + 1], &end, 10);
            CHECK_RET(end != nullptr && *end == '\0' && val >= 0 && val < kCaseCount, return -1,
                      "invalid case id: %s (supported cases: 0..%d)", argv[i + 1], kCaseCount - 1);
            caseIdGlobal = static_cast<int32_t>(val);
            i++;
        } else if (std::strcmp(argv[i], "--fail-fast") == 0) {
            failFast = true; // 开关型参数, 不带值
        } else {
            CHECK_RET(false, return -1,
                      "unknown or incomplete argument: %s\nusage: %s [-d <device_id>] [-c <case_id>] [--fail-fast]",
                      argv[i], argv[0]);
            return -1;
        }
    }
    const CaseConfig& cfg = kCaseTable[caseIdGlobal];

    /* 按 case 配置推导运行期规模 */
    const int64_t rows = cfg.shape[0];
    const int64_t cols = cfg.shape[1];
    const int64_t numEl = rows * cols;
    const size_t elemBytes = DTypeBytes(cfg.dtype);
    const size_t bytes = static_cast<size_t>(numEl) * elemBytes;

    (void)std::remove(kErrLogPath); // 清理上次运行残留的 err.log, 全 PASS 时本次运行不生成该文件
    printf("[INFO] SoftmaxAndAll stress case start, case_id=%d(%s)\n", caseIdGlobal, cfg.name);
    printf("[INFO] device=%d, loop=%ld, softmax dim=%d, dtype=%s, shape=(%ld,%ld), elems=%ld (%.2f MB per tensor, "
           "%zu bytes/element)\n",
           static_cast<int>(deviceId), static_cast<long>(kLoopCount), SOFTMAX_DIM, DTypeName(cfg.dtype),
           static_cast<long>(rows), static_cast<long>(cols), static_cast<long>(numEl),
           bytes / (1024.0 * 1024.0), elemBytes);
    printf("[INFO] input dist: %s(%.2f, %.2f), seeds: softmax=42, all=2026\n",
           cfg.pattern == PATTERN_GAUSSIAN ? "gaussian(mean,stddev)" : "uniform(lo,hi)", cfg.distLo, cfg.distHi);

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
    ret = aclrtMalloc(&smInDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc smIn failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&smOutDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc smOut failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&allInDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc allIn failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&allOutDev, static_cast<size_t>(cols) * sizeof(uint8_t),
                      ACL_MEM_MALLOC_HUGE_FIRST); // all 输出为 (1, cols) bool
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc allOut failed, ret=%d", static_cast<int>(ret));

    /* 3. host 侧按 case 分布构造输入数据并下发到 device(固定种子, 逐位一致) */
    std::vector<uint8_t> smInHost(bytes);
    GenRandomData(cfg.dtype, cfg.pattern, smInHost, numEl, cfg.distLo, cfg.distHi, 42UL);
    std::vector<uint8_t> allInHost(bytes);
    GenRandomData(cfg.dtype, cfg.pattern, allInHost, numEl, cfg.distLo, cfg.distHi, 2026UL);
    ret = aclrtMemcpy(smInDev, bytes, smInHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy smIn H2D failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMemcpy(allInDev, bytes, allInHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy allIn H2D failed, ret=%d", static_cast<int>(ret));
    smInHost.clear();
    smInHost.shrink_to_fit();
    allInHost.clear();
    allInHost.shrink_to_fit();

    /* 4. 创建 aclTensor 描述(全程复用, 与 executor 生命周期无关) */
    aclDataType aclDtype = AclDType(cfg.dtype);
    aclTensor* smInTensor = CreateTensor(smInDev, cfg.shape, 2, aclDtype, ACL_FORMAT_ND);
    aclTensor* smOutTensor = CreateTensor(smOutDev, cfg.shape, 2, aclDtype, ACL_FORMAT_ND);
    aclTensor* allInTensor = CreateTensor(allInDev, cfg.shape, 2, aclDtype, ACL_FORMAT_ND);
    CHECK_RET(smInTensor != nullptr && smOutTensor != nullptr && allInTensor != nullptr, return -1,
              "create aclTensor failed");

    // all 输出: dim={0}, keepdim=true -> 仅对第 0 维(rows)归约, shape {1, cols}, dtype bool
    const int64_t allOutShape[2] = {1, cols};
    aclTensor* allOutTensor = CreateTensor(allOutDev, allOutShape, 2, ACL_BOOL, ACL_FORMAT_ND);
    CHECK_RET(allOutTensor != nullptr, return -1, "create allOut aclTensor failed");
    const int64_t allDims[] = {0};
    aclIntArray* allDimArray = aclCreateIntArray(allDims, 1);
    CHECK_RET(allDimArray != nullptr, return -1, "aclCreateIntArray failed");

    /* 5. host 侧基线与当前轮结果缓冲(按 dtype 字节宽度) */
    std::vector<uint8_t> baseline(bytes);
    std::vector<uint8_t> current(bytes);

    /* 6. 循环执行: 双流并发, 首轮 dump 基线, 之后逐轮比对 */
    void* wsSoftmax = nullptr;
    size_t wsSoftmaxAlloc = 0;
    void* wsAll = nullptr;
    size_t wsAllAlloc = 0;
    bool allPass = true;
    bool loopCompleted = false; // 循环是否完整执行(中途出错 goto CLEANUP 时保持 false, 最终按 FAIL 退出)
    int64_t executedIters = 0;  // 实际执行的迭代轮数(fail-fast 提前结束时 < kLoopCount)
    std::vector<int64_t> failedIters;

    for (int64_t iter = 0; iter < kLoopCount; iter++) {
        executedIters++;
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
        ret = aclrtMemcpy(current.data(), bytes, smOutDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld dump softmax result D2H failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.5 首轮保存基线; 后续轮次与基线比对 */
        if (iter == 0) {
            baseline = current;
            PrintTimestamp();
            printf("iter %03ld: baseline dumped (first execution result)\n", static_cast<long>(iter));
            continue;
        }
        if (CompareWithBaseline(iter, cfg, current, baseline, numEl, elemBytes)) {
            PrintTimestamp();
            printf("iter %03ld: PASS\n", static_cast<long>(iter));
        } else {
            allPass = false;
            failedIters.push_back(iter);
            if (failFast) {
                printf("[FAIL-FAST] iter %03ld: FAIL detected, stop remaining %ld iterations\n",
                       static_cast<long>(iter), static_cast<long>(kLoopCount - iter - 1));
                break; // 提前结束, 仍输出 FINAL: FAIL 并按退出码 1 退出
            }
        }
    }

    loopCompleted = true;

    /* 7. 汇总输出 */
    printf(" ============================= RESULT =============================\n");
    if (allPass) {
        printf(" FINAL: PASS, case_id=%d(%s), %ld iterations executed, %ld compared with baseline, all consistent\n",
               caseIdGlobal, cfg.name, static_cast<long>(kLoopCount), static_cast<long>(kLoopCount - 1));
    } else {
        printf(" FINAL: FAIL, case_id=%d(%s), %ld/%ld iterations executed%s, failed iters:", caseIdGlobal, cfg.name,
               static_cast<long>(executedIters), static_cast<long>(kLoopCount), failFast ? " (fail-fast)" : "");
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
