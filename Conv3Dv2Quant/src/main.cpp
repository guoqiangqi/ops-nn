/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*
 * Conv3Dv2Quant 一致性验证用例(int8 反量化 conv3dv2, 多 case, NDHWC 输出):
 *   1. 单 stream 以 aclnn 直调方式执行 aclnnQuantConvolution / aclnnQuantConvolutionWeightNz(FZ3D 权重 case);
 *   2. 场景为 x/filter int8 + bias/scale 浮点 + 反量化输出 fp16/bf16, 输出 tensor 按 NDHWC 布局构造,
 *      与 Conv3DV2 内核原生输出布局一致(需 aclnnQuantConvolution 支持 NDHWC 输出的 CANN/libopapi 版本);
 *   3. 循环执行 100 次, 首轮 dump 结果作为基线, 后续每轮与基线做位级比对;
 *   4. 全部一致输出 PASS, 任一轮不一致输出 FAIL 并给出不一致数值的 NDHWC 坐标(全部条目落盘 err.log).
 * 用例选择: 命令行参数 -c <case_id>, 默认 case 0; 各 case 的 shape/dtype/卷积属性取自
 *           ST 用例文件 ttk_kernel_conv3d_int8_dequant.csv(kernel 级 conv3dv2 int8 反量化用例).
 * 权重布局: case0~4 权重为 NCDHW; case5 权重按 FRACTAL_Z_3D 布局(存储 shape 为 4 维 (D*C1*H*W, N1, 16, 32),
 *           host 侧重排后经 aclCreateTensor + SetViewFormat/SetOriginalFormat/SetOriginalShape 构造,
 *           走 aclnnQuantConvolutionWeightNz 接口, 构造方式与官方文档 aclnnQuantConvolutionWeightNz.md 示例一致.
 * 数据生成: x/weight 为 [-8,8] 均匀分布 int8, bias 为 U(-1,1), scale 为 U(0.001,0.25), 固定随机种子逐位一致.
 * 比对方式: 按输出 dtype 字节宽度的位级(bitwise)比对, 不做数值容差.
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
#include "aclnn/opdev/common_types.h"
#include "aclnnop/aclnn_npu_format_cast.h"
#include "aclnn_quant_convolution.h"

/* aclnn/opdev/common_types.h 中已定义同名宏, 需先取消定义, 避免宏重定义告警 */
#undef CHECK_RET

/* ------------------------- 可配置参数 ------------------------- */
static constexpr int32_t kDeviceId = 0;      // 使用的设备号(默认值, 可被 -d 命令行选项覆盖)
static constexpr int64_t kLoopCount = 100;   // 循环执行次数
static constexpr int64_t kMaxDiffPrint = 10; // FAIL 时终端最多打印的不一致条目数(全部条目另写入 err.log)
static const char* kErrLogPath = "err.log";  // FAIL 时所有不一致条目的落盘文件(相对运行目录, 每次运行前清空)

/* ------------------------- dtype 与 case 定义 ------------------------- */
/* bias 数据类型(x/filter 恒为 int8, scale 恒为 float32) */
enum CaseBiasDType : int32_t {
    BIAS_FLOAT32 = 0,
    BIAS_FLOAT16,
    BIAS_BFLOAT16,
};

/* 反量化输出数据类型 */
enum CaseOutDType : int32_t {
    OUT_FLOAT16 = 0,
    OUT_BFLOAT16,
};

/* 权重布局: NCDHW 普通 5 维, 或 FRACTAL_Z_3D 走 aclnnQuantConvolutionWeightNz 接口 */
enum CaseWeightKind : int32_t {
    WK_NCDHW = 0,
    WK_FRACTAL_Z_3D,
};

/*
 * 用例配置表条目(kCaseTable 元素)的字段定义, 每个条目完整描述一个用例的输入输出规格:
 *   name      : case 名称(与 ttk_kernel_conv3d_int8_dequant.csv 中 testcase_name 对应);
 *   biasDtype : bias 数据类型(float32/float16/bfloat16), x/filter 恒为 int8, scale 恒为 float32;
 *   outDtype  : 反量化输出数据类型(float16/bfloat16);
 *   weightKind: 权重布局(NCDHW / FRACTAL_Z_3D, 后者走 aclnnQuantConvolutionWeightNz);
 *   inShape   : 输入 x 的 shape, 按 NCDHW 五维 (N, C, D, H, W);
 *   wShape    : 权重 filter 的原始 shape, 五维 (outC, inC/groups, kD, kH, kW);
 *   outShape  : 输出 y 的 shape, 按 NDHWC 五维 (N, D, H, W, C), 须与卷积属性推导结果一致;
 *   strides   : 卷积步长 (sD, sH, sW);
 *   dilations : 空洞卷积膨胀率 (dD, dH, dW);
 *   pads      : 各维对称 padding (pD, pH, pW);
 * 数据生成固定随机种子: x=42, weight=2026, bias=7, scale=2027, 每次运行逐位一致.
 */
struct CaseConfig {
    const char* name;
    CaseBiasDType biasDtype;
    CaseOutDType outDtype;
    CaseWeightKind weightKind;
    int64_t inShape[5];
    int64_t wShape[5];
    int64_t outShape[5];
    int64_t strides[3];
    int64_t dilations[3];
    int64_t pads[3];
};

/* 用例配置表: 与 ttk_kernel_conv3d_int8_dequant.csv 的 6 条用例一一对应, -c <case_id> 按下标选择(从 0 起) */
static const CaseConfig kCaseTable[] = {
    /* ---- case 0: int8 -> fp16, bias fp32, NCDHW 权重 ---- */
    {
        "int8_fp16_biasf32",              /* name: 对应 CSV 用例 ttk_kernel_conv3dv2_st_int8_fp16_biasf32 */
        BIAS_FLOAT32,                     /* biasDtype */
        OUT_FLOAT16,                      /* outDtype */
        WK_NCDHW,                         /* weightKind */
        {2, 64, 8, 14, 14},               /* inShape: x (N,C,D,H,W) */
        {32, 64, 3, 3, 3},                /* wShape: filter (outC,inC,kD,kH,kW) */
        {2, 8, 14, 14, 32},               /* outShape: y (N,D,H,W,C) NDHWC */
        {1, 1, 1},                        /* strides */
        {1, 1, 1},                        /* dilations */
        {1, 1, 1},                        /* pads */
    },
    /* ---- case 1: int8 -> bf16, bias fp32 ---- */
    {
        "int8_bf16_biasf32",              /* name: 对应 CSV 用例 ttk_kernel_conv3dv2_st_int8_bf16_biasf32 */
        BIAS_FLOAT32,
        OUT_BFLOAT16,
        WK_NCDHW,
        {4, 32, 6, 8, 8},
        {16, 32, 3, 3, 3},
        {4, 6, 8, 8, 16},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
    },
    /* ---- case 2: int8 -> fp16, bias fp16, 无 padding ---- */
    {
        "int8_fp16_biasf16",              /* name: 对应 CSV 用例 ttk_kernel_conv3dv2_st_int8_fp16_biasf16 */
        BIAS_FLOAT16,
        OUT_FLOAT16,
        WK_NCDHW,
        {1, 128, 5, 16, 16},
        {64, 128, 1, 3, 3},
        {1, 5, 14, 14, 64},
        {1, 1, 1},
        {1, 1, 1},
        {0, 0, 0},
    },
    /* ---- case 3: int8 -> fp16, 步长 2 ---- */
    {
        "int8_fp16_stride2",              /* name: 对应 CSV 用例 ttk_kernel_conv3dv2_st_int8_fp16_stride2 */
        BIAS_FLOAT32,
        OUT_FLOAT16,
        WK_NCDHW,
        {2, 96, 9, 28, 28},
        {48, 96, 3, 3, 3},
        {2, 5, 14, 14, 48},
        {2, 2, 2},
        {1, 1, 1},
        {1, 1, 1},
    },
    /* ---- case 4: int8 -> bf16, bias bf16, 空洞卷积 (dD,dH,dW)=(2,2,1) ---- */
    {
        "int8_bf16_dilation",             /* name: 对应 CSV 用例 ttk_kernel_conv3dv2_st_int8_bf16_dilation */
        BIAS_BFLOAT16,
        OUT_BFLOAT16,
        WK_NCDHW,
        {1, 64, 10, 16, 16},
        {16, 64, 3, 3, 3},
        {1, 10, 14, 16, 16},
        {1, 1, 1},
        {2, 2, 1},
        {1, 1, 1},
    },
    /* ---- case 5: int8 -> fp16, FRACTAL_Z_3D 权重(存储 shape (54,3,16,32)), 走 WeightNz 接口 ---- */
    {
        "int8_fz3d_fp16",                 /* name: 对应 CSV 用例 ttk_kernel_conv3dv2_st_fz3d_fp16 */
        BIAS_FLOAT32,
        OUT_FLOAT16,
        WK_FRACTAL_Z_3D,
        {2, 64, 6, 32, 32},
        {48, 64, 3, 3, 3},
        {2, 6, 32, 32, 48},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
    },
};
static constexpr int32_t kCaseCount = static_cast<int32_t>(sizeof(kCaseTable) / sizeof(kCaseTable[0]));

static int32_t caseIdGlobal = 0; // 当前 case 编号(由 -c 参数解析, err.log 头部标识用)

/* 其余卷积属性: 各 case 保持固定(groups=1, 非转置卷积, offsetx=0, roundMode=nullptr, offset 不支持) */
static constexpr int64_t kGroups = 1;
static constexpr bool kTransposed = false;
static constexpr int32_t kOffsetX = 0;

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

/* ------------------------- 时间戳工具(格式与 aximrd 监控日志对齐) ------------------------- */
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
static const char* BiasDTypeName(CaseBiasDType t)
{
    switch (t) {
        case BIAS_FLOAT32: return "float32";
        case BIAS_FLOAT16: return "float16";
        case BIAS_BFLOAT16: return "bfloat16";
    }
    return "unknown";
}

static aclDataType AclBiasDType(CaseBiasDType t)
{
    switch (t) {
        case BIAS_FLOAT32: return ACL_FLOAT;
        case BIAS_FLOAT16: return ACL_FLOAT16;
        case BIAS_BFLOAT16: return ACL_BF16;
    }
    return ACL_FLOAT;
}

static size_t BiasDTypeBytes(CaseBiasDType t)
{
    switch (t) {
        case BIAS_FLOAT32: return 4;
        case BIAS_FLOAT16: return 2;
        case BIAS_BFLOAT16: return 2;
    }
    return 4;
}

static const char* OutDTypeName(CaseOutDType t)
{
    switch (t) {
        case OUT_FLOAT16: return "float16";
        case OUT_BFLOAT16: return "bfloat16";
    }
    return "unknown";
}

static aclDataType AclOutDType(CaseOutDType t)
{
    switch (t) {
        case OUT_FLOAT16: return ACL_FLOAT16;
        case OUT_BFLOAT16: return ACL_BF16;
    }
    return ACL_FLOAT16;
}

static size_t OutDTypeBytes(CaseOutDType t)
{
    switch (t) {
        case OUT_FLOAT16: return 2;
        case OUT_BFLOAT16: return 2;
    }
    return 2;
}

/* 将一个 float 数值按浮点 dtype 打包为字节模式(用于 bias 生成) */
static void GenFloatBytes(CaseBiasDType t, float v, uint8_t* out)
{
    switch (t) {
        case BIAS_FLOAT32: {
            std::memcpy(out, &v, sizeof(v));
            return;
        }
        case BIAS_FLOAT16: {
            op::fp16_t h(v);
            uint16_t bits = h.val;
            std::memcpy(out, &bits, sizeof(bits));
            return;
        }
        case BIAS_BFLOAT16: {
            op::bfloat16 bf(v);
            std::memcpy(out, &bf.value, sizeof(bf.value));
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

/* ------------------------- 随机数据生成(固定种子, 逐位一致) ------------------------- */
/* int8 均匀分布 [lo, hi](用于 x/weight) */
static void GenRandomInt8(std::vector<int8_t>& dst, int64_t numEl, int lo, int hi, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    for (int64_t i = 0; i < numEl; i++) {
        dst[static_cast<size_t>(i)] = static_cast<int8_t>(dist(rng));
    }
}

/* 浮点均匀分布 U(lo, hi), 按指定 dtype 打包(用于 bias) */
static void GenRandomFloat(CaseBiasDType dtype, std::vector<uint8_t>& dst, int64_t numEl, float lo, float hi,
                           uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    size_t eb = BiasDTypeBytes(dtype);
    for (int64_t i = 0; i < numEl; i++) {
        GenFloatBytes(dtype, dist(rng), dst.data() + static_cast<size_t>(i) * eb);
    }
}

/* fp32 均匀分布 U(lo, hi)(用于 scale) */
static void GenRandomFp32(std::vector<float>& dst, int64_t numEl, float lo, float hi, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (int64_t i = 0; i < numEl; i++) {
        dst[static_cast<size_t>(i)] = dist(rng);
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

/*
 * 构造 FRACTAL_Z_3D 布局的权重 aclTensor(构造方式与官方文档 aclnnQuantConvolutionWeightNz.md 示例一致):
 *   1. 先按 NCDHW 建 5 维普通权重 tensor, 调 aclnnNpuFormatCastCalculateSizeAndFormat 获取 FZ3D 目标存储 shape;
 *   2. host 侧将 NCDHW 数据重排为 FZ3D 布局 (D*C1*H*W, N1, N0=16, C0=32), 对齐部分补 0;
 *   3. aclCreateTensor 以 FZ3D 格式创建(viewShape 仍传 5 维 NCDHW shape, storageShape 传 4 维 FZ3D shape),
 *      再通过 SetViewFormat/SetOriginalFormat/SetOriginalShape 将视图/原始信息改回 NCDHW,
 *      算子才能正确解析 weight 的 N/C/D/H/W 轴信息.
 */
static aclnnStatus CreateFz3dWeightTensor(const int64_t* wShape, const std::vector<int8_t>& wHost,
                                          void* wNzDev, aclTensor** wNzTensor)
{
    /* 1. NCDHW 普通权重 tensor 仅用于目标 shape/format 计算(数据无需真实) */
    void* wPlainDev = nullptr;
    aclError ret = aclrtMalloc(&wPlainDev, wHost.size(), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ACLNN_ERR_PARAM_INVALID, "malloc plain weight for calc failed, ret=%d",
              static_cast<int>(ret));
    (void)aclrtMemcpy(wPlainDev, wHost.size(), wHost.data(), wHost.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclTensor* wPlainTensor = CreateTensor(wPlainDev, wShape, 5, ACL_INT8, ACL_FORMAT_NCDHW);
    CHECK_RET(wPlainTensor != nullptr, aclrtFree(wPlainDev); return ACLNN_ERR_PARAM_INVALID,
              "create plain weight tensor failed");

    int64_t* dstShape = nullptr;
    uint64_t dstShapeSize = 0;
    int actualFormat = 0;
    aclnnStatus st = aclnnNpuFormatCastCalculateSizeAndFormat(wPlainTensor, ACL_FRACTAL_Z_3D, -1, &dstShape,
                                                              &dstShapeSize, &actualFormat);
    (void)aclDestroyTensor(wPlainTensor);
    (void)aclrtFree(wPlainDev);
    CHECK_RET(st == ACLNN_SUCCESS && dstShape != nullptr && dstShapeSize == 4, return st,
              "aclnnNpuFormatCastCalculateSizeAndFormat failed, ret=%d, dstShapeSize=%lu",
              static_cast<int>(st), static_cast<unsigned long>(dstShapeSize));

    /* 2. host 侧重排: dim0 = ((d * c1 + ci / c0) * kH + h) * kW + w;
     *                 dstIdx = ((dim0 * n1 + co / n0) * n0 + co % n0) * c0 + ci % c0 */
    const int64_t cOut = wShape[0];
    const int64_t cIn = wShape[1];
    const int64_t kD = wShape[2];
    const int64_t kH = wShape[3];
    const int64_t kW = wShape[4];
    const int64_t c1 = dstShape[0] / (kD * kH * kW);
    const int64_t n1 = dstShape[1];
    const int64_t n0 = dstShape[2];
    const int64_t c0 = dstShape[3];
    const int64_t storageNumEl = dstShape[0] * dstShape[1] * dstShape[2] * dstShape[3];
    std::vector<int8_t> wNzHost(static_cast<size_t>(storageNumEl), 0);
    for (int64_t co = 0; co < cOut; co++) {
        for (int64_t ci = 0; ci < cIn; ci++) {
            for (int64_t d = 0; d < kD; d++) {
                for (int64_t h = 0; h < kH; h++) {
                    for (int64_t w = 0; w < kW; w++) {
                        int64_t dim0 = ((d * c1 + ci / c0) * kH + h) * kW + w;
                        int64_t dstIdx = ((dim0 * n1 + co / n0) * n0 + co % n0) * c0 + ci % c0;
                        wNzHost[static_cast<size_t>(dstIdx)] = wHost[static_cast<size_t>((((co * cIn + ci) * kD + d) * kH + h) * kW + w)];
                    }
                }
            }
        }
    }
    ret = aclrtMemcpy(wNzDev, static_cast<size_t>(storageNumEl), wNzHost.data(), wNzHost.size(),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ACLNN_ERR_PARAM_INVALID, "copy fz3d weight H2D failed, ret=%d",
              static_cast<int>(ret));

    /* 3. 以 FZ3D 格式创建 tensor(viewShape 传 5 维 NCDHW, storageShape 传 4 维 FZ3D), 再把视图信息改回 NCDHW */
    std::vector<int64_t> strides(5, 1);
    for (int64_t i = 3; i >= 0; i--) {
        strides[static_cast<size_t>(i)] = wShape[i + 1] * strides[static_cast<size_t>(i + 1)];
    }
    *wNzTensor = aclCreateTensor(wShape, 5, ACL_INT8, strides.data(), 0, ACL_FRACTAL_Z_3D, dstShape, dstShapeSize,
                                 wNzDev);
    CHECK_RET(*wNzTensor != nullptr, return ACLNN_ERR_PARAM_INVALID, "create fz3d weight tensor failed");
    op::Shape wNcdhwShape = {wShape[0], wShape[1], wShape[2], wShape[3], wShape[4]};
    (*wNzTensor)->SetViewFormat(op::Format::FORMAT_NCDHW);
    (*wNzTensor)->SetOriginalFormat(op::Format::FORMAT_NCDHW);
    (*wNzTensor)->SetOriginalShape(wNcdhwShape);
    return ACLNN_SUCCESS;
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

/* ------------------------- 比对与结果输出(按输出 dtype 字节宽度的位级比对, NDHWC 坐标) ------------------------- */
static bool CompareWithBaseline(int64_t iter, const CaseConfig& cfg, const std::vector<uint8_t>& current,
                                const std::vector<uint8_t>& baseline, int64_t numEl, size_t elemBytes)
{
    size_t bytes = static_cast<size_t>(numEl) * elemBytes;
    if (std::memcmp(current.data(), baseline.data(), bytes) == 0) {
        return true;
    }

    /* NDHWC 五维分解(outShape = {N, D, H, W, C}) */
    const int64_t outN = cfg.outShape[0];
    const int64_t outD = cfg.outShape[1];
    const int64_t outH = cfg.outShape[2];
    const int64_t outW = cfg.outShape[3];
    const int64_t outC = cfg.outShape[4];
    const int64_t planeDHW = outD * outH * outW;
    const int64_t planeHW = outH * outW;
    const int64_t planeCDHW = outC * planeDHW;

    FILE* errFile = std::fopen(kErrLogPath, "a");
    if (errFile != nullptr) {
        (void)std::setvbuf(errFile, nullptr, _IOFBF, 1 << 20); // 1MB 写缓冲, 支撑大量 diff 条目
        std::fprintf(errFile,
                     "# case_id=%d(%s) iter=%ld, columns: idx,n,d,h,w,c,baseline_hex,baseline_bits,current_hex,"
                     "current_bits (dtype=%s, %zu bytes/element, NDHWC layout)\n",
                     caseIdGlobal, cfg.name, static_cast<long>(iter), OutDTypeName(cfg.outDtype), elemBytes);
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
        /* 线性 idx -> NDHWC (n,d,h,w,c): 逐层取商与余, 每层除基为该维以下的元素总数 */
        int64_t n = i / planeCDHW;
        int64_t rem = i % planeCDHW;
        int64_t d = rem / (outC * planeHW);
        rem = rem % (outC * planeHW);
        int64_t h = rem / (outC * outW);
        rem = rem % (outC * outW);
        int64_t w = rem / outC;
        int64_t c = rem % outC;
        BytesToHexStr(base, elemBytes, baseHex.data());
        BytesToHexStr(cur, elemBytes, curHex.data());
        BytesToBitStr(base, elemBytes, baseBits.data());
        BytesToBitStr(cur, elemBytes, curBits.data());
        if (errFile != nullptr) {
            std::fprintf(errFile, "%ld,%ld,%ld,%ld,%ld,%ld,0x%s,0b%s,0x%s,0b%s\n", i,
                         static_cast<long>(n), static_cast<long>(d), static_cast<long>(h), static_cast<long>(w),
                         static_cast<long>(c), baseHex.data(), baseBits.data(), curHex.data(), curBits.data());
        }
        diffCount++;
        if (printed < kMaxDiffPrint) {
            printf("  diff[%ld]: idx=%ld (n=%ld, d=%ld, h=%ld, w=%ld, c=%ld): baseline=0x%s(0b%s) current=0x%s(0b%s)\n",
                   static_cast<long>(printed), i, static_cast<long>(n), static_cast<long>(d), static_cast<long>(h),
                   static_cast<long>(w), static_cast<long>(c), baseHex.data(), baseBits.data(), curHex.data(),
                   curBits.data());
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
    const int64_t outC = cfg.wShape[0];
    int64_t inNumEl = 1;
    int64_t wNumEl = 1;
    int64_t outNumEl = 1;
    for (int d = 0; d < 5; d++) {
        inNumEl *= cfg.inShape[d];
        wNumEl *= cfg.wShape[d];
        outNumEl *= cfg.outShape[d];
    }
    const int64_t biasNumEl = outC;
    const int64_t scaleNumEl = outC;
    const size_t biasBytes = static_cast<size_t>(biasNumEl) * BiasDTypeBytes(cfg.biasDtype);
    const size_t scaleBytes = static_cast<size_t>(scaleNumEl) * sizeof(float);
    const size_t outBytes = static_cast<size_t>(outNumEl) * OutDTypeBytes(cfg.outDtype);

    (void)std::remove(kErrLogPath); // 清理上次运行残留的 err.log, 全 PASS 时本次运行不生成该文件
    printf("[INFO] Conv3Dv2Quant consistency case start, case_id=%d(%s)\n", caseIdGlobal, cfg.name);
    printf("[INFO] device=%d, loop=%ld, x/filter=int8, scale=float32, bias=%s, out=%s, weight=%s\n",
           static_cast<int>(deviceId), static_cast<long>(kLoopCount), BiasDTypeName(cfg.biasDtype),
           OutDTypeName(cfg.outDtype), cfg.weightKind == WK_FRACTAL_Z_3D ? "FRACTAL_Z_3D" : "NCDHW");
    printf("[INFO] x=(%ld,%ld,%ld,%ld,%ld) NCDHW, filter=(%ld,%ld,%ld,%ld,%ld), y=(%ld,%ld,%ld,%ld,%ld) NDHWC\n",
           static_cast<long>(cfg.inShape[0]), static_cast<long>(cfg.inShape[1]), static_cast<long>(cfg.inShape[2]),
           static_cast<long>(cfg.inShape[3]), static_cast<long>(cfg.inShape[4]),
           static_cast<long>(cfg.wShape[0]), static_cast<long>(cfg.wShape[1]), static_cast<long>(cfg.wShape[2]),
           static_cast<long>(cfg.wShape[3]), static_cast<long>(cfg.wShape[4]),
           static_cast<long>(cfg.outShape[0]), static_cast<long>(cfg.outShape[1]), static_cast<long>(cfg.outShape[2]),
           static_cast<long>(cfg.outShape[3]), static_cast<long>(cfg.outShape[4]));
    printf("[INFO] strides=(%ld,%ld,%ld), dilations=(%ld,%ld,%ld), pads=(%ld,%ld,%ld), groups=%ld, "
           "in=%.2f MB, out=%.2f MB\n",
           static_cast<long>(cfg.strides[0]), static_cast<long>(cfg.strides[1]), static_cast<long>(cfg.strides[2]),
           static_cast<long>(cfg.dilations[0]), static_cast<long>(cfg.dilations[1]), static_cast<long>(cfg.dilations[2]),
           static_cast<long>(cfg.pads[0]), static_cast<long>(cfg.pads[1]), static_cast<long>(cfg.pads[2]),
           static_cast<long>(kGroups), inNumEl / (1024.0 * 1024.0), outBytes / (1024.0 * 1024.0));
    printf("[INFO] dist: x/weight int8 U(-8,8), bias U(-1,1), scale U(0.001,0.25), seeds: x=42, w=2026, bias=7, "
           "scale=2027\n");

    /* 1. 初始化: device 与单 stream */
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "aclInit failed, ret=%d", static_cast<int>(ret));
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "aclrtSetDevice(%d) failed, ret=%d", static_cast<int>(deviceId),
              static_cast<int>(ret));

    aclrtStream streamConv = nullptr;
    ret = aclrtCreateStream(&streamConv);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "create streamConv failed, ret=%d", static_cast<int>(ret));

    /* 2. device 侧内存: x / weight(或 FZ3D weight) / bias / scale / output */
    void* inDev = nullptr;
    void* wDev = nullptr;
    void* wNzDev = nullptr;
    void* biasDev = nullptr;
    void* scaleDev = nullptr;
    void* outDev = nullptr;
    ret = aclrtMalloc(&inDev, static_cast<size_t>(inNumEl), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc input failed, ret=%d", static_cast<int>(ret));
    if (cfg.weightKind == WK_FRACTAL_Z_3D) {
        /* FZ3D 存储布局所需空间不小于原始元素数(对齐补 0), 预留 2 倍冗余 */
        ret = aclrtMalloc(&wNzDev, static_cast<size_t>(wNumEl * 2), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc fz3d weight failed, ret=%d", static_cast<int>(ret));
    } else {
        ret = aclrtMalloc(&wDev, static_cast<size_t>(wNumEl), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc weight failed, ret=%d", static_cast<int>(ret));
    }
    ret = aclrtMalloc(&biasDev, biasBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc bias failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&scaleDev, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc scale failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMalloc(&outDev, outBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "malloc output failed, ret=%d", static_cast<int>(ret));

    /* 3. host 侧构造输入数据并下发到 device(固定种子, 逐位一致) */
    std::vector<int8_t> inHost(static_cast<size_t>(inNumEl));
    GenRandomInt8(inHost, inNumEl, -8, 8, 42UL);
    std::vector<int8_t> wHost(static_cast<size_t>(wNumEl));
    GenRandomInt8(wHost, wNumEl, -8, 8, 2026UL);
    std::vector<uint8_t> biasHost(biasBytes);
    GenRandomFloat(cfg.biasDtype, biasHost, biasNumEl, -1.0f, 1.0f, 7UL);
    std::vector<float> scaleHost(static_cast<size_t>(scaleNumEl));
    GenRandomFp32(scaleHost, scaleNumEl, 0.001f, 0.25f, 2027UL);

    ret = aclrtMemcpy(inDev, static_cast<size_t>(inNumEl), inHost.data(), inHost.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy input H2D failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMemcpy(biasDev, biasBytes, biasHost.data(), biasHost.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy bias H2D failed, ret=%d", static_cast<int>(ret));
    ret = aclrtMemcpy(scaleDev, scaleBytes, scaleHost.data(), scaleHost.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return -1, "copy scale H2D failed, ret=%d", static_cast<int>(ret));
    if (cfg.weightKind == WK_NCDHW) {
        ret = aclrtMemcpy(wDev, static_cast<size_t>(wNumEl), wHost.data(), wHost.size(), ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, return -1, "copy weight H2D failed, ret=%d", static_cast<int>(ret));
    }

    /* 4. 创建 aclTensor 描述(全程复用, 与 executor 生命周期无关) */
    aclTensor* inTensor = CreateTensor(inDev, cfg.inShape, 5, ACL_INT8, ACL_FORMAT_NCDHW);
    aclTensor* biasTensor = CreateTensor(biasDev, &outC, 1, AclBiasDType(cfg.biasDtype), ACL_FORMAT_ND);
    aclTensor* scaleTensor = CreateTensor(scaleDev, &outC, 1, ACL_FLOAT, ACL_FORMAT_ND);
    aclTensor* outTensor = CreateTensor(outDev, cfg.outShape, 5, AclOutDType(cfg.outDtype), ACL_FORMAT_NDHWC);
    aclTensor* wTensor = nullptr;
    if (cfg.weightKind == WK_NCDHW) {
        wTensor = CreateTensor(wDev, cfg.wShape, 5, ACL_INT8, ACL_FORMAT_NCDHW);
    } else {
        aclnnStatus st = CreateFz3dWeightTensor(cfg.wShape, wHost, wNzDev, &wTensor);
        CHECK_RET(st == ACLNN_SUCCESS && wTensor != nullptr, return -1,
                  "create FRACTAL_Z_3D weight tensor failed, ret=%d", static_cast<int>(st));
    }
    CHECK_RET(inTensor != nullptr && biasTensor != nullptr && scaleTensor != nullptr && outTensor != nullptr &&
                  wTensor != nullptr,
              return -1, "create aclTensor failed");

    aclIntArray* strideArray = aclCreateIntArray(cfg.strides, 3);
    aclIntArray* dilationArray = aclCreateIntArray(cfg.dilations, 3);
    aclIntArray* paddingArray = aclCreateIntArray(cfg.pads, 3);
    CHECK_RET(strideArray != nullptr && dilationArray != nullptr && paddingArray != nullptr, return -1,
              "aclCreateIntArray failed");

    /* 5. host 侧基线与当前轮结果缓冲(按输出 dtype 字节宽度) */
    std::vector<uint8_t> baseline(outBytes);
    std::vector<uint8_t> current(outBytes);

    /* 6. 循环执行: 首轮 dump 基线, 之后逐轮比对 */
    void* wsConv = nullptr;
    size_t wsConvAlloc = 0;
    bool allPass = true;
    bool loopCompleted = false; // 循环是否完整执行(中途出错 goto CLEANUP 时保持 false, 最终按 FAIL 退出)
    int64_t executedIters = 0;  // 实际执行的迭代轮数(fail-fast 提前结束时 < kLoopCount)
    std::vector<int64_t> failedIters;

    for (int64_t iter = 0; iter < kLoopCount; iter++) {
        executedIters++;
        /* 6.1 两段式调用(每轮重建 executor): 普通权重走 aclnnQuantConvolution, FZ3D 权重走 WeightNz 接口 */
        uint64_t wsConvSize = 0;
        aclOpExecutor* convExecutor = nullptr;
        aclnnStatus convSt;
        if (cfg.weightKind == WK_FRACTAL_Z_3D) {
            convSt = aclnnQuantConvolutionWeightNzGetWorkspaceSize(inTensor, wTensor, biasTensor, scaleTensor,
                                                                   nullptr, strideArray, paddingArray, dilationArray,
                                                                   kTransposed, nullptr, kGroups, kOffsetX, nullptr,
                                                                   outTensor, &wsConvSize, &convExecutor);
        } else {
            convSt = aclnnQuantConvolutionGetWorkspaceSize(inTensor, wTensor, biasTensor, scaleTensor, nullptr,
                                                           strideArray, paddingArray, dilationArray, kTransposed,
                                                           nullptr, kGroups, kOffsetX, nullptr, outTensor,
                                                           &wsConvSize, &convExecutor);
        }
        CHECK_RET(convSt == 0 && convExecutor != nullptr, goto CLEANUP,
                  "iter %ld GetWorkspaceSize failed, ret=%d (本工程依赖 libopapi 支持 NDHWC 输出, 请确认目标环境"
                  "已部署含该能力的 CANN/算子包)",
                  static_cast<long>(iter), static_cast<int>(convSt));
        ret = EnsureWorkspace(&wsConv, &wsConvAlloc, wsConvSize);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld conv workspace failed", static_cast<long>(iter));
        if (cfg.weightKind == WK_FRACTAL_Z_3D) {
            convSt = aclnnQuantConvolutionWeightNz(wsConv, wsConvSize, convExecutor, streamConv);
        } else {
            convSt = aclnnQuantConvolution(wsConv, wsConvSize, convExecutor, streamConv);
        }
        CHECK_RET(convSt == 0, goto CLEANUP, "iter %ld aclnnQuantConvolution failed, ret=%d", static_cast<long>(iter),
                  static_cast<int>(convSt));

        /* 6.2 等待执行完成 */
        ret = aclrtSynchronizeStream(streamConv);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld sync streamConv failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.3 dump 本轮结果到 host */
        ret = aclrtMemcpy(current.data(), outBytes, outDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, goto CLEANUP, "iter %ld dump result D2H failed, ret=%d",
                  static_cast<long>(iter), static_cast<int>(ret));

        /* 6.4 首轮保存基线; 后续轮次与基线比对 */
        if (iter == 0) {
            baseline = current;
            PrintTimestamp();
            printf("iter %03ld: baseline dumped (first execution result)\n", static_cast<long>(iter));
            continue;
        }
        if (CompareWithBaseline(iter, cfg, current, baseline, outNumEl, OutDTypeBytes(cfg.outDtype))) {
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
    if (wsConv != nullptr) {
        (void)aclrtFree(wsConv);
    }
    if (strideArray != nullptr) {
        (void)aclDestroyIntArray(strideArray);
    }
    if (dilationArray != nullptr) {
        (void)aclDestroyIntArray(dilationArray);
    }
    if (paddingArray != nullptr) {
        (void)aclDestroyIntArray(paddingArray);
    }
    if (inTensor != nullptr) {
        (void)aclDestroyTensor(inTensor);
    }
    if (wTensor != nullptr) {
        (void)aclDestroyTensor(wTensor);
    }
    if (biasTensor != nullptr) {
        (void)aclDestroyTensor(biasTensor);
    }
    if (scaleTensor != nullptr) {
        (void)aclDestroyTensor(scaleTensor);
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
    if (wNzDev != nullptr) {
        (void)aclrtFree(wNzDev);
    }
    if (biasDev != nullptr) {
        (void)aclrtFree(biasDev);
    }
    if (scaleDev != nullptr) {
        (void)aclrtFree(scaleDev);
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
