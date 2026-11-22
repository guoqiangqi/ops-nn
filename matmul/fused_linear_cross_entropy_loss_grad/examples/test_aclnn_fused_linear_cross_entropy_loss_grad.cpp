/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/* ============================================================================
 * aclnnFusedLinearCrossEntropyLossGrad 调用示例（Ascend 950PR/950DT，A5）
 *
 * 词汇表并行交叉熵损失反向算子，一次调用产出叶子节点 input 与 weight 的梯度：
 *   inputGradOut  = U · weight   （[BT,H]）
 *   weightGradOut = U^T · input  （[V,H]）
 *   U[i,j] = (P[i,j] - 1{j==maskedTarget[i]}·(1-targetMaskBit[i]))·grad[i]
 *   （先 one-hot 减法、后整行乘 grad——库上权威乘序；减项随行乘 grad）
 *   P 为 softmax 中间量，来源由模式决定：
 *     - 高性能模式：softmaxOptional 非 nullptr，直接消费上游 softmax；
 *     - 省显存模式：softmaxOptional 为 nullptr，由 logitsMaxOptional /
 *       sumExpLogitsOptional（全局 all-reduce 结果）重算 logits 重建 softmax。
 *   两模式在相同数学输入下输出等价，本示例共用同一份 CPU FP64 golden 校验。
 *
 * 接口形态：8 输入 + 1 属性 + 2 输出
 *   输入：grad / input / weight / targetMask / maskedTarget / logitsMaxOptional /
 *         sumExpLogitsOptional / softmaxOptional
 *   属性：labelSmoothing（float，目前仅支持 0）
 *   输出：inputGradOut / weightGradOut
 *
 * 数据构造：模拟 2 卡词汇表并行场景，本卡分片 [0, V)，全局词表 [0, 2V)，
 *   部分样本目标词落在其它卡（targetMask 对应 bit=1，本卡不做 one-hot 减 1）。
 *   dtype 组合：input/weight/输出 BFLOAT16（FLOAT16 同理），maskedTarget INT32（INT64 同理）。
 *
 * 编译运行：见 examples/CMakeLists.txt 与 examples/run.sh（需已安装本算子 run 包）。
 * ========================================================================== */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"

#define CHECK_RET(cond, return_expr) \
    do {                              \
        if (!(cond)) {                \
            return_expr;              \
        }                             \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

/* ------------------------------- 基础工具 ------------------------------- */

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream *stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

/* BF16 与 FP32 的位级互转（host 侧无原生 bfloat16 类型，用 uint16_t 存储位模式） */
uint16_t FloatToBf16Bits(float f)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1;
    uint32_t rounding = 0x7FFF + lsb; // round-to-nearest-even
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

float Bf16BitsToFloat(uint16_t v)
{
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

/* ------------------------- 示例数据与 golden 构造 ------------------------- */

struct HostInputs {
    int64_t BT = 0;  // 样本 token 数（grad 长度 = input 第 1 维）
    int64_t V = 0;   // 本卡词汇表分片大小（weight 第 1 维，V >= 128）
    int64_t H = 0;   // 隐藏层大小（input 第 2 维 = weight 第 2 维）
    std::vector<float> grad;             // [BT]        FLOAT32
    std::vector<uint16_t> input;         // [BT,H]      BFLOAT16 位模式
    std::vector<uint16_t> weight;        // [V,H]       BFLOAT16 位模式
    std::vector<uint8_t> targetMask;      // [(BT+7)/8]  UINT8 位图（LSB-first，bit=1 表示越出本卡分片）
    std::vector<int32_t> maskedTarget;   // [BT]        INT32（范围内 = target，越界 = 0）
    std::vector<float> logitsMax;        // [BT]        FLOAT32（全局行最大值，省显存模式输入）
    std::vector<float> sumExpLogits;     // [BT]        FLOAT32（全局 exp 行和，省显存模式输入）
    std::vector<float> softmax;          // [BT,V]      FLOAT32（高性能模式输入）
    std::vector<double> goldenInputGrad;  // [BT,H]      CPU FP64 golden
    std::vector<double> goldenWeightGrad; // [V,H]       CPU FP64 golden
};

/*
 * 构造自洽的词汇表并行输入链路（模拟 2 卡 TP，本卡分片 [0, V)）：
 *   target ∈ [0, 2V)：落在 [0, V) 内为范围内样本（bit=0，在 maskedTarget 位置减 1），
 *                     落在 [V, 2V) 为越界样本（bit=1，本卡不做减 1）。
 * golden 按统一语义以 FP64 计算（与 spec.yaml / 已验收 ST golden 一致；P 为 softmax 概率，
 * one-hot 减法先行、减后整行乘 grad——减项随行乘 grad）：
 *   P[i,j] = exp(logits[i,j] - max_j) / sum_j，logits = input·weight^T
 *   U[i,j] = (P[i,j] - (bit==0 且 j==maskedTarget[i] ? 1 : 0))·grad[i]
 *   inputGrad[i,h] = Σ_j U[i,j]·weight[j,h]
 *   weightGrad[j,h] = Σ_i U[i,j]·input[i,h]
 */
void BuildHostInputs(int64_t BT, int64_t V, int64_t H, HostInputs &io)
{
    io.BT = BT;
    io.V = V;
    io.H = H;
    std::mt19937 gen(42);

    io.grad.resize(BT);
    io.input.resize(BT * H);
    io.weight.resize(V * H);
    io.maskedTarget.resize(BT);
    io.softmax.resize(BT * V);
    io.logitsMax.resize(BT);
    io.sumExpLogits.resize(BT);

    std::uniform_real_distribution<float> gradDist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> valDist(-0.5f, 0.5f);
    std::uniform_int_distribution<int64_t> targetDist(0, 2 * V - 1);
    for (int64_t i = 0; i < BT; i++) {
        io.grad[i] = gradDist(gen);
    }
    for (auto &v : io.input) {
        v = FloatToBf16Bits(valDist(gen));
    }
    for (auto &v : io.weight) {
        v = FloatToBf16Bits(valDist(gen));
    }

    // targetMask 位图（LSB-first；第 p 个 bit 为样本 p 的掩码，尾部 padding bit 置 1，
    // 与上游 aclnnFusedLinearOnlineMaxSum 的打包约定一致）
    int64_t maskBytes = (BT + 7) / 8;
    io.targetMask.assign(maskBytes, 0);
    for (int64_t i = 0; i < BT; i++) {
        int64_t target = targetDist(gen);
        bool outOfRange = (target < 0) || (target >= V);
        if (outOfRange) {
            io.targetMask[i / 8] |= static_cast<uint8_t>(1 << (i % 8));
            io.maskedTarget[i] = 0;
        } else {
            io.maskedTarget[i] = static_cast<int32_t>(target);
        }
    }
    for (int64_t p = BT; p < maskBytes * 8; p++) {
        io.targetMask[p / 8] |= static_cast<uint8_t>(1 << (p % 8));
    }

    // CPU FP64 golden（golden 必须使用 bf16 舍入后的精确输入值）
    io.goldenInputGrad.assign(BT * H, 0.0);
    io.goldenWeightGrad.assign(V * H, 0.0);
    std::vector<double> p(BT * V, 0.0);
    for (int64_t i = 0; i < BT; i++) {
        double rowMax = -1e300;
        for (int64_t j = 0; j < V; j++) {
            double s = 0.0;
            for (int64_t h = 0; h < H; h++) {
                s += static_cast<double>(Bf16BitsToFloat(io.input[i * H + h])) *
                     static_cast<double>(Bf16BitsToFloat(io.weight[j * H + h]));
            }
            p[i * V + j] = s;
            if (s > rowMax) {
                rowMax = s;
            }
        }
        double rowSum = 0.0;
        for (int64_t j = 0; j < V; j++) {
            p[i * V + j] = std::exp(p[i * V + j] - rowMax);
            rowSum += p[i * V + j];
        }
        io.logitsMax[i] = static_cast<float>(rowMax);
        io.sumExpLogits[i] = static_cast<float>(rowSum);
        bool maskBit = ((io.targetMask[i / 8] >> (i % 8)) & 1) != 0;
        int64_t maskedIdx = io.maskedTarget[i]; // 范围内样本 ∈ [0,V)，越界样本减项为 0 不参与
        maskedIdx = maskedIdx < 0 ? 0 : (maskedIdx >= V ? V - 1 : maskedIdx); // np.clip 语义
        for (int64_t j = 0; j < V; j++) {
            p[i * V + j] /= rowSum;
            io.softmax[i * V + j] = static_cast<float>(p[i * V + j]);
        }
        if (!maskBit) {
            p[i * V + maskedIdx] -= 1.0; // one-hot 先减（乘序修订：减项随行乘 grad，对齐库上权威语义）
        }
        for (int64_t j = 0; j < V; j++) {
            p[i * V + j] *= io.grad[i]; // U[i,j] = (P - onehot·(1-bit))·grad，后行乘 grad
        }
    }
    for (int64_t i = 0; i < BT; i++) {
        for (int64_t h = 0; h < H; h++) {
            double s = 0.0;
            for (int64_t j = 0; j < V; j++) {
                s += p[i * V + j] * static_cast<double>(Bf16BitsToFloat(io.weight[j * H + h]));
            }
            io.goldenInputGrad[i * H + h] = s;
        }
    }
    for (int64_t j = 0; j < V; j++) {
        for (int64_t h = 0; h < H; h++) {
            double s = 0.0;
            for (int64_t i = 0; i < BT; i++) {
                s += p[i * V + j] * static_cast<double>(Bf16BitsToFloat(io.input[i * H + h]));
            }
            io.goldenWeightGrad[j * H + h] = s;
        }
    }
}

/* ------------------------------ 精度校验 ------------------------------ */

bool VerifyOutput(const char *name, const std::vector<float> &actual, const std::vector<double> &golden,
                  double atol, double rtol, double ratioReq, double maxAbsLimit)
{
    int64_t matched = 0;
    double maxAbsErr = 0.0;
    for (size_t k = 0; k < golden.size(); k++) {
        double diff = std::fabs(static_cast<double>(actual[k]) - golden[k]);
        if (diff > maxAbsErr) {
            maxAbsErr = diff;
        }
        if (diff <= atol + rtol * std::fabs(golden[k])) {
            matched++;
        }
    }
    double ratio = static_cast<double>(matched) / static_cast<double>(golden.size());
    bool pass = (ratio >= ratioReq) && (maxAbsErr <= maxAbsLimit);
    LOG_PRINT("  %-13s: matched %ld/%zu (ratio %.4f), maxAbsErr %.6e -> %s\n", name, matched, golden.size(), ratio,
              maxAbsErr, pass ? "PASS" : "FAIL");
    return pass;
}

/* --------------------------- 单模式执行（两段式） --------------------------- */

struct DeviceBuffers {
    std::vector<void *> addrs;
    std::vector<aclTensor *> tensors;
    void *workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
};

void Cleanup(DeviceBuffers &buf)
{
    for (auto t : buf.tensors) {
        if (t != nullptr) {
            aclDestroyTensor(t);
        }
    }
    for (auto a : buf.addrs) {
        if (a != nullptr) {
            aclrtFree(a);
        }
    }
    if (buf.workspaceSize > 0 && buf.workspaceAddr != nullptr) {
        aclrtFree(buf.workspaceAddr);
    }
}

/*
 * useSoftmax=true  → 高性能模式：softmaxOptional 有效，logitsMax/sumExp 传 nullptr；
 * useSoftmax=false → 省显存模式：softmaxOptional 传 nullptr，logitsMax/sumExp 有效，
 *                    算子内部重算 input·weight^T 重建 softmax。
 * 两种模式共用同一份 CPU FP64 golden 校验（数学等价）。
 */
bool RunMode(bool useSoftmax, const HostInputs &in, aclrtStream stream)
{
    const int64_t BT = in.BT;
    const int64_t V = in.V;
    const int64_t H = in.H;
    std::vector<int64_t> gradShape = {BT};
    std::vector<int64_t> inputShape = {BT, H};
    std::vector<int64_t> weightShape = {V, H};
    std::vector<int64_t> targetMaskShape = {(BT + 7) / 8};
    std::vector<int64_t> maskedTargetShape = {BT};
    std::vector<int64_t> softmaxShape = {BT, V};
    std::vector<int64_t> inputGradOutShape = {BT, H};
    std::vector<int64_t> weightGradOutShape = {V, H};

    DeviceBuffers buf;
    float labelSmoothing = 0.0f;
    aclTensor *grad = nullptr;
    aclTensor *input = nullptr;
    aclTensor *weight = nullptr;
    aclTensor *targetMask = nullptr;
    aclTensor *maskedTarget = nullptr;
    aclTensor *logitsMaxOptional = nullptr;
    aclTensor *sumExpLogitsOptional = nullptr;
    aclTensor *softmaxOptional = nullptr;
    aclTensor *inputGradOut = nullptr;
    aclTensor *weightGradOut = nullptr;
    void *inputGradOutAddr = nullptr;
    void *weightGradOutAddr = nullptr;

    int rc = 0;
    rc |= CreateAclTensor(in.grad, gradShape, &buf.addrs.emplace_back(), aclDataType::ACL_FLOAT, &grad);
    rc |= CreateAclTensor(in.input, inputShape, &buf.addrs.emplace_back(), aclDataType::ACL_BF16, &input);
    rc |= CreateAclTensor(in.weight, weightShape, &buf.addrs.emplace_back(), aclDataType::ACL_BF16, &weight);
    rc |= CreateAclTensor(in.targetMask, targetMaskShape, &buf.addrs.emplace_back(), aclDataType::ACL_UINT8,
                          &targetMask);
    rc |= CreateAclTensor(in.maskedTarget, maskedTargetShape, &buf.addrs.emplace_back(), aclDataType::ACL_INT32,
                          &maskedTarget);
    rc |= CreateAclTensor(std::vector<uint16_t>(BT * H, 0), inputGradOutShape, &inputGradOutAddr,
                          aclDataType::ACL_BF16, &inputGradOut);
    rc |= CreateAclTensor(std::vector<uint16_t>(V * H, 0), weightGradOutShape, &weightGradOutAddr,
                          aclDataType::ACL_BF16, &weightGradOut);
    buf.addrs.push_back(inputGradOutAddr);
    buf.addrs.push_back(weightGradOutAddr);
    if (useSoftmax) {
        rc |= CreateAclTensor(in.softmax, softmaxShape, &buf.addrs.emplace_back(), aclDataType::ACL_FLOAT,
                              &softmaxOptional);
    } else {
        rc |= CreateAclTensor(in.logitsMax, maskedTargetShape, &buf.addrs.emplace_back(), aclDataType::ACL_FLOAT,
                              &logitsMaxOptional);
        rc |= CreateAclTensor(in.sumExpLogits, maskedTargetShape, &buf.addrs.emplace_back(),
                              aclDataType::ACL_FLOAT, &sumExpLogitsOptional);
    }
    buf.tensors = {grad,          input,           weight,        targetMask,     maskedTarget,
                   logitsMaxOptional, sumExpLogitsOptional, softmaxOptional, inputGradOut, weightGradOut};
    if (rc != 0) {
        LOG_PRINT("create acl tensors failed. ERROR: %d\n", rc);
        Cleanup(buf);
        return false;
    }

    // 第一段：获取 workspace 大小与执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(grad, input, weight, targetMask, maskedTarget,
                                                                     labelSmoothing, logitsMaxOptional,
                                                                     sumExpLogitsOptional, softmaxOptional,
                                                                     inputGradOut, weightGradOut, &workspaceSize,
                                                                     &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              Cleanup(buf); return false);
    LOG_PRINT("  GetWorkspaceSize: ret=%d, workspaceSize=%lu bytes\n", ret, workspaceSize);

    // 分配 workspace 并执行第二段
    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); Cleanup(buf);
                  return false);
        buf.workspaceAddr = workspaceAddr;
        buf.workspaceSize = workspaceSize;
    }
    ret = aclnnFusedLinearCrossEntropyLossGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedLinearCrossEntropyLossGrad failed. ERROR: %d\n", ret);
              Cleanup(buf); return false);
    LOG_PRINT("  aclnn execute: ret=%d\n", ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); Cleanup(buf);
              return false);

    // 拷回输出并做精度校验（BFLOAT16 混合容差：atol=rtol=2^-6，ratio>=0.99，maxAbsErr<=1.0）
    std::vector<uint16_t> inputGradHost(BT * H);
    std::vector<uint16_t> weightGradHost(V * H);
    ret = aclrtMemcpy(inputGradHost.data(), inputGradHost.size() * sizeof(uint16_t), inputGradOutAddr,
                      inputGradHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy inputGradOut failed. ERROR: %d\n", ret); Cleanup(buf);
              return false);
    ret = aclrtMemcpy(weightGradHost.data(), weightGradHost.size() * sizeof(uint16_t), weightGradOutAddr,
                      weightGradHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy weightGradOut failed. ERROR: %d\n", ret); Cleanup(buf);
              return false);

    std::vector<float> inputGradF(inputGradHost.size());
    for (size_t k = 0; k < inputGradHost.size(); k++) {
        inputGradF[k] = Bf16BitsToFloat(inputGradHost[k]);
    }
    std::vector<float> weightGradF(weightGradHost.size());
    for (size_t k = 0; k < weightGradHost.size(); k++) {
        weightGradF[k] = Bf16BitsToFloat(weightGradHost[k]);
    }

    constexpr double kBf16Atol = 0.015625; // 2^-6
    constexpr double kBf16Rtol = 0.015625; // 2^-6
    constexpr double kRatioReq = 0.99;
    constexpr double kMaxAbsLimit = 1.0;
    bool pass = true;
    pass &= VerifyOutput("inputGradOut", inputGradF, in.goldenInputGrad, kBf16Atol, kBf16Rtol, kRatioReq,
                         kMaxAbsLimit);
    pass &= VerifyOutput("weightGradOut", weightGradF, in.goldenWeightGrad, kBf16Atol, kBf16Rtol, kRatioReq,
                         kMaxAbsLimit);

    LOG_PRINT("  inputGradOut  sample[0..3]: %.6f %.6f %.6f %.6f\n", inputGradF[0], inputGradF[1], inputGradF[2],
              inputGradF[3]);
    LOG_PRINT("  weightGradOut sample[0..3]: %.6f %.6f %.6f %.6f\n", weightGradF[0], weightGradF[1], weightGradF[2],
              weightGradF[3]);

    Cleanup(buf);
    return pass;
}

/* --------------------------------- 主流程 --------------------------------- */

int main()
{
    // 示例规模（V 必须 >= 128；BT/H 任意，空 tensor 即 BT=0 亦支持）
    constexpr int64_t BT = 128;
    constexpr int64_t V = 512;
    constexpr int64_t H = 256;

    LOG_PRINT("============================================================\n");
    LOG_PRINT("aclnnFusedLinearCrossEntropyLossGrad 示例 (Ascend 950PR/950DT)\n");
    LOG_PRINT("============================================================\n");
    LOG_PRINT("shape: BT=%ld, V=%ld, H=%ld; input/weight/输出 dtype: BFLOAT16; maskedTarget: INT32\n", BT, V, H);
    LOG_PRINT("属性 labelSmoothing = 0.0\n");
    LOG_PRINT("模拟 2 卡词汇表并行：本卡分片 [0,%ld)，目标词随机落 [0,%ld)，越界样本不减 1\n", V, 2 * V);
    LOG_PRINT("------------------------------------------------------------\n");

    HostInputs in;
    BuildHostInputs(BT, V, H, in);

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("[1/2] 高性能模式 (softmaxOptional != nullptr)\n");
    bool passHighPerf = RunMode(true, in, stream);
    LOG_PRINT("[2/2] 省显存模式 (softmaxOptional == nullptr，内部重算 logits)\n");
    bool passMemSave = RunMode(false, in, stream);

    Finalize(deviceId, &stream);

    LOG_PRINT("============================================================\n");
    if (passHighPerf && passMemSave) {
        LOG_PRINT("示例执行结果: PASS（两种模式 4 项输出精度校验全部通过）\n");
        LOG_PRINT("============================================================\n");
        return 0;
    }
    LOG_PRINT("示例执行结果: FAIL（高性能模式 %s，省显存模式 %s）\n", passHighPerf ? "PASS" : "FAIL",
              passMemSave ? "PASS" : "FAIL");
    LOG_PRINT("============================================================\n");
    return 1;
}
