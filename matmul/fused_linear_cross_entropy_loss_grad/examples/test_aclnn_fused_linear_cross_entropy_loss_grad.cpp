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
 * aclnnFusedLinearCrossEntropyLossGrad example (Ascend 950PR/950DT, A5).
 *
 * Vocab-parallel cross-entropy loss grad: one call produces the grads of both
 * leaf tensors input and weight:
 *   inputGradOut  = U * weight    ([BT,H])
 *   weightGradOut = U^T * input   ([V,H])
 *   U[i,j] = (P[i,j] - 1{j==maskedTarget[i]} * (1 - targetMaskBit[i])) * grad[i]
 *   (one-hot subtract first, then row-wise multiply by grad)
 *   P is the softmax intermediate:
 *     - high-perf mode: softmaxOptional non-null, consumes the upstream softmax;
 *     - memSave mode: softmaxOptional null, rebuilds the softmax from
 *       logitsMaxOptional / sumExpLogitsOptional (global all-reduce results).
 *   Both modes are mathematically equivalent; the same CPU FP64 golden is used.
 *
 * Interface: 8 inputs + 1 attribute + 2 outputs
 *   inputs: grad / input / weight / targetMask / maskedTarget / logitsMaxOptional /
 *           sumExpLogitsOptional / softmaxOptional
 *   attribute: labelSmoothing (float, only 0 supported currently)
 *   outputs: inputGradOut / weightGradOut
 *
 * Data construction: simulates 2-card vocab parallelism; local shard [0, V),
 * global vocab [0, 2V); some targets fall on the other card (targetMask bit=1,
 * no one-hot subtraction on this card).
 * dtype combo: input/weight/outputs BFLOAT16 (FLOAT16 analogous), maskedTarget INT32.
 *
 * Build & run: see examples/CMakeLists.txt and examples/run.sh (requires the
 * operator run package to be installed).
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

/* ---------------------------- basic utilities ---------------------------- */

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

/* BF16 <-> FP32 bit-level conversion (no native host bfloat16; bits kept as uint16_t) */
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

/* ---------------------- example data & golden building ---------------------- */

struct HostInputs {
    int64_t BT = 0;  // Token count (grad length = input dim 0)
    int64_t V = 0;   // Local vocab shard size (weight dim 0, V >= 128)
    int64_t H = 0;   // Hidden size (input dim 1 = weight dim 1)
    std::vector<float> grad;             // [BT]        FLOAT32
    std::vector<uint16_t> input;         // [BT,H]      BFLOAT16 bits
    std::vector<uint16_t> weight;        // [V,H]       BFLOAT16 bits
    std::vector<uint8_t> targetMask;      // [(BT+7)/8]  UINT8 bitmap (LSB-first; bit=1 = outside local shard)
    std::vector<int32_t> maskedTarget;   // [BT]        INT32 (in-range = target, out-of-range = 0)
    std::vector<float> logitsMax;        // [BT]        FLOAT32 (global row max, memSave input)
    std::vector<float> sumExpLogits;     // [BT]        FLOAT32 (global exp row sum, memSave input)
    std::vector<float> softmax;          // [BT,V]      FLOAT32 (high-perf input)
    std::vector<double> goldenInputGrad;  // [BT,H]      CPU FP64 golden
    std::vector<double> goldenWeightGrad; // [V,H]       CPU FP64 golden
};

/*
 * Build a self-consistent vocab-parallel input chain (simulated 2-card TP, local shard [0, V)):
 *   target in [0, 2V): inside [0, V) -> in-range sample (bit=0, subtract 1 at maskedTarget);
 *                      inside [V, 2V) -> out-of-range sample (bit=1, no subtraction on this card).
 * Golden uses the unified semantics in FP64 (P = softmax probability, one-hot subtract
 * first, then row-wise multiply by grad):
 *   P[i,j] = exp(logits[i,j] - max_j) / sum_j, logits = input * weight^T
 *   U[i,j] = (P[i,j] - (bit==0 && j==maskedTarget[i] ? 1 : 0)) * grad[i]
 *   inputGrad[i,h] = sum_j U[i,j] * weight[j,h]
 *   weightGrad[j,h] = sum_i U[i,j] * input[i,h]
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

    // targetMask bitmap (LSB-first; bit p is the mask of sample p; trailing padding bits
    // set to 1, matching the upstream aclnnFusedLinearOnlineMaxSum packing convention)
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

    // CPU FP64 golden (must use the exact bf16-rounded input values)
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
        int64_t maskedIdx = io.maskedTarget[i]; // in-range sample in [0,V); out-of-range subtract term is 0
        maskedIdx = maskedIdx < 0 ? 0 : (maskedIdx >= V ? V - 1 : maskedIdx); // np.clip semantics
        for (int64_t j = 0; j < V; j++) {
            p[i * V + j] /= rowSum;
            io.softmax[i * V + j] = static_cast<float>(p[i * V + j]);
        }
        if (!maskBit) {
            p[i * V + maskedIdx] -= 1.0; // one-hot subtract first
        }
        for (int64_t j = 0; j < V; j++) {
            p[i * V + j] *= io.grad[i]; // U[i,j] = (P - onehot*(1-bit)) * grad, row-wise multiply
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

/* ----------------------------- verification ----------------------------- */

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

/* ------------------------ single-mode execution (2-phase) ------------------------ */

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
 * useSoftmax=true  -> high-perf mode: softmaxOptional valid, logitsMax/sumExp null;
 * useSoftmax=false -> memSave mode: softmaxOptional null, logitsMax/sumExp valid,
 *                     the op rebuilds the softmax from input * weight^T.
 * Both modes are verified against the same CPU FP64 golden (mathematically equivalent).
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

    // Phase 1: get workspace size and executor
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

    // Allocate workspace and run phase 2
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

    // Copy outputs back and verify (BFLOAT16 mixed tolerance: atol=rtol=2^-6, ratio>=0.99, maxAbsErr<=1.0)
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

/* --------------------------------- main --------------------------------- */

int main()
{
    // Example size (V must be >= 128; BT/H arbitrary, BT=0 empty tensor supported)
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
