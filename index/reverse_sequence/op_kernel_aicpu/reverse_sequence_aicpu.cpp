/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reverse_sequence_aicpu.h"
#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "log.h"
#include "utils/kernel_util.h"

namespace {
const char *const kReverseSequence = "ReverseSequence";
const int kOutputIndex = 2;
const int64_t kEven = 2;
}

namespace aicpu {
template <typename Tlen>
KernelStatus ReverseSequenceMsCpuKernel::CheckSequence(const Tlen *seq)
{
    KERNEL_CHECK_FALSE((xShape_[seqDim_] != 0), static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
        "The shape[%zu] of input[0] cannot be 0.", seqDim_);
    KERNEL_CHECK_FALSE((xShape_[batchDim_] != 0), static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
        "The shape[%zu] of input[0] cannot be 0.", batchDim_);

    for (int64_t d = 0; d < static_cast<int64_t>(seqLengthsShape_[0]); d++) {
        if (seq[d] < 0) {
            KERNEL_LOG_ERROR("Invalid seq_lengths value[%ld]: [%ld]", d, static_cast<int64_t>(seq[d]));
            return KERNEL_STATUS_PARAM_INVALID;
        }
        if (seq[d] > xShape_[seqDim_]) {
            KERNEL_LOG_ERROR("CheckSequence, seq[%ld]: [%ld], shape[%zu]: [%ld]",
                d, static_cast<int64_t>(seq[d]), seqDim_, xShape_[seqDim_]);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

KernelStatus ReverseSequenceMsCpuKernel::CalcSeqParam(int64_t &seqStep, int64_t &batchSize, int64_t &totalSize)
{
    size_t shapeSize = xShape_.size();
    for (size_t i = seqDim_ + 1U; i < shapeSize; i++) {
        seqStep *= xShape_[i];
    }

    for (size_t i = batchDim_ + 1U; i < shapeSize; ++i) {
        batchSize *= xShape_[i];
    }

    for (size_t i = 0; i < shapeSize; ++i) {
        totalSize *= xShape_[i];
    }

    KERNEL_CHECK_FALSE((batchSize != 0), KERNEL_STATUS_PARAM_INVALID, "The value of batchSize cannot be 0.");
    return KERNEL_STATUS_OK;
}

template <typename T, typename Tlen>
KernelStatus ReverseSequenceMsCpuKernel::CalReverseSequence(CpuKernelContext &ctx)
{
    T *input = reinterpret_cast<T *>(ioAddrs_[0]);
    Tlen *seq = reinterpret_cast<Tlen *>(ioAddrs_[1]);
    T *output = reinterpret_cast<T *>(ioAddrs_[kOutputIndex]);

    auto ret = CheckSequence(seq);
    KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "Check sequence fail");

    int64_t seqStep = 1;
    int64_t batchSize = 1;
    int64_t totalSize = 1;
    auto ret = CalcSeqParam(seqStep, batchSize, totalSize);
    KERNEL_CHECK_FALSE((ret == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "CalcSeqParam fail.");

    int64_t runLen = seqStep;
    int64_t n = totalSize / (runLen * xShape_[seqDim_]);
    bool parallelIn = runLen > n;
    const int64_t kMaxCoreNum = std::max(static_cast<uint32_t>(1), aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

    auto reverseSequenceFunc = [&](int64_t offset, int64_t reverseNum) {
        for (int64_t i = 0; i < xShape_[seqDim_]; ++i) {
            if (i < reverseNum / kEven) {
                output[i * seqStep + offset] = input[((reverseNum - i) - 1) * seqStep + offset];
                output[((reverseNum - i) - 1) * seqStep + offset] = input[i * seqStep + offset];
            }
            if ((i >= reverseNum) || (i == reverseNum / kEven && reverseNum % kEven)) {
                output[i * seqStep + offset] = input[i * seqStep + offset];
            }
        }
    };

    auto shard = [&](const int64_t start, const int64_t end) {
        for (int64_t j = start; j < end; ++j) {
            int64_t begin = runLen * xShape_[seqDim_] * j;
            auto shardIn = [&](int64_t startIn, int64_t endIn) {
                for (int64_t r = startIn; r < endIn; ++r) {
                    int64_t offset = r + begin;
                    int64_t reverseNum = static_cast<int64_t>(seq[offset / batchSize % xShape_[batchDim_]]);
                    reverseSequenceFunc(offset, reverseNum);
                }
            };
            if (parallelIn) {
                (void)CpuKernelUtils::ParallelFor(ctx, runLen, runLen / kMaxCoreNum, shardIn);
            } else {
                shardIn(0, runLen);
            }
        }
    };

    if (parallelIn) {
        shard(0, n);
        return KERNEL_STATUS_OK;
    }

    ret = CpuKernelUtils::ParallelFor(ctx, n, n / kMaxCoreNum, shard);
    KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "CpuKernelUtils::ParallelFor failed");

    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

KernelStatus ReverseSequenceMsCpuKernel::GetInputAndCheck(CpuKernelContext &ctx)
{
    AttrValue *seqDim = ctx.GetAttr("seq_dim");
    KERNEL_CHECK_NULLPTR(seqDim, KERNEL_STATUS_PARAM_INVALID, "Get attr:[seq_dim] failed.");
    seqDim_ = static_cast<size_t>(seqDim->GetInt());

    AttrValue *batchDim = ctx.GetAttr("batch_dim");
    KERNEL_CHECK_NULLPTR(batchDim, KERNEL_STATUS_PARAM_INVALID, "Get attr:[batch_dim] failed.");
    batchDim_ = static_cast<size_t>(batchDim->GetInt());

    // input_0: x
    Tensor *xTensor = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(xTensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[0] failed")
    xDtype_ = static_cast<DataType>(xTensor->GetDataType());
    std::shared_ptr<TensorShape> x_shape = xTensor->GetTensorShape();

    for (auto i = 0; i < x_shape->GetDims(); i++) {
        xShape_.emplace_back(x_shape->GetDimSize(i));
    }

    // input_1: seq_lengths
    Tensor *seqLengthsTensor = ctx.Input(1);
    KERNEL_CHECK_NULLPTR(seqLengthsTensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[1] failed")
    seqLengthsDtype_ = static_cast<DataType>(seqLengthsTensor->GetDataType());
    std::shared_ptr<TensorShape> seqLengthsShape = seqLengthsTensor->GetTensorShape();
    for (auto i = 0; i < seqLengthsShape->GetDims(); i++) {
        seqLengthsShape_.emplace_back(seqLengthsShape->GetDimSize(i));
    }

    if (seqLengthsDtype_ != DT_INT32 && seqLengthsDtype_ != DT_INT64) {
        KERNEL_LOG_ERROR("Invalid type of seq_lengths: [%s]", DTypeStr(seqLengthsDtype_).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (seqLengthsShape_.size() != 1) {
        KERNEL_LOG_ERROR("Invalid seq_lengths shape size: [%ld]", seqLengthsShape_.size());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (batchDim_ == seqDim_ || seqDim_ >= xShape_.size() || batchDim_ >= xShape_.size()) {
        KERNEL_LOG_ERROR("Invalid batchDim_: [%zu], seqDim_: [%zu], x dims:[ %zu]", batchDim_, seqDim_, xShape_.size());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (seqLengthsShape_[0] != x_shape->GetDimSize(static_cast<int32_t>(batchDim_))) {
        KERNEL_LOG_ERROR("seqLengthsShape_[0] != x_shape.dim(%zu) size: [%ld]",
            batchDim_, x_shape->GetDimSize(static_cast<int32_t>(batchDim_)));
        return KERNEL_STATUS_PARAM_INVALID;
    }

    Tensor *outputTensor = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(outputTensor, KERNEL_STATUS_PARAM_INVALID, "Get output:[0] failed")
    ioAddrs_.push_back(reinterpret_cast<void *>(xTensor->GetData()));
    ioAddrs_.push_back(reinterpret_cast<void *>(seqLengthsTensor->GetData()));
    ioAddrs_.push_back(reinterpret_cast<void *>(outputTensor->GetData()));

    KERNEL_LOG_INFO("Parse done, seqDim: [%zu], batchDim: %zu, x_dtype: [%d]",
        seqDim_, batchDim_, static_cast<int32_t>(xDtype_));

    return KERNEL_STATUS_OK;
}

uint32_t ReverseSequenceMsCpuKernel::Compute(CpuKernelContext &ctx) {
    KernelStatus res = GetInputAndCheck(ctx);
    if (res != KERNEL_STATUS_OK) {
        return static_cast<uint32_t>(res);
    }

    std::map<DataType,
        std::map<DataType, std::function<uint32_t(CpuKernelContext &)>>> calls;

    calls[DT_FLOAT16][DT_INT32] = CalReverseSequence<Eigen::half, int32_t>;
    calls[DT_FLOAT][DT_INT32] = CalReverseSequence<float, int32_t>;
    calls[DT_DOUBLE][DT_INT32] = CalReverseSequence<double, int32_t>;
    calls[DT_INT8][DT_INT32] = CalReverseSequence<int8_t, int32_t>;
    calls[DT_INT16][DT_INT32] = CalReverseSequence<int16_t, int32_t>;
    calls[DT_INT32][DT_INT32] = CalReverseSequence<int32_t, int32_t>;
    calls[DT_INT64][DT_INT32] = CalReverseSequence<int64_t, int32_t>;
    calls[DT_UINT8][DT_INT32] = CalReverseSequence<uint8_t, int32_t>;
    calls[DT_UINT16][DT_INT32] = CalReverseSequence<uint16_t, int32_t>;
    calls[DT_UINT32][DT_INT32] = CalReverseSequence<uint32_t, int32_t>;
    calls[DT_UINT64][DT_INT32] = CalReverseSequence<uint64_t, int32_t>;
    calls[DT_BOOL][DT_INT32] = CalReverseSequence<bool, int32_t>;

    calls[DT_FLOAT16][DT_INT64] = CalReverseSequence<Eigen::half, int64_t>;
    calls[DT_FLOAT][DT_INT64] = CalReverseSequence<float, int64_t>;
    calls[DT_DOUBLE][DT_INT64] = CalReverseSequence<double, int64_t>;
    calls[DT_INT8][DT_INT64] = CalReverseSequence<int8_t, int64_t>;
    calls[DT_INT16][DT_INT64] = CalReverseSequence<int16_t, int64_t>;
    calls[DT_INT32][DT_INT64] = CalReverseSequence<int32_t, int64_t>;
    calls[DT_INT64][DT_INT64] = CalReverseSequence<int64_t, int64_t>;
    calls[DT_UINT8][DT_INT64] = CalReverseSequence<uint8_t, int64_t>;
    calls[DT_UINT16][DT_INT64] = CalReverseSequence<uint16_t, int64_t>;
    calls[DT_UINT32][DT_INT64] = CalReverseSequence<uint32_t, int64_t>;
    calls[DT_UINT64][DT_INT64] = CalReverseSequence<uint64_t, int64_t>;
    calls[DT_BOOL][DT_INT64] = CalReverseSequence<bool, int64_t>;

    return calls[xDtype_][seqLengthsDtype_](ctx);
}

REGISTER_CPU_KERNEL(kReverseSequence, ReverseSequenceMsCpuKernel);
}  // namespace aicpu
