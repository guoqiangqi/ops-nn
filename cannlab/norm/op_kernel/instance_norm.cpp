// Kernel侧核函数实现
#include "kernel_operator.h"

#include "instance_norm_tiling.h"
#include "tiling_key_instance_norm.h"

using namespace AscendC;

namespace {
constexpr uint32_t MAX_CHANNELS = 1024;
constexpr uint32_t STAT_ARRAY_COUNT = 4;
constexpr uint32_t SCALAR_BUFFER_ELEMENTS = 8;
constexpr uint32_t FLOAT_ELEMENTS_PER_REPEAT = 64;
}

template <class DT_X>
class KernelInstanceNorm {
public:
    __aicore__ inline KernelInstanceNorm() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
        GM_ADDR mean, GM_ADDR variance, const InstanceNormTilingData &tiling)
    {
        length_ = tiling.length;
        n_ = tiling.n;
        c_ = tiling.c;
        channelStride_ = c_; //(c_ + 7U) / 8U * 8U;
        spatial_ = tiling.spatial;
        tileLength_ = tiling.tileLength;
        blockDim_ = tiling.blockDim;
        isNchw_ = tiling.isNchw != 0;
        gammaMode_ = tiling.gammaMode;
        betaMode_ = tiling.betaMode;
        epsilon_ = tiling.epsilon;
        reciprocalSpatial_ = tiling.reciprocalSpatial;
        useDoubleBuffer_ = isNchw_ && !IsSameType<DT_X, float>::value &&
            spatial_ == 3072U && gammaMode_ == 0 && betaMode_ == 0;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(x), length_);
        gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(gamma), AffineLength(gammaMode_));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(beta), AffineLength(betaMode_));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(y), length_);

        hasMean_ = mean != nullptr;
        hasVariance_ = variance != nullptr;
        if (hasMean_) {
            meanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(mean),
                static_cast<uint64_t>(n_) * c_);
        }
        if (hasVariance_) {
            varianceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X *>(variance),
                static_cast<uint64_t>(n_) * c_);
        }

        pipe_.InitBuffer(rawBuf_, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(valueBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(auxBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(workBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(statsBuf_, STAT_ARRAY_COUNT * MAX_CHANNELS * sizeof(float));
        pipe_.InitBuffer(scalarBuf_, SCALAR_BUFFER_ELEMENTS * sizeof(float));
        if (useDoubleBuffer_) {
            pipe_.InitBuffer(xQueue_, 2, spatial_ * sizeof(DT_X));
            pipe_.InitBuffer(gammaQueue_, 2, spatial_ * sizeof(DT_X));
            pipe_.InitBuffer(betaQueue_, 2, spatial_ * sizeof(DT_X));
            pipe_.InitBuffer(yQueue_, 2, spatial_ * sizeof(DT_X));
        }
    }

    __aicore__ inline void Process()
    {
        ProcessNchw();
    }

private:
    __aicore__ inline uint32_t MinTile(uint64_t remaining) const
    {
        return static_cast<uint32_t>(remaining > tileLength_ ? tileLength_ : remaining);
    }

    __aicore__ inline uint64_t AffineLength(uint32_t mode) const
    {
        if (mode == 1) {
            return c_;
        }
        if (mode == 2) {
            return static_cast<uint64_t>(n_) * c_;
        }
        if (mode == 3) {
            return 1;
        }
        if (mode == 4) {
            return static_cast<uint64_t>(spatial_) * c_;
        }
        return length_;
    }

    __aicore__ inline void LoadToFloat(const GlobalTensor<DT_X> &src, uint64_t offset,
        uint32_t count, const LocalTensor<float> &dst)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
        if constexpr (IsSameType<DT_X, float>::value) {
            DataCopyPadExtParams<float> padParams{true, 0, 0, 0};
            DataCopyPad(dst, src[offset], copyParams, padParams);
            PipeBarrier<PIPE_ALL>();
        } else {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            DataCopyPadExtParams<DT_X> padParams{true, 0, 0, 0};
            DataCopyPad(raw, src[offset], copyParams, padParams);
            PipeBarrier<PIPE_ALL>();
            Cast(dst, raw, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void StoreFromFloat(GlobalTensor<DT_X> &dst, uint64_t offset,
        uint32_t count, const LocalTensor<float> &src)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
        if constexpr (IsSameType<DT_X, float>::value) {
            DataCopyPad(dst[offset], src, copyParams);
        } else {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            Cast(raw, src, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(dst[offset], raw, copyParams);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadRaw(const GlobalTensor<DT_X> &src, uint64_t offset,
        uint32_t count, const LocalTensor<DT_X> &dst)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
        DataCopyPadExtParams<DT_X> padParams{true, 0, 0, 0};
        DataCopyPad(dst, src[offset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreRaw(GlobalTensor<DT_X> &dst, uint64_t offset,
        uint32_t count, const LocalTensor<DT_X> &src)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
        DataCopyPad(dst[offset], src, copyParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline DT_X ToInputScalar(float value)
    {
        if constexpr (IsSameType<DT_X, float>::value) {
            return value;
        } else {
            LocalTensor<float> scalar = scalarBuf_.Get<float>();
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            scalar.SetValue(0, value);
            PipeBarrier<PIPE_ALL>();
            Cast(raw, scalar, RoundMode::CAST_NONE, 1);
            PipeBarrier<PIPE_V>();
            return raw.GetValue(0);
        }
    }

    __aicore__ inline DT_X ReadAffineInput(const GlobalTensor<DT_X> &src,
        uint32_t mode, uint32_t instance, uint32_t channel)
    {
        uint64_t index = channel;
        if (mode == 2) {
            index = static_cast<uint64_t>(instance) * c_ + channel;
        } else if (mode == 3) {
            index = 0;
        }
        return src.GetValue(index);
    }

    __aicore__ inline float ReadChannelValue(const GlobalTensor<DT_X> &src, uint32_t channel)
    {
        if constexpr (IsSameType<DT_X, float>::value) {
            return src.GetValue(channel);
        } else {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            LocalTensor<float> scalar = scalarBuf_.Get<float>();
            raw.SetValue(0, src.GetValue(channel));
            PipeBarrier<PIPE_ALL>();
            Cast(scalar, raw, RoundMode::CAST_NONE, 1);
            PipeBarrier<PIPE_V>();
            return scalar.GetValue(0);
        }
    }

    __aicore__ inline float ReadAffineValue(const GlobalTensor<DT_X> &src, uint32_t mode,
        uint32_t instance, uint32_t channel)
    {
        uint64_t index = channel;
        if (mode == 2) {
            index = static_cast<uint64_t>(instance) * c_ + channel;
        } else if (mode == 3) {
            index = 0;
        }
        return ReadChannelValue(src, static_cast<uint32_t>(index));
    }

    __aicore__ inline void RoundLocalToInput(const LocalTensor<float> &value, uint32_t count)
    {
        if constexpr (!IsSameType<DT_X, float>::value) {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            Cast(raw, value, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Cast(value, raw, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline float RoundScalarToInput(float value)
    {
        if constexpr (IsSameType<DT_X, float>::value) {
            return value;
        } else {
            LocalTensor<float> scalar = scalarBuf_.Get<float>();
            scalar.SetValue(0, value);
            PipeBarrier<PIPE_ALL>();
            RoundLocalToInput(scalar, 1);
            return scalar.GetValue(0);
        }
    }

    __aicore__ inline float CalculateStd(float variance)
    {
        const float denominator = RoundScalarToInput(variance + epsilon_);
        if (denominator <= 0.0f) {
            return 0.0f;
        }
        LocalTensor<float> scalar = scalarBuf_.Get<float>();
        Duplicate(scalar, denominator, SCALAR_BUFFER_ELEMENTS);
        Sqrt(scalar, scalar, SCALAR_BUFFER_ELEMENTS);
        RoundLocalToInput(scalar, SCALAR_BUFFER_ELEMENTS);
        PipeBarrier<PIPE_ALL>();
        return scalar.GetValue(0);
    }

    __aicore__ inline void WriteStat(GlobalTensor<DT_X> &dst, uint64_t offset, float value)
    {
        LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
        if constexpr (IsSameType<DT_X, float>::value) {
            raw.SetValue(0, value);
        } else {
            LocalTensor<float> scalar = scalarBuf_.Get<float>();
            scalar.SetValue(0, value);
            PipeBarrier<PIPE_ALL>();
            Cast(raw, scalar, RoundMode::CAST_NONE, 1);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0};
        DataCopyPad(dst[offset], raw, copyParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteOptionalStats(uint32_t instance, uint32_t channel,
        float meanValue, float varianceValue)
    {
        const uint64_t statOffset = static_cast<uint64_t>(instance) * c_ + channel;
        if (hasMean_) {
            WriteStat(meanGm_, statOffset, meanValue);
        }
        if (hasVariance_) {
            WriteStat(varianceGm_, statOffset, varianceValue);
        }
    }

    __aicore__ inline float SumLocal(const LocalTensor<float> &src, uint32_t count)
    {
        LocalTensor<float> partial = workBuf_.Get<float>();
        const uint32_t repeatCount = count / FLOAT_ELEMENTS_PER_REPEAT;
        const uint32_t reducedCount = repeatCount * FLOAT_ELEMENTS_PER_REPEAT;
        if (repeatCount > 0) {
            WholeReduceSum<float>(partial, src, FLOAT_ELEMENTS_PER_REPEAT,
                repeatCount, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }

        float sum = 0.0f;
        if (repeatCount > 0) {
            LocalTensor<float> finalPartial = partial[repeatCount];
            const uint32_t fullRepeats = repeatCount / FLOAT_ELEMENTS_PER_REPEAT;
            const uint32_t partialTail = repeatCount % FLOAT_ELEMENTS_PER_REPEAT;
            uint32_t finalCount = 0;
            if (fullRepeats > 0) {
                WholeReduceSum<float>(finalPartial, partial, FLOAT_ELEMENTS_PER_REPEAT,
                    fullRepeats, 1, 1, 8);
                finalCount = fullRepeats;
            }
            if (partialTail > 0) {
                WholeReduceSum<float>(finalPartial[finalCount],
                    partial[fullRepeats * FLOAT_ELEMENTS_PER_REPEAT], partialTail,
                    1, 1, 1, 8);
                ++finalCount;
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < finalCount; ++i) {
                sum += finalPartial.GetValue(i);
            }
        }
        for (uint32_t i = reducedCount; i < count; ++i) {
            sum += src.GetValue(i);
        }
        return sum;
    }

    __aicore__ inline void CalculateContiguousFastStats(uint64_t base,
        float &meanValue, float &varianceValue)
    {
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> squared = auxBuf_.Get<float>();
        float sum = 0.0f;
        float squaredSum = 0.0f;

        for (uint64_t offset = 0; offset < spatial_; offset += tileLength_) {
            const uint32_t count = MinTile(spatial_ - offset);
            LoadToFloat(xGm_, base + offset, count, value);
            Mul(squared, value, value, count);
            PipeBarrier<PIPE_V>();
            sum += SumLocal(value, count);
            squaredSum += SumLocal(squared, count);
        }

        const float average = sum * reciprocalSpatial_;
        meanValue = RoundScalarToInput(average);
        float variance = squaredSum * reciprocalSpatial_
            - 2.0f * meanValue * average + meanValue * meanValue;
        if (variance < 0.0f) {
            variance = 0.0f;
        }
        varianceValue = RoundScalarToInput(variance);
    }

    __aicore__ inline void CalculateContiguousStats(uint64_t base, float &meanValue,
        float &varianceValue)
    {
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> aux = auxBuf_.Get<float>();

        float sum = 0.0f;
        for (uint64_t offset = 0; offset < spatial_; offset += tileLength_) {
            const uint32_t count = MinTile(spatial_ - offset);
            LoadToFloat(xGm_, base + offset, count, value);
            sum += SumLocal(value, count);
        }
        meanValue = RoundScalarToInput(sum * reciprocalSpatial_);

        float squaredSum = 0.0f;
        if constexpr (IsSameType<DT_X, float>::value) {
            for (uint64_t offset = 0; offset < spatial_; offset += tileLength_) {
                const uint32_t count = MinTile(spatial_ - offset);
                LoadToFloat(xGm_, base + offset, count, value);
                Adds(value, value, -meanValue, count);
                Mul(aux, value, value, count);
                PipeBarrier<PIPE_V>();
                squaredSum += SumLocal(aux, count);
            }
        } else {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            LocalTensor<DT_X> rawAux = auxBuf_.Get<DT_X>();
            const DT_X meanInput = ToInputScalar(meanValue);
            for (uint64_t offset = 0; offset < spatial_; offset += tileLength_) {
                const uint32_t count = MinTile(spatial_ - offset);
                LoadRaw(xGm_, base + offset, count, raw);
                Duplicate(rawAux, meanInput, count);
                Sub(raw, raw, rawAux, count);
                PipeBarrier<PIPE_V>();
                Mul(raw, raw, raw, count);
                PipeBarrier<PIPE_V>();
                Cast(value, raw, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                squaredSum += SumLocal(value, count);
            }
        }
        varianceValue = RoundScalarToInput(squaredSum * reciprocalSpatial_);
    }

    __aicore__ inline void CalculateContiguousGroupStats(uint64_t taskStart,
        uint32_t groupCount, const LocalTensor<float> &meanValues,
        const LocalTensor<float> &varianceValues)
    {
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> squared = auxBuf_.Get<float>();
        const uint64_t base = taskStart * spatial_;
        const uint32_t count = groupCount * spatial_;

        if constexpr (IsSameType<DT_X, float>::value) {
            LoadToFloat(xGm_, base, count, value);
        } else {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            LoadRaw(xGm_, base, count, raw);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Cast(value[static_cast<uint64_t>(i) * spatial_],
                    raw[static_cast<uint64_t>(i) * spatial_],
                    RoundMode::CAST_NONE, spatial_);
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = 0; i < groupCount; ++i) {
            const float sum = SumLocal(value[static_cast<uint64_t>(i) * spatial_],
                spatial_);
            meanValues.SetValue(i,
                RoundScalarToInput(sum * reciprocalSpatial_));
        }
        PipeBarrier<PIPE_ALL>();

        if constexpr (IsSameType<DT_X, float>::value) {
            LoadToFloat(xGm_, base, count, value);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Adds(value[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_],
                    -meanValues.GetValue(i), spatial_);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Mul(squared[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<DT_X> raw = rawBuf_.Get<DT_X>();
            LocalTensor<DT_X> rawAux = auxBuf_.Get<DT_X>();
            LocalTensor<DT_X> scalars = workBuf_.Get<DT_X>();
            Cast(scalars, meanValues, RoundMode::CAST_NONE, groupCount);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Duplicate(rawAux[static_cast<uint64_t>(i) * spatial_],
                    scalars.GetValue(i), spatial_);
            }
            LoadRaw(xGm_, base, count, raw);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Sub(raw[static_cast<uint64_t>(i) * spatial_],
                    raw[static_cast<uint64_t>(i) * spatial_],
                    rawAux[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Mul(raw[static_cast<uint64_t>(i) * spatial_],
                    raw[static_cast<uint64_t>(i) * spatial_],
                    raw[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Cast(value[static_cast<uint64_t>(i) * spatial_],
                    raw[static_cast<uint64_t>(i) * spatial_],
                    RoundMode::CAST_NONE, spatial_);
            }
            PipeBarrier<PIPE_V>();
        }

        if constexpr (IsSameType<DT_X, float>::value) {
            for (uint32_t i = 0; i < groupCount; ++i) {
                const float squaredSum = SumLocal(
                    squared[static_cast<uint64_t>(i) * spatial_], spatial_);
                varianceValues.SetValue(i,
                    RoundScalarToInput(squaredSum * reciprocalSpatial_));
            }
        } else {
            for (uint32_t i = 0; i < groupCount; ++i) {
                const float squaredSum = SumLocal(
                    value[static_cast<uint64_t>(i) * spatial_], spatial_);
                varianceValues.SetValue(i,
                    RoundScalarToInput(squaredSum * reciprocalSpatial_));
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void NormalizeContiguousHalf(uint64_t base, uint32_t instance,
        uint32_t channel, float meanValue, float stdValue)
    {
        LocalTensor<DT_X> value = rawBuf_.Get<DT_X>();
        LocalTensor<DT_X> aux = auxBuf_.Get<DT_X>();
        const DT_X meanInput = ToInputScalar(meanValue);
        const DT_X stdInput = ToInputScalar(stdValue);
        DT_X gammaInput;
        DT_X betaInput;
        if (gammaMode_ != 0 && gammaMode_ != 4) {
            gammaInput = ReadAffineInput(gammaGm_, gammaMode_, instance, channel);
        }
        if (betaMode_ != 0 && betaMode_ != 4) {
            betaInput = ReadAffineInput(betaGm_, betaMode_, instance, channel);
        }

        for (uint64_t offset = 0; offset < spatial_; offset += tileLength_) {
            const uint32_t count = MinTile(spatial_ - offset);
            LoadRaw(xGm_, base + offset, count, value);
            Duplicate(aux, meanInput, count);
            Sub(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            Duplicate(aux, stdInput, count);
            Div(value, value, aux, count);
            PipeBarrier<PIPE_V>();

            if (gammaMode_ == 0) {
                LoadRaw(gammaGm_, base + offset, count, aux);
            } else if (gammaMode_ == 4) {
                LoadRaw(gammaGm_, static_cast<uint64_t>(channel) * spatial_ + offset,
                    count, aux);
            } else {
                Duplicate(aux, gammaInput, count);
            }
            Mul(value, value, aux, count);
            PipeBarrier<PIPE_V>();

            if (betaMode_ == 0) {
                LoadRaw(betaGm_, base + offset, count, aux);
            } else if (betaMode_ == 4) {
                LoadRaw(betaGm_, static_cast<uint64_t>(channel) * spatial_ + offset,
                    count, aux);
            } else {
                Duplicate(aux, betaInput, count);
            }
            Add(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            StoreRaw(yGm_, base + offset, count, value);
        }
    }

    __aicore__ inline void NormalizeContiguous(uint64_t base, uint32_t instance,
        uint32_t channel, float meanValue, float stdValue)
    {
        if constexpr (!IsSameType<DT_X, float>::value) {
            NormalizeContiguousHalf(base, instance, channel, meanValue, stdValue);
            return;
        }
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> aux = auxBuf_.Get<float>();
        float gammaValue = 0.0f;
        float betaValue = 0.0f;
        if (gammaMode_ != 0 && gammaMode_ != 4) {
            gammaValue = ReadAffineValue(gammaGm_, gammaMode_, instance, channel);
        }
        if (betaMode_ != 0 && betaMode_ != 4) {
            betaValue = ReadAffineValue(betaGm_, betaMode_, instance, channel);
        }
        for (uint64_t offset = 0; offset < spatial_; offset += tileLength_) {
            const uint32_t count = MinTile(spatial_ - offset);
            LoadToFloat(xGm_, base + offset, count, value);
            Adds(value, value, -meanValue, count);
            RoundLocalToInput(value, count);
            Duplicate(aux, stdValue, count);
            Div(value, value, aux, count);
            RoundLocalToInput(value, count);

            if (gammaMode_ == 0) {
                LoadToFloat(gammaGm_, base + offset, count, aux);
            } else if (gammaMode_ == 4) {
                LoadToFloat(gammaGm_, static_cast<uint64_t>(channel) * spatial_ + offset, count, aux);
            } else {
                Duplicate(aux, gammaValue, count);
            }
            Mul(value, value, aux, count);
            RoundLocalToInput(value, count);

            if (betaMode_ == 0) {
                LoadToFloat(betaGm_, base + offset, count, aux);
                Add(value, value, aux, count);
            } else if (betaMode_ == 4) {
                LoadToFloat(betaGm_, static_cast<uint64_t>(channel) * spatial_ + offset, count, aux);
                Add(value, value, aux, count);
            } else {
                Adds(value, value, betaValue, count);
            }
            PipeBarrier<PIPE_ALL>();
            StoreFromFloat(yGm_, base + offset, count, value);
        }
    }

    __aicore__ inline void NormalizeContiguousGroup(uint64_t taskStart,
        uint32_t groupCount, const LocalTensor<float> &meanValues,
        const LocalTensor<float> &stdValues)
    {
        const uint32_t count = groupCount * spatial_;
        const uint64_t base = taskStart * spatial_;
        const uint32_t channel = static_cast<uint32_t>(taskStart % c_);
        const uint64_t affineOffset = gammaMode_ == 0 ? base
            : static_cast<uint64_t>(channel) * spatial_;
        const uint64_t betaOffset = betaMode_ == 0 ? base
            : static_cast<uint64_t>(channel) * spatial_;

        if constexpr (IsSameType<DT_X, float>::value) {
            LocalTensor<float> value = valueBuf_.Get<float>();
            LocalTensor<float> aux = auxBuf_.Get<float>();
            LoadToFloat(xGm_, base, count, value);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Duplicate(aux[static_cast<uint64_t>(i) * spatial_],
                    meanValues.GetValue(i), spatial_);
            }
            PipeBarrier<PIPE_V>();
            Sub(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Duplicate(aux[static_cast<uint64_t>(i) * spatial_],
                    stdValues.GetValue(i), spatial_);
            }
            PipeBarrier<PIPE_V>();
            Div(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            LoadToFloat(gammaGm_, affineOffset, count, aux);
            Mul(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            LoadToFloat(betaGm_, betaOffset, count, aux);
            Add(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            StoreFromFloat(yGm_, base, count, value);
        } else {
            LocalTensor<DT_X> value = rawBuf_.Get<DT_X>();
            LocalTensor<DT_X> aux = auxBuf_.Get<DT_X>();
            LocalTensor<DT_X> scalars = workBuf_.Get<DT_X>();
            Cast(scalars, meanValues, RoundMode::CAST_NONE, groupCount);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Duplicate(aux[static_cast<uint64_t>(i) * spatial_],
                    scalars.GetValue(i), spatial_);
            }
            LoadRaw(xGm_, base, count, value);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Sub(value[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_],
                    aux[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
            Cast(scalars, stdValues, RoundMode::CAST_NONE, groupCount);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Duplicate(aux[static_cast<uint64_t>(i) * spatial_],
                    scalars.GetValue(i), spatial_);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < groupCount; ++i) {
                Div(value[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_],
                    aux[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
            LoadRaw(gammaGm_, affineOffset, count, aux);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Mul(value[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_],
                    aux[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
            LoadRaw(betaGm_, betaOffset, count, aux);
            for (uint32_t i = 0; i < groupCount; ++i) {
                Add(value[static_cast<uint64_t>(i) * spatial_],
                    value[static_cast<uint64_t>(i) * spatial_],
                    aux[static_cast<uint64_t>(i) * spatial_], spatial_);
            }
            PipeBarrier<PIPE_V>();
            StoreRaw(yGm_, base, count, value);
        }
    }

    __aicore__ inline void CopyInDoubleBuffer(uint64_t task)
    {
        const uint64_t offset = task * spatial_;
        DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(spatial_ * sizeof(DT_X)), 0, 0, 0};
        DataCopyPadExtParams<DT_X> padParams{true, 0, 0, 0};

        LocalTensor<DT_X> xLocal = xQueue_.AllocTensor<DT_X>();
        LocalTensor<DT_X> gammaLocal = gammaQueue_.AllocTensor<DT_X>();
        LocalTensor<DT_X> betaLocal = betaQueue_.AllocTensor<DT_X>();
        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(gammaLocal, gammaGm_[offset], copyParams, padParams);
        DataCopyPad(betaLocal, betaGm_[offset], copyParams, padParams);
        xQueue_.EnQue(xLocal);
        gammaQueue_.EnQue(gammaLocal);
        betaQueue_.EnQue(betaLocal);
    }

    __aicore__ inline void ComputeDoubleBuffer(uint32_t statIndex)
    {
        LocalTensor<DT_X> xLocal = xQueue_.DeQue<DT_X>();
        LocalTensor<DT_X> gammaLocal = gammaQueue_.DeQue<DT_X>();
        LocalTensor<DT_X> betaLocal = betaQueue_.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = yQueue_.AllocTensor<DT_X>();
        LocalTensor<DT_X> aux = auxBuf_.Get<DT_X>();
        LocalTensor<DT_X> scalars = workBuf_.Get<DT_X>();

        Duplicate(aux, scalars.GetValue(statIndex), spatial_);
        Sub(yLocal, xLocal, aux, spatial_);
        PipeBarrier<PIPE_V>();
        Duplicate(aux, scalars.GetValue(MAX_CHANNELS + statIndex), spatial_);
        Div(yLocal, yLocal, aux, spatial_);
        PipeBarrier<PIPE_V>();
        Mul(yLocal, yLocal, gammaLocal, spatial_);
        PipeBarrier<PIPE_V>();
        Add(yLocal, yLocal, betaLocal, spatial_);
        PipeBarrier<PIPE_V>();

        yQueue_.EnQue(yLocal);
        xQueue_.FreeTensor(xLocal);
        gammaQueue_.FreeTensor(gammaLocal);
        betaQueue_.FreeTensor(betaLocal);
    }

    __aicore__ inline void CopyOutDoubleBuffer(uint64_t task)
    {
        const uint64_t offset = task * spatial_;
        LocalTensor<DT_X> yLocal = yQueue_.DeQue<DT_X>();
        DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(spatial_ * sizeof(DT_X)), 0, 0, 0};
        DataCopyPad(yGm_[offset], yLocal, copyParams);
        yQueue_.FreeTensor(yLocal);
    }

    __aicore__ inline void NormalizeDoubleBuffered(uint64_t groupStart,
        uint32_t groupCount, const LocalTensor<float> &meanValues,
        const LocalTensor<float> &stdValues)
    {
        LocalTensor<DT_X> scalars = workBuf_.Get<DT_X>();
        Cast(scalars, meanValues, RoundMode::CAST_NONE, groupCount);
        Cast(scalars[MAX_CHANNELS], stdValues, RoundMode::CAST_NONE, groupCount);
        PipeBarrier<PIPE_V>();

        for (uint32_t i = 0; i < groupCount; ++i) {
            const uint64_t task = groupStart + i;
            CopyInDoubleBuffer(task);
            ComputeDoubleBuffer(i);
            CopyOutDoubleBuffer(task);
        }
    }

    __aicore__ inline void ProcessNchw()
    {
        const uint64_t taskCount = static_cast<uint64_t>(n_) * c_;
        const uint64_t blockStart = taskCount * GetBlockIdx() / blockDim_;
        const uint64_t blockEnd = taskCount * (GetBlockIdx() + 1U) / blockDim_;
        const uint32_t groupCapacity = tileLength_ < MAX_CHANNELS ? tileLength_ : MAX_CHANNELS;
        LocalTensor<float> stats = statsBuf_.Get<float>();
        LocalTensor<float> meanValues = stats;
        LocalTensor<float> varianceValues = stats[MAX_CHANNELS];
        LocalTensor<float> stdValues = stats[2 * MAX_CHANNELS];

        for (uint64_t groupStart = blockStart; groupStart < blockEnd;
             groupStart += groupCapacity) {
            const uint32_t groupCount = static_cast<uint32_t>(
                blockEnd - groupStart > groupCapacity ? groupCapacity : blockEnd - groupStart);
            uint32_t statIndex = 0;
            while (statIndex < groupCount) {
                uint32_t statCount = tileLength_ / spatial_;
                const uint32_t statRemaining = groupCount - statIndex;
                if (statCount > statRemaining) {
                    statCount = statRemaining;
                }
                const uint32_t localAlign = IsSameType<DT_X, float>::value ? 8U : 16U;
                if (IsSameType<DT_X, float>::value && statCount > 1 &&
                    spatial_ % localAlign == 0) {
                    CalculateContiguousGroupStats(groupStart + statIndex, statCount,
                        meanValues[statIndex], varianceValues[statIndex]);
                    statIndex += statCount;
                } else {
                    float meanValue = 0.0f;
                    float varianceValue = 0.0f;
                    CalculateContiguousStats((groupStart + statIndex) * spatial_,
                        meanValue, varianceValue);
                    meanValues.SetValue(statIndex, meanValue);
                    varianceValues.SetValue(statIndex, varianceValue);
                    ++statIndex;
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (hasMean_) {
                StoreFromFloat(meanGm_, groupStart, groupCount, meanValues);
            }
            if (hasVariance_) {
                StoreFromFloat(varianceGm_, groupStart, groupCount, varianceValues);
            }
            Adds(stdValues, varianceValues, epsilon_, groupCount);
            PipeBarrier<PIPE_V>();
            RoundLocalToInput(stdValues, groupCount);
            Sqrt(stdValues, stdValues, groupCount);
            PipeBarrier<PIPE_V>();
            RoundLocalToInput(stdValues, groupCount);
            for (uint32_t i = 0; i < groupCount; ++i) {
                if (varianceValues.GetValue(i) + epsilon_ <= 0.0f) {
                    stdValues.SetValue(i, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (useDoubleBuffer_) {
                NormalizeDoubleBuffered(groupStart, groupCount, meanValues, stdValues);
            } else {
                uint32_t i = 0;
                while (i < groupCount) {
                    const uint64_t task = groupStart + i;
                    uint32_t normalizeCount = tileLength_ / spatial_;
                    const uint32_t remaining = groupCount - i;
                    if (normalizeCount > remaining) {
                        normalizeCount = remaining;
                    }
                    if (gammaMode_ == 4 || betaMode_ == 4) {
                        const uint32_t channel = static_cast<uint32_t>(task % c_);
                        const uint32_t instanceRemaining = c_ - channel;
                        if (normalizeCount > instanceRemaining) {
                            normalizeCount = instanceRemaining;
                        }
                    }
                    const uint32_t localAlign = IsSameType<DT_X, float>::value ? 8U : 16U;
                    const bool canGroup = IsSameType<DT_X, float>::value &&
                        normalizeCount > 1 &&
                        spatial_ % localAlign == 0 &&
                        gammaMode_ == 0 && betaMode_ == 0;
                    if (canGroup) {
                        NormalizeContiguousGroup(task, normalizeCount,
                            meanValues[i], stdValues[i]);
                        i += normalizeCount;
                    } else {
                        const uint32_t instance = static_cast<uint32_t>(task / c_);
                        const uint32_t channel = static_cast<uint32_t>(task % c_);
                        NormalizeContiguous(task * spatial_, instance, channel,
                            meanValues.GetValue(i), stdValues.GetValue(i));
                        ++i;
                    }
                }
            }
        }
    }

    __aicore__ inline void ReduceNhwcRows(const LocalTensor<float> &value,
        uint32_t rowCount)
    {
        uint32_t alignedRows = 1;
        while (((alignedRows * c_) & 7U) != 0) {
            ++alignedRows;
        }
        uint32_t activeRows = rowCount;
        if (alignedRows != 1) {
            while (activeRows > 1 && (activeRows & 1U) == 0) {
                const uint32_t pairCount = activeRows / 2;
                if (pairCount % alignedRows != 0) {
                    break;
                }
                Add(value, value, value[static_cast<uint64_t>(pairCount) * c_],
                    pairCount * c_);
                PipeBarrier<PIPE_V>();
                activeRows = pairCount;
            }
            for (uint32_t channel = 0; channel < c_; ++channel) {
                float sum = 0.0f;
                float compensation = 0.0f;
                for (uint32_t row = 0; row < activeRows; ++row) {
                    const float sample = value.GetValue(
                        static_cast<uint64_t>(row) * c_ + channel);
                    const float adjusted = sample - compensation;
                    const float newSum = sum + adjusted;
                    compensation = (newSum - sum) - adjusted;
                    sum = newSum;
                }
                value.SetValue(channel, sum);
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
        while (activeRows > 1) {
            const uint32_t pairCount = activeRows / 2;
            Add(value, value, value[static_cast<uint64_t>(pairCount) * c_],
                pairCount * c_);
            PipeBarrier<PIPE_V>();
            if ((activeRows & 1U) != 0) {
                Add(value, value,
                    value[static_cast<uint64_t>(activeRows - 1U) * c_], c_);
                PipeBarrier<PIPE_V>();
            }
            activeRows = pairCount;
        }
    }

    __aicore__ inline void ExpandNhwcPattern(const LocalTensor<float> &stats,
        uint32_t statOffset, uint32_t rowCount, const LocalTensor<float> &dst)
    {
        Adds(dst, stats[statOffset], 0.0f, c_);
        PipeBarrier<PIPE_V>();
        uint32_t copiedRows = 1;
        while (copiedRows < rowCount) {
            const uint32_t copyRows = rowCount - copiedRows > copiedRows
                ? copiedRows : rowCount - copiedRows;
            Adds(dst[static_cast<uint64_t>(copiedRows) * c_], dst, 0.0f,
                copyRows * c_);
            PipeBarrier<PIPE_V>();
            copiedRows += copyRows;
        }
    }

    __aicore__ inline void ExpandNhwcPatternInput(const LocalTensor<float> &stats,
        uint32_t statOffset, uint32_t rowCount, const LocalTensor<DT_X> &dst)
    {
        Cast(dst, stats[statOffset], RoundMode::CAST_NONE, c_);
        PipeBarrier<PIPE_V>();
        uint32_t copiedRows = 1;
        while (copiedRows < rowCount) {
            const uint32_t copyRows = rowCount - copiedRows > copiedRows
                ? copiedRows : rowCount - copiedRows;
            Adds(dst[static_cast<uint64_t>(copiedRows) * c_], dst,
                static_cast<DT_X>(0), copyRows * c_);
            PipeBarrier<PIPE_V>();
            copiedRows += copyRows;
        }
    }

    __aicore__ inline bool CanVectorizeNhwcRows() const
    {
        return (c_ & 7U) == 0;
    }

    __aicore__ inline void FillNhwcPattern(const LocalTensor<float> &stats,
        uint32_t statOffset, uint32_t rowCount, const LocalTensor<float> &dst)
    {
        if (CanVectorizeNhwcRows()) {
            ExpandNhwcPattern(stats, statOffset, rowCount, dst);
            return;
        }
        uint32_t seedRows = 1;
        while (((seedRows * c_) & 7U) != 0) {
            ++seedRows;
        }
        if (seedRows > rowCount) {
            seedRows = rowCount;
        }
        const uint32_t seedCount = seedRows * c_;
        for (uint32_t i = 0; i < seedCount; ++i) {
            dst.SetValue(i, stats.GetValue(statOffset + i % c_));
        }
        PipeBarrier<PIPE_ALL>();
        uint32_t copiedRows = seedRows;
        while (copiedRows < rowCount) {
            const uint32_t copyRows = rowCount - copiedRows > copiedRows
                ? copiedRows : rowCount - copiedRows;
            Adds(dst[static_cast<uint64_t>(copiedRows) * c_], dst, 0.0f,
                copyRows * c_);
            PipeBarrier<PIPE_V>();
            copiedRows += copyRows;
        }
    }

    __aicore__ inline void AccumulateNhwcScalarPass(uint64_t base, bool variancePass)
    {
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> stats = statsBuf_.Get<float>();
        const uint64_t instanceLength = static_cast<uint64_t>(spatial_) * c_;
        const uint32_t sumOffset = variancePass ? 2 * channelStride_ : 0;
        const uint32_t compensationOffset = variancePass
            ? 3 * channelStride_ : channelStride_;

        for (uint64_t offset = 0; offset < instanceLength; offset += tileLength_) {
            const uint32_t count = MinTile(instanceLength - offset);
            LoadToFloat(xGm_, base + offset, count, value);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t channel = static_cast<uint32_t>((offset + i) % c_);
                float sample = value.GetValue(i);
                if (variancePass) {
                    sample = RoundScalarToInput(sample - stats.GetValue(channel));
                    sample = RoundScalarToInput(sample * sample);
                }
                const float oldSum = stats.GetValue(sumOffset + channel);
                const float compensation = stats.GetValue(compensationOffset + channel);
                const float adjusted = sample - compensation;
                const float newSum = oldSum + adjusted;
                stats.SetValue(compensationOffset + channel,
                    (newSum - oldSum) - adjusted);
                stats.SetValue(sumOffset + channel, newSum);
            }
        }
    }

    __aicore__ inline void AccumulateNhwcPass(uint64_t base, bool variancePass)
    {
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> aux = auxBuf_.Get<float>();
        LocalTensor<float> stats = statsBuf_.Get<float>();
        const uint32_t sumOffset = variancePass ? 2 * channelStride_ : 0;
        const uint32_t rowsPerTile = tileLength_ / c_;

        for (uint32_t rowOffset = 0; rowOffset < spatial_; rowOffset += rowsPerTile) {
            const uint32_t rowCount = spatial_ - rowOffset > rowsPerTile
                ? rowsPerTile : spatial_ - rowOffset;
            const uint32_t count = rowCount * c_;
            const uint64_t offset = base + static_cast<uint64_t>(rowOffset) * c_;
            LoadToFloat(xGm_, offset, count, value);
            if (variancePass) {
                FillNhwcPattern(stats, 0, rowCount, aux);
                Sub(value, value, aux, count);
                RoundLocalToInput(value, count);
                Mul(value, value, value, count);
                RoundLocalToInput(value, count);
            }
            ReduceNhwcRows(value, rowCount);
            Add(stats[sumOffset], stats[sumOffset], value, c_);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CalculateNhwcStats(uint64_t base)
    {
        LocalTensor<float> stats = statsBuf_.Get<float>();
        Duplicate(stats, 0.0f, STAT_ARRAY_COUNT * channelStride_);
        PipeBarrier<PIPE_ALL>();
        AccumulateNhwcPass(base, false);

        Muls(stats, stats, reciprocalSpatial_, c_);
        PipeBarrier<PIPE_V>();
        RoundLocalToInput(stats, c_);
        AccumulateNhwcPass(base, true);
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> stdValue = stats[channelStride_];
        LocalTensor<float> variance = stats[2 * channelStride_];
        Muls(variance, variance, reciprocalSpatial_, c_);
        PipeBarrier<PIPE_V>();
        RoundLocalToInput(variance, c_);
        for (uint32_t channel = 0; channel < c_; ++channel) {
            if (variance.GetValue(channel) < 0.0f) {
                variance.SetValue(channel, 0.0f);
            }
        }
        PipeBarrier<PIPE_ALL>();
        Adds(stdValue, variance, epsilon_, c_);
        RoundLocalToInput(stdValue, c_);
        Sqrt(stdValue, stdValue, c_);
        RoundLocalToInput(stdValue, c_);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t channel = 0; channel < c_; ++channel) {
            if (variance.GetValue(channel) + epsilon_ <= 0.0f) {
                stdValue.SetValue(channel, 1.0f);
            }
        }
    }

    __aicore__ inline void StoreNhwcStats(uint32_t instance)
    {
        LocalTensor<float> stats = statsBuf_.Get<float>();
        const uint64_t statBase = static_cast<uint64_t>(instance) * c_;
        for (uint32_t offset = 0; offset < c_; offset += tileLength_) {
            const uint32_t count = MinTile(c_ - offset);
            if (hasMean_) {
                StoreFromFloat(meanGm_, statBase + offset, count, stats[offset]);
            }
            if (hasVariance_) {
                StoreFromFloat(varianceGm_, statBase + offset, count,
                    stats[2 * channelStride_ + offset]);
            }
        }
    }

    __aicore__ inline void CacheNhwcAffine(const GlobalTensor<DT_X> &src,
        uint32_t mode, uint32_t instance, const LocalTensor<float> &cache)
    {
        if (mode == 1 || mode == 2) {
            const uint64_t offset = mode == 1 ? 0 : static_cast<uint64_t>(instance) * c_;
            LoadToFloat(src, offset, c_, cache);
        } else if (mode == 3) {
            LoadToFloat(src, 0, 1, cache);
            const float scalar = cache.GetValue(0);
            Duplicate(cache, scalar, c_);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void PrepareNhwcAffine(uint32_t instance)
    {
        LocalTensor<float> stats = statsBuf_.Get<float>();
        CacheNhwcAffine(gammaGm_, gammaMode_, instance, stats[2 * channelStride_]);
        CacheNhwcAffine(betaGm_, betaMode_, instance, stats[3 * channelStride_]);
    }

    __aicore__ inline void NormalizeNhwcHalf(uint64_t base)
    {
        LocalTensor<DT_X> value = rawBuf_.Get<DT_X>();
        LocalTensor<DT_X> aux = auxBuf_.Get<DT_X>();
        LocalTensor<float> stats = statsBuf_.Get<float>();
        const uint32_t rowsPerTile = tileLength_ / c_;

        for (uint32_t rowOffset = 0; rowOffset < spatial_; rowOffset += rowsPerTile) {
            const uint32_t rowCount = spatial_ - rowOffset > rowsPerTile
                ? rowsPerTile : spatial_ - rowOffset;
            const uint32_t count = rowCount * c_;
            const uint64_t offset = static_cast<uint64_t>(rowOffset) * c_;
            LoadRaw(xGm_, base + offset, count, value);
            ExpandNhwcPatternInput(stats, 0, rowCount, aux);
            Sub(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            ExpandNhwcPatternInput(stats, channelStride_, rowCount, aux);
            Div(value, value, aux, count);
            PipeBarrier<PIPE_V>();

            if (gammaMode_ != 0 && gammaMode_ != 4) {
                ExpandNhwcPatternInput(stats, 2 * channelStride_, rowCount, aux);
            } else {
                const uint64_t affineOffset = gammaMode_ == 0 ? base + offset : offset;
                LoadRaw(gammaGm_, affineOffset, count, aux);
            }
            Mul(value, value, aux, count);
            PipeBarrier<PIPE_V>();

            if (betaMode_ != 0 && betaMode_ != 4) {
                ExpandNhwcPatternInput(stats, 3 * channelStride_, rowCount, aux);
            } else {
                const uint64_t affineOffset = betaMode_ == 0 ? base + offset : offset;
                LoadRaw(betaGm_, affineOffset, count, aux);
            }
            Add(value, value, aux, count);
            PipeBarrier<PIPE_V>();
            StoreRaw(yGm_, base + offset, count, value);
        }
    }

    __aicore__ inline void NormalizeNhwc(uint32_t instance, uint64_t base)
    {
        LocalTensor<float> value = valueBuf_.Get<float>();
        LocalTensor<float> aux = auxBuf_.Get<float>();
        LocalTensor<float> stats = statsBuf_.Get<float>();
        const uint32_t rowsPerTile = tileLength_ / c_;

        for (uint32_t rowOffset = 0; rowOffset < spatial_; rowOffset += rowsPerTile) {
            const uint32_t rowCount = spatial_ - rowOffset > rowsPerTile
                ? rowsPerTile : spatial_ - rowOffset;
            const uint32_t count = rowCount * c_;
            const uint64_t offset = static_cast<uint64_t>(rowOffset) * c_;
            LoadToFloat(xGm_, base + offset, count, value);
            FillNhwcPattern(stats, 0, rowCount, aux);
            Sub(value, value, aux, count);
            RoundLocalToInput(value, count);
            FillNhwcPattern(stats, channelStride_, rowCount, aux);
            Div(value, value, aux, count);
            RoundLocalToInput(value, count);

            if (gammaMode_ != 0 && gammaMode_ != 4) {
                FillNhwcPattern(stats, 2 * channelStride_, rowCount, aux);
            } else {
                const uint64_t affineOffset = gammaMode_ == 0 ? base + offset : offset;
                LoadToFloat(gammaGm_, affineOffset, count, aux);
            }
            Mul(value, value, aux, count);
            RoundLocalToInput(value, count);

            if (betaMode_ != 0 && betaMode_ != 4) {
                FillNhwcPattern(stats, 3 * channelStride_, rowCount, aux);
            } else {
                const uint64_t affineOffset = betaMode_ == 0 ? base + offset : offset;
                LoadToFloat(betaGm_, affineOffset, count, aux);
            }
            Add(value, value, aux, count);
            PipeBarrier<PIPE_ALL>();
            StoreFromFloat(yGm_, base + offset, count, value);
        }
    }

    __aicore__ inline void ProcessNhwc()
    {
        const uint64_t instanceLength = static_cast<uint64_t>(spatial_) * c_;
        for (uint32_t instance = GetBlockIdx(); instance < n_; instance += blockDim_) {
            const uint64_t base = static_cast<uint64_t>(instance) * instanceLength;
            CalculateNhwcStats(base);
            StoreNhwcStats(instance);
            PrepareNhwcAffine(instance);
            NormalizeNhwc(instance, base);
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> rawBuf_;
    TBuf<TPosition::VECCALC> valueBuf_;
    TBuf<TPosition::VECCALC> auxBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> statsBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;
    TQue<TPosition::VECIN, 1> xQueue_;
    TQue<TPosition::VECIN, 1> gammaQueue_;
    TQue<TPosition::VECIN, 1> betaQueue_;
    TQue<TPosition::VECOUT, 1> yQueue_;
    GlobalTensor<DT_X> xGm_;
    GlobalTensor<DT_X> gammaGm_;
    GlobalTensor<DT_X> betaGm_;
    GlobalTensor<DT_X> yGm_;
    GlobalTensor<DT_X> meanGm_;
    GlobalTensor<DT_X> varianceGm_;
    uint64_t length_ = 0;
    uint32_t n_ = 0;
    uint32_t c_ = 0;
    uint32_t channelStride_ = 0;
    uint32_t spatial_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t blockDim_ = 1;
    float epsilon_ = 0.0f;
    float reciprocalSpatial_ = 0.0f;
    bool isNchw_ = false;
    uint32_t gammaMode_ = 0;
    uint32_t betaMode_ = 0;
    bool hasMean_ = false;
    bool hasVariance_ = false;
    bool useDoubleBuffer_ = false;
};

template <typename DT_X>
__global__ __aicore__ void instance_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
    GM_ADDR mean, GM_ADDR variance, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(InstanceNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(InstanceNormTilingData, tilingData, tiling);
    KernelInstanceNorm<DT_X> op;
    op.Init(x, gamma, beta, y, mean, variance, tilingData);
    op.Process();
}
