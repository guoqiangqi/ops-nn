# GM访存位置详细标注

## 代码中所有直接GM访存位置标注

### 1. GetPosOffset() 函数 - 4处GM访存

```198:212:experimental/loss/optimized_transducer/op_kernel/optimized_transducer.h
__aicore__ inline int64_t OptimizedTransducer::GetPosOffset(int32_t sampleIdx, int32_t t, int32_t u)
{
    int32_t T = logitLengthsGm.GetValue(sampleIdx);  // [GM-1] 读取logit长度
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;  // [GM-2] 读取target长度

    int64_t offset = 0;
    for (int32_t s = 0; s < sampleIdx; ++s) {
        int32_t Ts = logitLengthsGm.GetValue(s);  // [GM-3] 循环中重复读取
        int32_t Us = targetLengthsGm.GetValue(s) + 1;  // [GM-4] 循环中重复读取
        offset += Ts * Us;
    }

    offset += t * U + u;
    return offset * vocabSize_;
}
```

**问题**: 

- 每次调用都要遍历前面的sample，重复读取长度信息
- 在ComputeAlpha/Beta/Grad中被频繁调用，造成大量重复访存

### 2. GetTargetLabel() 函数 - 1处GM访存

```219:222:experimental/loss/optimized_transducer/op_kernel/optimized_transducer.h
__aicore__ inline int32_t OptimizedTransducer::GetTargetLabel(int32_t sample, int32_t targetIdx)
{
    return targetsGm.GetValue(sample * maxTargetLength_ + targetIdx);  // [GM-5] 读取target标签
}
```

**问题**: 

- 单元素访存，效率低
- 在多个地方被调用，累计约10+次

### 3. ComputeAlpha() 函数 - 约20处GM访存

```244:291:experimental/loss/optimized_transducer/op_kernel/optimized_transducer.h
__aicore__ inline void OptimizedTransducer::ComputeAlpha()
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();

    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        int32_t T = logitLengthsGm.GetValue(sample);  // [GM-6] 每个sample读取一次
        int32_t U = targetLengthsGm.GetValue(sample) + 1;  // [GM-7] 每个sample读取一次

        int64_t offset00 = GetPosOffset(sample, 0, 0);  // 内部有GM访存
        alphaGm.SetValue(offset00 / vocabSize_, 0.0f);  // [GM-8] 写入alpha初始值

        for (int32_t u = 1; u < U; ++u) {
            int64_t offsetCur = GetPosOffset(sample, 0, u);  // 内部有GM访存
            int64_t offsetPrev = GetPosOffset(sample, 0, u - 1);  // 内部有GM访存
            int32_t label = GetTargetLabel(sample, u - 1);  // [GM-9] 通过函数调用
            float logPLabel = logProbGm.GetValue(offsetPrev + label);  // [GM-10] 读取logProb
            float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);  // [GM-11] 读取alpha
            alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPLabel);  // [GM-12] 写入alpha
        }

        for (int32_t t = 1; t < T; ++t) {
            int64_t offsetCur = GetPosOffset(sample, t, 0);  // 内部有GM访存
            int64_t offsetPrev = GetPosOffset(sample, t - 1, 0);  // 内部有GM访存
            float logPBlank = logProbGm.GetValue(offsetPrev + blankIdx_);  // [GM-13] 读取logProb
            float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);  // [GM-14] 读取alpha
            alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPBlank);  // [GM-15] 写入alpha
        }

        for (int32_t t = 1; t < T; ++t) {
            for (int32_t u = 1; u < U; ++u) {
                int64_t offsetCur = GetPosOffset(sample, t, u);  // 内部有GM访存
                int64_t offsetFromT = GetPosOffset(sample, t - 1, u);  // 内部有GM访存
                int64_t offsetFromU = GetPosOffset(sample, t, u - 1);  // 内部有GM访存
                float logPBlank = logProbGm.GetValue(offsetFromT + blankIdx_);  // [GM-16] 读取logProb
                int32_t label = GetTargetLabel(sample, u - 1);  // [GM-17] 通过函数调用
                float logPLabel = logProbGm.GetValue(offsetFromU + label);  // [GM-18] 读取logProb
                float alphaFromT = alphaGm.GetValue(offsetFromT / vocabSize_) + logPBlank;  // [GM-19] 读取alpha
                float alphaFromU = alphaGm.GetValue(offsetFromU / vocabSize_) + logPLabel;  // [GM-20] 读取alpha
                float alphaCur = LogAdd(alphaFromT, alphaFromU);
                alphaGm.SetValue(offsetCur / vocabSize_, alphaCur);  // [GM-21] 写入alpha
            }
        }

        int64_t offsetEnd = GetPosOffset(sample, T - 1, U - 1);  // 内部有GM访存
        float loss = -alphaGm.GetValue(offsetEnd / vocabSize_);  // [GM-22] 读取alpha
        lossGm.SetValue(sample, loss);  // [GM-23] 写入loss
    }
}
```

**统计**: 

- 直接GM访存: 约20次/position
- 通过GetPosOffset间接访存: 每个position约6-9次（取决于位置）

### 4. ComputeBeta() 函数 - 约20处GM访存

```293:336:experimental/loss/optimized_transducer/op_kernel/optimized_transducer.h
__aicore__ inline void OptimizedTransducer::ComputeBeta()
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();

    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        int32_t T = logitLengthsGm.GetValue(sample);  // [GM-24] 每个sample读取一次
        int32_t U = targetLengthsGm.GetValue(sample) + 1;  // [GM-25] 每个sample读取一次

        int64_t offsetEnd = GetPosOffset(sample, T - 1, U - 1);  // 内部有GM访存
        betaGm.SetValue(offsetEnd / vocabSize_, 0.0f);  // [GM-26] 写入beta初始值

        for (int32_t u = U - 2; u >= 0; --u) {
            int64_t offsetCur = GetPosOffset(sample, T - 1, u);  // 内部有GM访存
            int64_t offsetNext = GetPosOffset(sample, T - 1, u + 1);  // 内部有GM访存
            int32_t label = GetTargetLabel(sample, u);  // [GM-27] 通过函数调用
            float logPLabel = logProbGm.GetValue(offsetNext + label);  // [GM-28] 读取logProb
            float betaNext = betaGm.GetValue(offsetNext / vocabSize_);  // [GM-29] 读取beta
            betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPLabel);  // [GM-30] 写入beta
        }

        for (int32_t t = T - 2; t >= 0; --t) {
            int64_t offsetCur = GetPosOffset(sample, t, U - 1);  // 内部有GM访存
            int64_t offsetNext = GetPosOffset(sample, t + 1, U - 1);  // 内部有GM访存
            float logPBlank = logProbGm.GetValue(offsetNext + blankIdx_);  // [GM-31] 读取logProb
            float betaNext = betaGm.GetValue(offsetNext / vocabSize_);  // [GM-32] 读取beta
            betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPBlank);  // [GM-33] 写入beta
        }

        for (int32_t t = T - 2; t >= 0; --t) {
            for (int32_t u = U - 2; u >= 0; --u) {
                int64_t offsetCur = GetPosOffset(sample, t, u);  // 内部有GM访存
                int64_t offsetToT = GetPosOffset(sample, t + 1, u);  // 内部有GM访存
                int64_t offsetToU = GetPosOffset(sample, t, u + 1);  // 内部有GM访存
                float logPBlank = logProbGm.GetValue(offsetToT + blankIdx_);  // [GM-34] 读取logProb
                int32_t label = GetTargetLabel(sample, u);  // [GM-35] 通过函数调用
                float logPLabel = logProbGm.GetValue(offsetToU + label);  // [GM-36] 读取logProb
                float betaToT = betaGm.GetValue(offsetToT / vocabSize_) + logPBlank;  // [GM-37] 读取beta
                float betaToU = betaGm.GetValue(offsetToU / vocabSize_) + logPLabel;  // [GM-38] 读取beta
                float betaCur = LogAdd(betaToT, betaToU);
                betaGm.SetValue(offsetCur / vocabSize_, betaCur);  // [GM-39] 写入beta
            }
        }
    }
}
```

**统计**: 

- 直接GM访存: 约16次/position
- 通过GetPosOffset间接访存: 每个position约6-9次

### 5. ComputeGrad() 函数 - 约15处GM访存

```338:444:experimental/loss/optimized_transducer/op_kernel/optimized_transducer.h
__aicore__ inline void OptimizedTransducer::ComputeGrad()
{


    GlobalTensor<float>& logProbGm = GetLogProbGm();

    LocalTensor<float> gradVec = tempBuf2.Get<float>();
    LocalTensor<float> logProbVec = tempBuf1.Get<float>();

    // 计算第一个position的sample, t, u
    int32_t sample = 0;
    int32_t t = 0;
    int32_t u = 0;
    int64_t accumulatedPos = 0;
    for (int32_t s = 0; s < batchSize_; ++s) {
        int32_t Ts = logitLengthsGm.GetValue(s);  // [GM-40] 循环中读取长度（用户关注的位置）
        int32_t Us = targetLengthsGm.GetValue(s) + 1;  // [GM-41] 循环中读取长度
        int64_t positionsInSample = Ts * Us;

        if (posStart_ < accumulatedPos + positionsInSample) {
            sample = s;
            int64_t posInSample = posStart_ - accumulatedPos;
            t = static_cast<int32_t>(posInSample / Us);
            u = static_cast<int32_t>(posInSample % Us);
            break;
        }
        accumulatedPos += positionsInSample;
    }

    // 获取当前sample的T和U
    int32_t T = logitLengthsGm.GetValue(sample);  // [GM-42] 读取长度
    int32_t U = targetLengthsGm.GetValue(sample) + 1;  // [GM-43] 读取长度

    for (int64_t pos = posStart_; pos < posEnd_; ++pos) {
        int64_t offset = pos * vocabSize_;

        // 从 logProbGm 读取 log 概率
        AscendC::DataCopy(logProbVec, logProbGm[offset], vocabSize_);  // [GM-44] 批量读取（这是好的）

        float alpha = alphaGm.GetValue(pos);  // [GM-45] 读取alpha
        float betaCur = betaGm.GetValue(pos);  // [GM-46] 读取beta

        // 计算 beta_next
        float betaNext = 0.0f;
        if (t < T - 1 && u < U - 1) {
            int64_t offsetNextT = GetPosOffset(sample, t + 1, u);  // 内部有GM访存
            int64_t offsetNextU = GetPosOffset(sample, t, u + 1);  // 内部有GM访存
            int32_t label = GetTargetLabel(sample, u);  // [GM-47] 通过函数调用
            float logPBlank = logProbGm.GetValue(offsetNextT + blankIdx_);  // [GM-48] 读取logProb
            float logPLabel = logProbGm.GetValue(offsetNextU + label);  // [GM-49] 读取logProb
            float betaNextT = betaGm.GetValue(offsetNextT / vocabSize_) + logPBlank;  // [GM-50] 读取beta
            float betaNextU = betaGm.GetValue(offsetNextU / vocabSize_) + logPLabel;  // [GM-51] 读取beta
            betaNext = LogAdd(betaNextT, betaNextU);
        } else if (t < T - 1) {
            int64_t offsetNextT = GetPosOffset(sample, t + 1, u);  // 内部有GM访存
            float logPBlank = logProbGm.GetValue(offsetNextT + blankIdx_);  // [GM-52] 读取logProb
            betaNext = betaGm.GetValue(offsetNextT / vocabSize_) + logPBlank;  // [GM-53] 读取beta
        } else if (u < U - 1) {
            int64_t offsetNextU = GetPosOffset(sample, t, u + 1);  // 内部有GM访存
            int32_t label = GetTargetLabel(sample, u);  // [GM-54] 通过函数调用
            float logPLabel = logProbGm.GetValue(offsetNextU + label);  // [GM-55] 读取logProb
            betaNext = betaGm.GetValue(offsetNextU / vocabSize_) + logPLabel;  // [GM-56] 读取beta
        }

        float loss = lossGm.GetValue(sample);  // [GM-57] 读取loss

        // ... 计算grad ...

        AscendC::DataCopy(gradGm[offset], gradVec, vocabSize_);  // [GM-58] 批量写入（这是好的）

        // 更新 sample, t, u, T, U
        if (u < U - 1) {
            ++u;
        } else if (t < T - 1) {
            ++t;
            u = 0;
        } else {
            // 移动到下一个sample
            ++sample;
            if (sample < batchSize_) {
                T = logitLengthsGm.GetValue(sample);  // [GM-59] 读取长度
                U = targetLengthsGm.GetValue(sample) + 1;  // [GM-60] 读取长度
                t = 0;
                u = 0;
            }
        }
    }
}
```

**统计**: 

- 直接GM访存: 约20次/position（包括循环初始化）
- 批量访存（DataCopy）: 2次/position（这是好的模式）

## 访存模式总结

### 高频访存（每个position多次）

1. **logProbGm**: 每个position约3-5次单元素读取
2. **alphaGm/betaGm**: 每个position约2-4次读写
3. **GetPosOffset内部**: 每个position约6-9次长度信息读取

### 中频访存（每个sample一次）

1. **logitLengthsGm/targetLengthsGm**: 每个sample读取1-2次
2. **lossGm**: 每个sample读取1次

### 低频访存（整个batch一次）

1. **targetsGm**: 通过GetTargetLabel调用，累计约10+次

## 优化重点

1. **优先级1**: 预加载长度信息（logitLengthsGm, targetLengthsGm）
2. **优先级2**: 批量加载logProb数据（logProbGm）
3. **优先级3**: 优化GetPosOffset，避免重复计算
4. **优先级4**: 批量处理alpha/beta的边界情况
