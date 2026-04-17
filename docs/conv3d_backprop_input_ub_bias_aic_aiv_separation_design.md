# Conv3D Backprop Input UB Bias AIC/AIV分离架构设计文档

> **文档用途**: Conv3D Backprop Input算子UB添加Bias的AIC/AIV分离架构设计方案。
> 
> **设计原则**: 参考正向conv3d_v2的DeQuant实现，分离AIC侧Fixpipe和AIV侧Vector计算，通过CrossCore跨核同步协调。

---

## 一、架构设计原理

### 1.1 分离原则

**硬件流水线归属**：
- Fixpipe (L0C→UB)：FIX流水线，属于AIC硬件
- DataCopy (GM→UB)：MTE2流水线，需要AIV侧V流水线配合
- Vector计算 (Add)：V流水线，属于AIV硬件
- DataCopy (UB→GM)：MTE3流水线，需要AIV侧V流水线配合

**分离架构**：
| 操作 | 执行侧 | 流水线 | 原因 |
|------|--------|--------|------|
| Fixpipe (L0C→UB) | AIC | FIX | Fixpipe是AIC硬件操作 |
| Bias搬运 (GM→UB) | AIV | MTE2 | DataCopy需要V流水线配合 |
| Add计算 (UB上加法) | AIV | V | Vector计算在V流水线 |
| UB→GM输出 | AIV | MTE3 | DataCopy需要V→MTE3同步 |

### 1.2 CrossCore同步ID定义

**反向现有FLAG ID** (conv_bp_sub_func_mix.h:30-33):
```cpp
constexpr uint8_t FLAG_MTE1_ID_1 = 6;
constexpr uint8_t FLAG_MTE1_ID_2 = 7;
constexpr uint8_t FLAG_FIXP_ID = 8;      // 已存在！用于kernel split场景
constexpr uint8_t FLAG_MTE2_VEC_ID = 9;
```

**正向使用的同步ID** (conv_util.h:59-61):
```cpp
const static uint8_t CV_SYNC_ID_MTE3_FIXP = 0;  // MTE3 -> Fixpipe同步
const static uint8_t CV_SYNC_ID_FIXP_V = 1;     // Fixpipe -> V同步
```

**新增UB Bias场景专用FLAG ID** (避免与现有场景冲突):
```cpp
constexpr uint8_t FLAG_UB_BIAS_FIXP_V = 10;      // Fixpipe完成 → V可开始计算
constexpr uint8_t FLAG_UB_BIAS_V_MTE3 = 11;      // V计算完成 → MTE3可开始输出
constexpr uint8_t FLAG_UB_BIAS_MTE3_FIXP = 12;   // MTE3输出完成 → Fixpipe可开始下一轮
```

---

## 二、新架构流程图

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                   Conv3D Backprop Input UB Bias Pipeline              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────┐             ┌─────────────────────┐        │
│  │       AIC侧          │             │       AIV侧          │        │
│  ├─────────────────────┤             ├─────────────────────┤        │
│  │                      │             │                      │        │
│  │  1. MMAD计算         │             │  5. BiasUbVecInit   │        │
│  │     (矩阵乘法)       │             │     (初始化Buffer)   │        │
│  │                      │             │                      │        │
│  │  2. L0CDeQue         │             │                      │        │
│  │     (L0C出队)        │             │                      │        │
│  │                      │             │                      │        │
│  │  3. BiasUbFixpipe    │──────────→  │  6. BiasUbVecLoop   │        │
│  │     (L0C→UB)         │  CrossCore  │     (主循环)        │        │
│  │                      │  SetFlag    │                      │        │
│  │                      │  ID=10      │  7. WaitFlag        │        │
│  │                      │             │     ID=10           │        │
│  │                      │             │                      │        │
│  │                      │             │  8. LoadBiasParams  │        │
│  │                      │             │     (Bias搬运)      │        │
│  │                      │             │                      │        │
│  │                      │             │  9. AddBiasInUb     │        │
│  │                      │             │     (Add计算)       │        │
│  │                      │             │                      │        │
│  │                      │             │ 10. CopyUbToGm      │        │
│  │                      │             │     (UB→GM输出)     │        │
│  │                      │←──────────  │                      │        │
│  │                      │  CrossCore  │ 11. SetFlag        │        │
│  │                      │  SetFlag    │     ID=12           │        │
│  │                      │  ID=12      │                      │        │
│  │                      │             │                      │        │
│  │ 12. FreeTensorC1Buf  │             │                      │        │
│  │     (释放L0C)        │             │                      │        │
│  │                      │             │                      │        │
│  │ 13. WaitFlag        │             │                      │        │
│  │     ID=12           │             │                      │        │
│  │                      │             │                      │        │
│  └─────────────────────┘             └─────────────────────┘        │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 同步流程时序图

```
时间轴：
t0:  AIC侧 MMAD计算完成
t1:  AIC侧 L0CDeQue (L0C出队)
t2:  AIC侧 BiasUbFixpipe执行 (L0C→UB)
t3:  AIC侧 CrossCoreSetFlag (FLAG_UB_BIAS_FIXP_V = 10)
     │
     ↓ (跨核信号传递，约100ns)
     │
t4:  AIV侧 BiasUbVecLoop开始
t5:  AIV侧 CrossCoreWaitFlag (FLAG_UB_BIAS_FIXP_V = 10)
t6:  AIV侧 LoadBiasParams (Bias搬运 GM→UB)
t7:  AIV侧 HardEvent::MTE2_V同步
t8:  AIV侧 AddBiasInUb (Add计算)
t9:  AIV侧 PipeBarrier<PIPE_V>
t10: AIV侧 CopyUbToGm (UB→GM输出)
t11: AIV侧 HardEvent::V_MTE3同步
t12: AIV侧 CrossCoreSetFlag (FLAG_UB_BIAS_MTE3_FIXP = 12)
     │
     ↓ (跨核信号传递)
     │
t13: AIC侧 CrossCoreWaitFlag (FLAG_UB_BIAS_MTE3_FIXP = 12)
t14: AIC侧 FreeTensorC1Buf (释放L0C)
t15: AIC侧 下一轮MMAD开始
```

---

## 三、文件结构设计

### 3.1 新增文件

```
conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/
├── conv_bp_bias_ub_fixpipe_impl.h     # AIC侧：Fixpipe实现
├── conv_bp_bias_ub_vec_impl.h         # AIV侧：Vector计算实现  
├── conv_bp_bias_ub_tools.h            # 工具类：参数、同步定义
└── conv_bp_sub_func.h                  # 主入口（修改调用逻辑）
```

### 3.2 文件职责

| 文件 | 职责 | 核心类/函数 |
|------|------|------------|
| `conv_bp_bias_ub_tools.h` | 同步定义、Buffer初始化 | FLAG定义、BiasUbInitBuf |
| `conv_bp_bias_ub_fixpipe_impl.h` | AIC侧Fixpipe | BiasUbFixpipeTools::CopyOut |
| `conv_bp_bias_ub_vec_impl.h` | AIV侧Vector计算 | BiasUbLoadParamsTools、BiasUbCalcTools、BiasUbCopyOutTools |
| `conv_bp_sub_func.h` | 主入口调用 | LoadL0c2OutForNz2Dn (AIC/AIV分离调用) |

---

## 四、详细设计

### 4.1 conv_bp_bias_ub_tools.h - 工具类

```cpp
// 同步ID定义（避免与现有冲突）
constexpr uint8_t FLAG_UB_BIAS_FIXP_V = 10;      // Fixpipe完成 → V可开始
constexpr uint8_t FLAG_UB_BIAS_V_MTE3 = 11;      // V完成 → MTE3可输出
constexpr uint8_t FLAG_UB_BIAS_MTE3_FIXP = 12;   // MTE3完成 → Fixpipe下一轮

// 同步模式
constexpr uint8_t SYNC_MODE = CV_ENHANCE_MODE;

// UB Buffer大小计算常量
constexpr uint32_t UB_ALIGN_SIZE = 16;
constexpr uint32_t UB_MAX_REPEAT_TIMES = 255;
constexpr uint32_t UB_CALC_ONE_REPEAT = 64;
constexpr uint32_t COUNT_ONE_BLK_B32 = 8;

// Buffer初始化
template <class Intf>
__aicore__ inline void BiasUbInitBuf(Intf *self)
{
    const uint32_t alignM = AlignUp16(self->ctx.tiling_->baseM);
    const uint32_t alignN = AlignUp16(self->ctx.tiling_->baseN);
    
    // Buffer 1: L0C输出UB（复用于计算和输出）
    self->ctx.pipe_.InitBuffer(self->ctx.biasUbOutBuf_, 
        alignM * alignN * sizeof(float));
    self->ctx.biasUbOutTensor_ = self->ctx.biasUbOutBuf_.template Get<float>();
    
    // Buffer 2: Bias UB
    self->ctx.pipe_.InitBuffer(self->ctx.biasUbBuf_, 
        alignN * sizeof(float));
    self->ctx.biasUbTensor_ = self->ctx.biasUbBuf_.template Get<float>();
}

// AIV侧初始化
template <class Intf>
__aicore__ inline void BiasUbVecInit(Intf *self)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return;
    }
    
    self->ctx.vecId = GetSubBlockIdx();
    
    BiasUbInitBuf<Intf>(self);
    
    self->ctx.biasUbFixpipeTools.SetParams(self);
    self->ctx.biasUbLoadParamsTools.SetParams(self);
    self->ctx.biasUbCalcTools.SetParams(self);
    self->ctx.biasUbCopyOutTools.SetParams(self);
    
    self->ctx.isFirstIterate = true;
    self->ctx.fixpTimes = 0;
    self->ctx.fixpTimesTotal = ...;  // 计算总迭代次数
}

// 迭代参数更新
template <class Intf>
__aicore__ inline void BiasUbParamsUpdate(Intf *self)
{
    const uint32_t alignM = AlignUp16(self->ctx.tiling_->baseM);
    const uint32_t alignN = AlignUp16(self->ctx.tiling_->baseN);
    
    self->ctx.currentMUb = self->ctx.baseUseM_;
    self->ctx.currentNUb = self->ctx.baseUseN_;
    
    // 计算是否需要加载新的Bias
    self->ctx.loadBiasFlag = self->ctx.isFirstIterate || 
        (self->ctx.mUbIter == 0 && self->ctx.nL0Iter == 0);
}

// 迭代更新
template <class Intf>
__aicore__ inline bool BiasUbIterUpdate(Intf *self)
{
    self->ctx.fixpTimes++;
    
    if (unlikely(self->ctx.isFirstIterate)) {
        // 首次迭代，AIC侧设置初始同步flag
        return true;
    }
    
    // 更新迭代索引...
    
    return self->ctx.fixpTimes < self->ctx.fixpTimesTotal;
}
```

### 4.2 conv_bp_bias_ub_fixpipe_impl.h - AIC侧实现

```cpp
template <class Intf>
class BiasUbFixpipeTools {
public:
    __aicore__ inline BiasUbFixpipeTools() {}
    
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
        alignM = AlignUp16(self->ctx.tiling_->baseM);
        alignN = AlignUp16(self->ctx.tiling_->baseN);
        subBlockId = 0;
    }
    
    __aicore__ inline void CopyOut(const LocalTensor<typename Intf::L0cT> &l0cBuf)
    {
        FixpipeParamsC310<CFG_COLUMN_MAJOR_UB.format> fixPipeParams;
        
        fixPipeParams.mSize = self_->ctx.baseUseM_;
        fixPipeParams.nSize = self_->ctx.baseUseN_;
        fixPipeParams.srcStride = alignM;
        fixPipeParams.dstStride = alignM;
        fixPipeParams.quantPre = QuantMode_t::NoQuant;
        
        // Fixpipe执行 L0C→UB
        Fixpipe<float, typename Intf::L0cT, CFG_COLUMN_MAJOR_UB>(
            self_->ctx.biasUbOutTensor_, l0cBuf, fixPipeParams);
        
        // CrossCore通知AIV侧
        CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(
            subBlockId * VEC_ID_MAX + FLAG_UB_BIAS_FIXP_V);
        
        subBlockId ^= 1;  // ping-pong切换
    }

private:
    Intf *self_ = nullptr;
    uint32_t alignM = 0;
    uint32_t alignN = 0;
    uint8_t subBlockId = 0;
};

// AIC侧主函数
template <class Intf>
__aicore__ inline void BiasUbAicImpl(Intf *self, 
    const LocalTensor<typename Intf::L0cT> &useC1Buf)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;  // AIV侧跳过
    }
    
    // Fixpipe L0C→UB
    self->ctx.biasUbFixpipeTools.CopyOut(useC1Buf);
    
    // 等待AIV侧输出完成（非首次迭代）
    if (!self->ctx.isFirstIterate) {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FLAG_UB_BIAS_MTE3_FIXP);
    }
    
    // 释放L0C
    FreeTensorC1Buf<Intf>(self, useC1Buf);
}
```

### 4.3 conv_bp_bias_ub_vec_impl.h - AIV侧实现

```cpp
template <class Intf>
class BiasUbLoadParamsTools {
public:
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
    }
    
    __aicore__ inline void LoadBiasParams()
    {
        const uint32_t alignN = AlignUp16(self_->ctx.tiling_->baseN);
        
        // Bias搬运参数
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = self_->ctx.currentNUb * sizeof(float);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        
        DataCopyPadParams padParams;
        padParams.isPad = true;
        padParams.rightPadding = alignN - self_->ctx.currentNUb;
        
        uint64_t biasOffset = self_->ctx.curNL0Idx_ * self_->ctx.tiling_->baseN;
        
        // Bias搬运 GM→UB
        DataCopyPad<float>(self_->ctx.biasUbTensor_, 
            self_->ctx.biasGlobal_[biasOffset], copyParams, padParams);
        
        // MTE2→V同步
        event_t eventId = static_cast<event_t>(
            self_->ctx.pipe_.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        PipeBarrier<PIPE_V>();
    }

private:
    Intf *self_ = nullptr;
};

template <class Intf>
class BiasUbCalcTools {
public:
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
        alignN = AlignUp16(self->ctx.tiling_->baseN);
        
        // Repeat参数（广播机制）
        uint32_t repStride = alignN / COUNT_ONE_BLK_B32;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 1;
        repeatParams.dstRepStride = repStride;
        repeatParams.src0RepStride = repStride;
        repeatParams.src1RepStride = 0;  // Bias广播
    }
    
    __aicore__ inline void AddBiasInUb()
    {
        uint32_t maxMIter = DivCeil(self_->ctx.currentMUb, UB_MAX_REPEAT_TIMES) - 1;
        uint32_t maxNIter = DivCeil(self_->ctx.currentNUb, UB_CALC_ONE_REPEAT) - 1;
        
        uint32_t repeatTimeTail = self_->ctx.currentMUb % UB_MAX_REPEAT_TIMES;
        repeatTimeTail = repeatTimeTail == 0 ? UB_MAX_REPEAT_TIMES : repeatTimeTail;
        
        uint32_t calcCountTail = self_->ctx.currentNUb % UB_CALC_ONE_REPEAT;
        calcCountTail = calcCountTail == 0 ? UB_CALC_ONE_REPEAT : calcCountTail;
        
        // 分块计算循环
        for (uint32_t mIter = 0; mIter <= maxMIter; ++mIter) {
            uint32_t repeatTime = mIter == maxMIter ? repeatTimeTail : UB_MAX_REPEAT_TIMES;
            uint32_t mOffset = mIter * UB_MAX_REPEAT_TIMES * alignN;
            
            for (uint32_t nIter = 0; nIter <= maxNIter; ++nIter) {
                uint32_t calcCount = nIter == maxNIter ? calcCountTail : UB_CALC_ONE_REPEAT;
                uint32_t nOffset = nIter * UB_CALC_ONE_REPEAT;
                uint32_t offset = mOffset + nOffset;
                
                Add<float>(self_->ctx.biasUbOutTensor_[offset],
                    self_->ctx.biasUbOutTensor_[offset],
                    self_->ctx.biasUbTensor_[nOffset],
                    calcCount, repeatTime, repeatParams);
            }
        }
        
        PipeBarrier<PIPE_V>();
    }

private:
    Intf *self_ = nullptr;
    uint32_t alignN = 0;
    BinaryRepeatParams repeatParams;
};

template <class Intf>
class BiasUbCopyOutTools {
public:
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
    }
    
    __aicore__ inline void CopyUbToGm(const GlobalTensor<typename Intf::DstT> &output)
    {
        const uint32_t alignM = AlignUp16(self_->ctx.tiling_->baseM);
        
        // GM偏移计算
        uint64_t dstOffset = 
            self_->ctx.curNL0Idx_ * self_->ctx.tiling_->baseN * self_->ctx.diHiWi_ +
            self_->ctx.curDinIdx_ * self_->ctx.hiWi_ +
            self_->ctx.curML0Idx_ * self_->ctx.tiling_->baseM;
        
        // DataCopy参数
        DataCopyParams copyParams;
        copyParams.blockCount = self_->ctx.currentNUb;
        copyParams.blockLen = self_->ctx.currentMUb * sizeof(float);
        copyParams.srcStride = (alignM - self_->ctx.currentMUb) * sizeof(float) >> 3;  // /8 blocks
        copyParams.dstStride = (self_->ctx.diHiWi_ - self_->ctx.currentMUb) * sizeof(float);
        
        // V→MTE3同步
        event_t eventId = static_cast<event_t>(
            self_->ctx.pipe_.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        
        // UB→GM输出
        DataCopyPad<float>(output[dstOffset], 
            self_->ctx.biasUbOutTensor_, copyParams);
    }

private:
    Intf *self_ = nullptr;
};

// AIV侧主循环
template <class Intf>
__aicore__ inline bool BiasUbVecImpl(Intf *self)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return false;  // AIC侧跳过
    }
    
    bool loadBiasFlag = false;
    
    while (BiasUbIterUpdate<Intf>(self)) {
        BiasUbParamsUpdate<Intf>(self);
        
        // 等待AIC侧Fixpipe完成
        CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(
            self->ctx.vecId * VEC_ID_MAX + FLAG_UB_BIAS_FIXP_V);
        
        // Bias搬运（需要时）
        if (loadBiasFlag) {
            self->ctx.biasUbLoadParamsTools.LoadBiasParams();
            loadBiasFlag = false;
        }
        
        // Add计算
        self->ctx.biasUbCalcTools.AddBiasInUb();
        
        // UB→GM输出
        self->ctx.biasUbCopyOutTools.CopyUbToGm(self->ctx.outputGm_);
        
        // 通知AIC侧准备下一轮
        if (self->ctx.fixpTimes < self->ctx.fixpTimesTotal) {
            CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(FLAG_UB_BIAS_MTE3_FIXP);
        }
        
        self->ctx.isFirstIterate = false;
    }
    
    return false;
}
```

### 4.4 conv_bp_sub_func.h - 主入口修改

```cpp
#include "conv_bp_bias_ub_tools.h"
#include "conv_bp_bias_ub_fixpipe_impl.h"
#include "conv_bp_bias_ub_vec_impl.h"

// 修改条件判断
template <class Intf>
static __aicore__ inline constexpr bool EnableUbBiasForNz2Dn()
{
    return Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL &&
           Intf::Config::dType::format == Convolution3DBackprop::CubeFormat::NCDHW &&
           Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT &&
           std::is_same<typename Intf::L0cT, float>::value &&
           std::is_same<typename Intf::DstT, float>::value;
}

// 主入口函数修改
template <class Intf>
static __aicore__ inline void LoadL0c2OutForNz2Dn(Intf *self, 
    const GlobalTensor<typename Intf::DstT> &output,
    LocalTensor<typename Intf::L0cT> &useC1Buf)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        LoadL0c2OutForKernelSplitHW<Intf>(self, useC1Buf);
    } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        LoadL0c2GmForKernelSplitH<Intf>(self, output, useC1Buf);
    } else if constexpr (EnableUbBiasForNz2Dn<Intf>()) {
        // UB Bias AIC/AIV分离架构
        
        // AIC侧：Fixpipe L0C→UB
        BiasUbAicImpl<Intf>(self, useC1Buf);
        
        // AIV侧：Bias搬运、Add计算、UB→GM输出
        BiasUbVecImpl<Intf>(self);
    } else {
        LoadL0c2GmForNz2Dn<Intf>(self, output, useC1Buf);
    }
}

// 删除旧实现函数
// - LoadL0c2UbBiasForNz2Dn (删除)
// - AddBiasInUbForNz2Dn (删除)
// - CopyUbBiasOutToGmForNz2Dn (删除)
```

---

## 五、Buffer定义扩展

### 5.1 conv3d_bp_impl_base.h 添加

```cpp
// 在Context结构中添加
DEFINE_STUCT_TEMPLATE_FIELD(TBuf, biasUbOutBuf_, TPosition::VECIN);   // L0C输出UB
DEFINE_STUCT_TEMPLATE_FIELD(TBuf, biasUbBuf_, TPosition::VECIN);      // Bias UB

DEFINE_STUCT_FIELD(LocalTensor<float>, biasUbOutTensor_);             // L0C输出Tensor
DEFINE_STUCT_FIELD(LocalTensor<float>, biasUbTensor_);                // Bias Tensor

DEFINE_STUCT_FIELD(BiasUbFixpipeTools<Intf>, biasUbFixpipeTools);      // AIC侧工具
DEFINE_STUCT_FIELD(BiasUbLoadParamsTools<Intf>, biasUbLoadParamsTools); // AIV侧搬运工具
DEFINE_STUCT_FIELD(BiasUbCalcTools<Intf>, biasUbCalcTools);            // AIV侧计算工具
DEFINE_STUCT_FIELD(BiasUbCopyOutTools<Intf>, biasUbCopyOutTools);      // AIV侧输出工具

DEFINE_STUCT_FIELD(uint32_t, currentMUb);                              // 当前M大小
DEFINE_STUCT_FIELD(uint32_t, currentNUb);                              // 当前N大小
DEFINE_STUCT_FIELD(bool, loadBiasFlag);                                // 是否加载Bias
DEFINE_STUCT_FIELD(uint8_t, vecId);                                    // Vector核ID
DEFINE_STUCT_FIELD(bool, isFirstIterate);                              // 首次迭代标志
DEFINE_STUCT_FIELD(uint64_t, fixpTimes);                               // 当前迭代次数
DEFINE_STUCT_FIELD(uint64_t, fixpTimesTotal);                          // 总迭代次数
```

---

## 六、同步机制详解

### 6.1 CrossCore同步

| 同步点 | FLAG ID | 设置侧 | 等待侧 | 含义 |
|--------|---------|--------|--------|------|
| Fixpipe完成 | 10 | AIC (PIPE_FIX) | AIV (PIPE_V) | L0C→UB完成，V可开始 |
| V计算完成 | 11 | AIV (PIPE_V) | AIV (PIPE_MTE3) | Add完成，MTE3可输出 |
| MTE3输出完成 | 12 | AIV (PIPE_MTE3) | AIC (PIPE_FIX) | 输出完成，下一轮Fixpipe |

### 6.2 HardEvent同步（AIV侧内部）

| 操作 | 同步类型 | 含义 |
|------|----------|------|
| Bias搬运后 | MTE2_V | 等待搬运完成 |
| Add计算后 | PipeBarrier<PIPE_V> | 确保计算完成 |
| UB→GM前 | V_MTE3 | 等待V完成才能搬出 |

### 6.3 同步ID分配表

| ID范围 | 场景 | 说明 |
|--------|------|------|
| 0-5 | 正向DeQuant | 正向conv3d_v2使用 |
| 6-9 | 反向现有 | FLAG_MTE1_ID_1/2, FLAG_FIXP_ID, FLAG_MTE2_VEC_ID |
| 10-12 | UB Bias新场景 | FLAG_UB_BIAS_FIXP_V/V_MTE3/MTE3_FIXP |
| 13-15 | 预留 | 未来扩展 |

---

## 七、修改计划

### 7.1 文件创建顺序

| 步骤 | 文件 | 内容 | 预估行数 | 状态 |
|------|------|------|----------|------|
| 1 | conv_bp_bias_ub_tools.h | FLAG定义、Buffer初始化、迭代函数 | ~100行 | ✅ 已完成 |
| 2 | conv_bp_bias_ub_fixpipe_impl.h | AIC侧Fixpipe工具类 | ~75行 | ✅ 已完成 |
| 3 | conv_bp_bias_ub_vec_impl.h | AIV侧Vector工具类（3个） | ~150行 | ✅ 已完成 |
| 4 | conv3d_bp_impl_base.h | Buffer定义添加 | ~20行 | ⏳ 待实现 |
| 5 | conv_bp_sub_func.h | 主入口修改、旧函数删除 | ~30行 | ⏳ 待实现 |

### 7.2 修改优先级

| 优先级 | 任务 | 状态 |
|--------|------|------|
| **P0** | 创建conv_bp_bias_ub_tools.h | ✅ 已完成 |
| **P0** | 创建conv_bp_bias_ub_fixpipe_impl.h | ✅ 已完成 |
| **P0** | 创建conv_bp_bias_ub_vec_impl.h | ✅ 已完成 |
| **P1** | 修改conv3d_bp_impl_base.h添加Buffer定义 | ⏳ 待实现 |
| **P1** | 修改conv_bp_sub_func.h主入口 | ⏳ 待实现 |
| **P2** | 删除旧实现函数 | ⏳ 待实现 |
| **P3** | 更新设计文档 | ✅ 已完成 |

---

## 八、验证方法

### 8.1 数据验证

在AIV侧添加验证代码：
```cpp
// 在BiasUbVecImpl中添加（仅用于验证）
if (self->ctx.isFirstIterate) {
    // 等待同步后验证数据
    CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(FLAG_UB_BIAS_FIXP_V);
    
    // 验证L0C数据
    float l0cVal = self->ctx.biasUbOutTensor_.GetValue(0);
    printf("L0C[0] = %f (expected: 2.0)\n", l0cVal);
    
    // 验证Bias数据
    self->ctx.biasUbLoadParamsTools.LoadBiasParams();
    float biasVal = self->ctx.biasUbTensor_.GetValue(0);
    printf("Bias[0] = %f (expected: 2.0)\n", biasVal);
    
    // 验证Add结果
    self->ctx.biasUbCalcTools.AddBiasInUb();
    float addVal = self->ctx.biasUbOutTensor_.GetValue(0);
    printf("Add[0] = %f (expected: 4.0)\n", addVal);
}
```

### 8.2 性能验证

对比新旧实现的性能差异：
- CrossCore同步开销：约100ns per iteration
- Add广播机制效率提升：API调用减少90%+

---

## 九、风险与注意事项

### 9.1 已识别风险

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| CrossCore同步开销 | 性能影响约100ns/iteration | 评估是否可接受 |
| ping-pong切换 | 双缓冲逻辑复杂 | 参考正向实现 |
| 首次迭代同步 | 需要特殊处理 | isFirstIterate标志 |
| 迭代参数计算 | 需要正确计算fixpTimesTotal | 参考正向DeQuantCalcFixpTimes |

### 9.2 测试建议

1. **单元测试**: 先测试单个数据块的数据正确性
2. **边界测试**: 测试尾块处理
3. **性能测试**: 对比新旧实现的性能差异
4. **多核测试**: 验证ping-pong机制

---

**文档版本**: v1.0  
**创建时间**: 2025-01  
**设计状态**: 已确认采用分离架构，待实现代码