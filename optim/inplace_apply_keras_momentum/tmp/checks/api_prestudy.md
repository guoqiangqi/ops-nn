# API 预研报告

> 算子: InplaceApplyKerasMomentum (arch35 / Ascend950)
> 代码文件:
> - op_kernel/inplace_apply_keras_momentum.cpp
> - op_kernel/arch35/inplace_apply_keras_momentum.h
> 文档来源: asc-devkit/docs/api/context/ (CANN 8.5.0, Atlas A3)

---

## 数据搬运

### DataCopyPad

- **函数签名**:
  - GM→Local: `template <typename T> void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& dataCopyParams, const DataCopyPadExtParams<T>& padParams)`
  - Local→GM: `template <typename T> void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& dataCopyParams)`
- **对齐要求**:
  - LocalTensor（dst/src）起始地址必须 **32 字节对齐**
  - GlobalTensor 起始地址 **无对齐约束**（支持非对齐搬运）
  - leftPadding、rightPadding 所占字节数均不能超过 32 字节
- **同步机制**:
  - GM→UB 搬运走 MTE2 流水，需配合 TQue 的 EnQue/DeQue 实现 MTE2↔V 自动同步
  - UB→GM 搬运走 MTE3 流水，VECIN EnQue/DeQue 不覆盖 V→MTE3 同步，需手动插入 PipeBarrier
- **参数限制**:
  - DataCopyExtParams.blockCount ∈ [1, 4095]
  - DataCopyExtParams.blockLen ∈ [1, 2097151]（单位：字节，支持非对齐）
  - srcStride/dstStride：源/目的为 VECIN/VECOUT 时单位为 dataBlock(32字节)，为 GM 时单位为字节
- **精度约束**: 纯数据搬运，无精度转换
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:231-233` — SCH_MODE=0 CopyIn: DataCopyPad GM→UB (var/accum/grad FP32)
  - `arch35/inplace_apply_keras_momentum.h:242-244` — SCH_MODE=1 CopyIn: DataCopyPad GM→UB (var/accum/grad half)
  - `arch35/inplace_apply_keras_momentum.h:310-311` — SCH_MODE=0 CopyOut: DataCopyPad UB→GM (var_out/accum_out FP32)
  - `arch35/inplace_apply_keras_momentum.h:321-322` — SCH_MODE=1 CopyOut: DataCopyPad UB→GM (var_out/accum_out half)

---

## 内存管理

### InitBuffer

- **函数签名**:
  - TQue: `template <class T> bool InitBuffer(T& que, uint8_t num, uint32_t len)`
  - TBuf: `template <TPosition bufPos> bool InitBuffer(TBuf<bufPos>& buf, uint32_t len)`
- **对齐要求**: len 不满足 32 字节对齐时，API 内部自动向上补齐至 32 字节对齐
- **参数限制**:
  - num=1 不开启 double buffer，num=2 开启 double buffer
  - 一个 kernel 中所有使用的 Buffer 数量之和不能超过 **64**
- **配对/同步要求**: InitBuffer 申请的内存会在 TPipe 对象析构时自动释放，无需手动释放
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:176-179` — FP32 buffer: inVarBuf, inAccumBuf, inGradBuf (num=1), nesterovBuf_
  - `arch35/inplace_apply_keras_momentum.h:184-188` — SCH_MODE=1 half buffer: inVarHalf, inAccumHalf, inGradHalf (num=2 double buffer), outVarHalf, outAccumHalf (num=1)

### AllocTensor

- **函数签名**: `template <typename T> LocalTensor<T> AllocTensor()` (non-inplace)
- **对齐要求**: 无额外对齐要求（由 InitBuffer 保证 32 字节对齐）
- **参数限制**: 同一个 TPosition 上所有 Queue 连续调用 AllocTensor 申请的 Tensor 数量不超过 **8** 个（A2/A3 系列）
- **配对/同步要求**: 必须与 FreeTensor 配对使用；non-inplace 接口分配的 Tensor 内容可能包含随机值
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:228-230` — SCH_MODE=0 FP32 AllocTensor (vL/aL/gL)
  - `arch35/inplace_apply_keras_momentum.h:239-241` — SCH_MODE=1 half AllocTensor (vH/aH/gH)
  - `arch35/inplace_apply_keras_momentum.h:248-250` — SCH_MODE=1 FP32 AllocTensor for Cast (vF/aF/gF)
  - `arch35/inplace_apply_keras_momentum.h:314-315` — SCH_MODE=1 VECOUT half AllocTensor (vH/aH for Cast output)

### FreeTensor

- **函数签名**: `template <typename T> void FreeTensor(LocalTensor<T>& tensor)`
- **配对/同步要求**: 与 AllocTensor 配对使用，释放通过 AllocTensor 分配的 Tensor
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:260-262` — SCH_MODE=1 half FreeTensor (vH/aH/gH，需 PipeBarrier<PIPE_MTE2> 确保 MTE2 完成读取)
  - `arch35/inplace_apply_keras_momentum.h:325-326` — SCH_MODE=1 VECOUT half FreeTensor (vH/aH，需 PipeBarrier<PIPE_MTE3> 确保 MTE3 完成写入)
  - `arch35/inplace_apply_keras_momentum.h:330-332` — FP32 VECIN FreeTensor (var_fp32/accum_fp32/grad_fp32)

### EnQue

- **函数签名**: `template <typename T> bool EnQue(const LocalTensor<T>& tensor)`
- **配对/同步要求**: 与 DeQue 配对使用，将 Tensor push 到队列，实现 MTE2↔V 或 V↔MTE3 自动同步
- **返回值**: true=入队成功，false=队列已满
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:234-236` — SCH_MODE=0 FP32 EnQue (vL/aL/gL)
  - `arch35/inplace_apply_keras_momentum.h:254-256` — SCH_MODE=1 FP32 EnQue after Cast (vF/aF/gF)

### DeQue

- **函数签名**: `template <typename T> LocalTensor<T> DeQue()` (non-inplace)
- **配对/同步要求**: 与 EnQue 配对使用；对空队列执行 DeQue 是异常行为（CPU 调测时报错）
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:277-279` — FP32 DeQue in ComputeAndCopyOut (var_fp32/accum_fp32/grad_fp32)

---

## 向量计算

### Cast

- **函数签名**: `template <typename T, typename U> void Cast(const LocalTensor<T>& dst, const LocalTensor<U>& src, const RoundMode& roundMode, const uint32_t count)`
- **对齐要求**: dst/src LocalTensor 起始地址需 **32 字节对齐**
- **参数限制**: repeatTime ∈ [0, 255]；dstRepStride/srcRepStride ∈ [0, 255]
- **RoundMode 选项**:
  | 枚举值 | 含义 |
  |--------|------|
  | CAST_NONE (0) | 有精度损失时等同 CAST_RINT，无精度损失时不舍入 |
  | CAST_RINT | 四舍六入五成双舍入 |
  | CAST_FLOOR | 向负无穷舍入 |
  | CAST_CEIL | 向正无穷舍入 |
  | CAST_ROUND | 四舍五入舍入 |
  | CAST_TRUNC | 向零舍入 |
  | CAST_ODD | 最近邻奇数舍入 |
- **精度转换规则**（与本算子相关）:
  - half→float: 使用 CAST_NONE，无精度损失（位映射）
  - float→half: 需选择舍入模式；CAST_ROUND 为四舍五入，溢出默认按饱和处理
  - bfloat16_t→float: 使用 CAST_NONE，无精度损失
  - float→bfloat16_t: 需选择舍入模式，溢出默认按饱和处理
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:251-253` — half→FP32 CAST_NONE 升精度（CopyIn SCH_MODE=1）
  - `arch35/inplace_apply_keras_momentum.h:317-318` — FP32→half CAST_ROUND 降精度（CopyOut SCH_MODE=1）

### Muls

- **函数签名**: `template <typename T> void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue, const int32_t& count)`
- **对齐要求**: dst/src LocalTensor 起始地址需 **32 字节对齐**
- **参数限制**:
  - dst 与 src 可别名（支持 in-place 操作）
  - scalarValue 数据类型需与 dst Tensor 元素类型一致
  - 支持数据类型: half/int16_t/float/int32_t
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:285` — accum = accum * momentum
  - `arch35/inplace_apply_keras_momentum.h:286` — grad = grad * lr
  - `arch35/inplace_apply_keras_momentum.h:297` — savedGrad = grad_fp32 * 1.0f（保存 lr*grad）
  - `arch35/inplace_apply_keras_momentum.h:298` — grad = accum_new * momentum（Nesterov 模式）

### Sub

- **函数签名**: `template <typename T> void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`
- **对齐要求**: 所有操作数起始地址需 **32 字节对齐**
- **参数限制**: src0/src1 数据类型需与 dst 一致；支持数据类型: half/int16_t/int32_t/float
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:287` — accum_new = accum*mom - grad*lr
  - `arch35/inplace_apply_keras_momentum.h:299` — nesterov_delta = mom*accum_new - lr*grad

### Add

- **函数签名**: `template <typename T> void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`
- **对齐要求**: 所有操作数起始地址需 **32 字节对齐**
- **参数限制**: src0/src1 数据类型需与 dst 一致；支持数据类型: half/int16_t/int32_t/float
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:292` — 标准模式: var_new = var + accum_new
  - `arch35/inplace_apply_keras_momentum.h:300` — Nesterov 模式: var_new = var + nesterov_delta

---

## 未匹配 API（代码中使用但不在核心清单中的）

### PipeBarrier
- **函数签名**: `template <pipe_t pipe> void PipeBarrier()`
- **功能**: 阻塞相同流水，具有数据依赖的相同流水之间需要插入此同步
- **约束**: Scalar 流水之间的同步由硬件自动保证，调用 `PipeBarrier<PIPE_S>()` 会引发硬件错误；开启自动同步时编译器自动插入 PIPE_V 同步
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:245` — `PipeBarrier<PIPE_ALL>()`: SCH_MODE=1 DataCopyPad(half) 后、Cast 前
  - `arch35/inplace_apply_keras_momentum.h:259` — `PipeBarrier<PIPE_MTE2>()`: half buf FreeTensor 前（half buf 无 EnQue/DeQue 语义，需手动确保 MTE2 完成读取）
  - `arch35/inplace_apply_keras_momentum.h:304` — `PipeBarrier<PIPE_ALL>()`: V 计算后、DataCopyPad 前（V→MTE3 手动同步）
  - `arch35/inplace_apply_keras_momentum.h:319` — `PipeBarrier<PIPE_ALL>()`: Cast(CAST_ROUND) 后、DataCopyPad 前
  - `arch35/inplace_apply_keras_momentum.h:324` — `PipeBarrier<PIPE_MTE3>()`: DataCopyPad 后、VECOUT half FreeTensor 前
  - `arch35/inplace_apply_keras_momentum.h:329` — `PipeBarrier<PIPE_MTE3>()`: DataCopyPad 后、FP32 VECIN FreeTensor 前

### GetValue (GlobalTensor)
- **函数签名**: `PrimType GetValue(const uint64_t offset) const`
- **功能**: 获取 GlobalTensor 相应偏移位置的值，返回 PrimType 类型的立即数（标量读 GM）
- **约束**: 如果 GetValue 的 GM 地址内容存在被外部改写的可能，需先调用 DataCacheCleanAndInvalid 确保 Cache 一致性
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:146` — `lrValue_ = lrGm.GetValue(0)`（读取 lr 标量）
  - `arch35/inplace_apply_keras_momentum.h:151` — `momentumValue_ = momGm.GetValue(0)`（读取 momentum 标量）

### SetGlobalBuffer
- **函数签名**: `void SetGlobalBuffer(__gm__ PrimType* buffer, uint64_t bufferSize)` 或 `void SetGlobalBuffer(__gm__ PrimType* buffer)`
- **功能**: 传入全局数据地址，初始化 GlobalTensor
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:145` — lrGm.SetGlobalBuffer (标量 lr，bufferSize=1)
  - `arch35/inplace_apply_keras_momentum.h:150` — momGm.SetGlobalBuffer (标量 momentum，bufferSize=1)
  - `arch35/inplace_apply_keras_momentum.h:162-166` — varGM/accumGM/gradGM/varOutGM/accumOutGM SetGlobalBuffer (带 blockOffset 偏移，bufferSize=blockLength_)

### GetBlockIdx
- **函数签名**: `int64_t GetBlockIdx()`
- **功能**: 获取当前核的 index，用于多核逻辑控制及多核偏移量计算
- **返回值**: [0, BlockDim-1]
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:136` — `uint32_t blockIdx = AscendC::GetBlockIdx()`（多余核早退判断）

### Get (TBuf)
- **函数签名**: `template <typename T> LocalTensor<T> Get()` 或 `template <typename T> LocalTensor<T> Get(uint32_t len)`
- **功能**: 从 TBuf 上获取指定长度的 Tensor（TBuf 无 EnQue/DeQue 队列语义，直接 Get 使用）
- **约束**: len*sizeof(T) 不能超过 TBuf 初始化时的长度；对同一个 TBuf 连续调用 Get 获取的 Tensor 首地址相同
- **代码中的使用位置**:
  - `arch35/inplace_apply_keras_momentum.h:296` — `auto savedGrad = nesterovBuf_.Get<float>()`（Nesterov 模式获取临时 buffer 保存 lr*grad）
