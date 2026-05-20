# AddRmsNormDynamicQuant 算子分析 (Ascend 910B)

## 1. 算子功能概述

`AddRmsNormDynamicQuant` 是一个**融合算子**，将以下三个操作合并为一次执行，减少中间张量的搬入搬出开销：

| 步骤 | 操作 | 说明 |
|------|------|------|
| ① Add | 残差连接 | `x = x1 + x2` |
| ② RMS Norm | 归一化（无去均值） | `y = x / RMS(x) * gamma + beta` |
| ③ Dynamic Quant | 按行对称量化 | `round(input / scale)`，`scale = row_max(abs) / 127` |

其中 RmsNorm 相比 LayerNorm 去掉了减去均值的部分，DynamicQuant 对每一行独立计算 scale 进行对称量化。

---

## 2. 计算公式

### 2.1 张量相加

$$x = x_1 + x_2$$

### 2.2 RMS 归一化

$$y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(x)}\cdot gamma+beta$$

$$\operatorname{Rms}(x)=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}$$

- `gamma`：权重张量，shape 必须与 x1 最后一维一致，且必须为 **1 维**
- `beta`：可选偏置项
- `epsilon`：防止除零，默认值 `1e-6`

### 2.3 Smooth Scale 应用

两路输出分别经过可选的 smooth_scale 缩放：

$$input1 =\begin{cases}
y\cdot smoothScale1Optional & smoothScale1Optional \neq null \\
y & smoothScale1Optional = null
\end{cases}$$

$$input2 =\begin{cases}
y\cdot smoothScale2Optional & smoothScale2Optional \neq null \\
y & smoothScale2Optional = null
\end{cases}$$

### 2.4 动态量化（按行对称量化）

每行独立计算 scale，然后量化到 int8 范围 [-127, 127]（int4 则为 [-7, 7]）：

$$scale1Out=\begin{cases}
\frac{row\_max(|input1|)}{127} & outputMask[0]=True\ \text{或}\ outputMask = null \\
\text{无效输出} & outputMask[0]=False
\end{cases}$$

$$y1Out=\begin{cases}
round\left(\frac{input1}{scale1Out}\right) & outputMask[0]=True\ \text{或}\ outputMask = null \\
\text{无效输出} & outputMask[0]=False
\end{cases}$$

第二路同理：

$$scale2Out=\begin{cases}
\frac{row\_max(|input2|)}{127} & outputMask[1]=True\ \text{或}\ (outputMask = null\ \&\&\ smoothScale1 \neq null\ \&\&\ smoothScale2 \neq null) \\
\text{无效输出} & \text{否则}
\end{cases}$$

$$y2Out=\begin{cases}
round\left(\frac{input2}{scale2Out}\right) & outputMask[1]=True\ \text{或}\ (outputMask = null\ \&\&\ smoothScale1 \neq null\ \&\&\ smoothScale2 \neq null) \\
\text{无效输出} & \text{否则}
\end{cases}$$

---

## 3. 输入输出参数

### 3.1 输入张量

| # | 索引常量 | 名称 | 类型 | 必要/可选 | Shape 约束 |
|---|----------|------|------|-----------|------------|
| 0 | `X1_IDX` | **x1** | FLOAT16 / BF16 | 必要 | ND，与 x2 shape 一致 |
| 1 | `X2_IDX` | **x2** | FLOAT16 / BF16 | 必要 | 与 x1 完全相同 |
| 2 | `GAMMA_IDX` | **gamma** | FLOAT16 / BF16 | 必要 | **必须 1 维**，值 = x1 最后一维大小 |
| 3 | `SMOOTH1_IDX` | **smooth_scale1** | FLOAT16 / BF16 | 可选 | 存在时必须与 gamma shape 一致 |
| 4 | `SMOOTH2_IDX` | **smooth_scale2** | FLOAT16 / BF16 | 可选 | 存在时必须与 gamma shape 一致 |
| 5 | `BETA_IDX` | **beta** | FLOAT16 / BF16 | 可选 | 存在时与 gamma 一致 |

#### 核心 Shape 约束（代码出处）

```cpp
// op_host/add_rms_norm_dynamic_quant_tiling.cpp:284-291
// 将 x1 的 shape 拆为 [前维度乘积(N), 最后一维(D)]
uint64_t numRow = 1;
uint64_t numCol = 1;
for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
    numRow *= xShape.GetDim(i);   // N: 前面的维度乘积
}
for (size_t i = 0; i < gammaDimNum; i++) {
    numCol *= gammaShape.GetDim(i); // D: gamma 的维度乘积
}
```

- **gamma 必须为 1 维**（`tiling.cpp:543-546`）
- **x1 和 x2 shape 完全一致**（`tiling.cpp:539-542`）
- **x1 最后一维必须等于 gamma 大小**（`tiling.cpp:549-555`）
- **smooth_scale1/smooth_scale2 存在时 shape 必须与 gamma 一致**（`tiling.cpp:325-338`）
- **当 output_mask 为空时，如果 smooth_scale2 存在则 smooth_scale1 必须也存在**（`tiling.cpp:341-345`）

### 3.2 输出张量

| # | 索引常量 | 名称 | 类型 | Shape | 说明 |
|---|----------|------|------|-------|------|
| 0 | `Y1_IDX` | **y1** | **INT8** / INT4 | 与 x1 完全一致 | 第一路量化输出 |
| 1 | `Y2_IDX` | **y2** | **INT8** / INT4 | 有 smooth_scale2 时 = x1 shape；否则 `{1}` | 第二路量化输出 |
| 2 | `X_IDX` | **x** | FLOAT16 / BF16 | 与 x1 完全一致 | x1 + x2 的中间结果 |
| 3 | `SCALE1_IDX` | **scale1** | **FLOAT32** | `[N]`（x1 去掉最后一维） | 每行的量化 scale |
| 4 | `SCALE2_IDX` | **scale2** | **FLOAT32** | 有 smooth_scale2 时 = scale1 shape；否则 `{1}` | 每行的量化 scale |

#### Shape 推导示例

```
x1     shape:  [4, 128, 1024]
gamma  shape:  [1024]

则:
  y1     shape:  [4, 128, 1024]   (与 x1 相同)
  y2     shape:  [4, 128, 1024]   (smooth_scale2 存在时)
  x      shape:  [4, 128, 1024]   (与 x1 相同)
  scale1 shape:  [4, 128]         (每行一个 scale)
  scale2 shape:  [4, 128]         (smooth_scale2 存在时)
```

### 3.3 属性

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| **epsilon** | FLOAT32 | `1e-6` | 防止除零的小常数 |
| **output_mask** | `ListBool` (长度 2) | `nullptr` | `[enable_y1, enable_y2]`，控制两路量化是否输出有效值 |
| **dst_type** | INT | `DT_INT8(=2)` | 指定 y1/y2 数据类型：2=int8, 3=int4 |

---

## 4. Kernel 计算流程

### 4.1 算子入口

```cpp
// op_kernel/add_rms_norm_dynamic_quant.cpp:19-42
extern "C" __global__ __aicore__ void add_rms_norm_dynamic_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2, GM_ADDR beta,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR outScale1, GM_ADDR outScale2,
    GM_ADDR workspace, GM_ADDR tiling)
```

910B 平台支持三种 Tiling 策略，按 **递进降级** 顺序检查，由 tilingKey 决定：

| tilingKey | 策略 | 触发条件 | 处理方式 |
|-----------|------|----------|----------|
| 1 | NORMAL | `rowStep >= 1`，UB 去掉权重后至少能放 **1 行**中间缓冲 | 每次处理 `firstDimPerLoop` 行（1~16） |
| 2 | SINGLE_ROW | NORMAL 失败，但 UB 总容量够放单行全部数据 | 每次处理 **1 行**，不沿 D 切分 |
| 3 | SLICE_D | 单行也放不下，D 维太大 | 沿 D 维切片，`lastDimSliceLen = 8864`（int4 为 8832） |

### 4.2 Block Tiling（N 维切分）

```cpp
// op_host/add_rms_norm_dynamic_quant_tiling.cpp:166-177
this->firstDimPerCore_ = CeilDiv(this->numFirstDim_, this->socCoreNums_);
this->useCore_ = CeilDiv(this->numFirstDim_, this->firstDimPerCore_);
this->firstDimPerCore_ = CeilDiv(this->numFirstDim_, this->useCore_);
this->firstDimPerCoreTail_ = this->numFirstDim_ - this->firstDimPerCore_ * (this->useCore_ - 1);
```

- 将 N 行尽量均匀分配给所有 AI Core
- 最后一个 Core 处理剩余行（tail）

### 4.3 Normal Kernel 主循环

```cpp
// op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h:59-89
void Process()
{
    CopyInWeights();   // ① 将 gamma, smooth1, smooth2, beta 从 GM 拷入 UB
    for (int32_t rowIdx1 = 0; rowIdx1 < rowMoveCnt1 - 1; ++rowIdx1) {
        CopyInX1X2(gmOffset, rowStep, elementCount); // ② 拷入 x1, x2
        AddX1X2(gmOffset, elementCount);             // ③ x1 + x2
        CopyOutX(gmOffset, rowStep, elementCount);   // ④ 写出 x (中间结果)
        ComputeRmsNorm(rowStep, elementCount, gammaLocal); // ⑤ RMS 归一化
        ComputeDynamicQuant(rowStep, elementCount);  // ⑥ 动态量化
        CopyOut(gmOffset, gmOffsetScale, rowStep);   // ⑦ 写出 y1/y2/scale1/scale2
    }
    // tail 处理...
}
```

### 4.4 Add: x1 + x2

```cpp
// op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h:93-116
void AddX1X2(int32_t gmOffset, int32_t elementCount)
{
    // 从 GM 拷入 x1 和 x2，排成 [x2 | x1] 的连续布局
    DataCopyExStride(x1x2LocalIn[0],           this->x2Gm[gmOffset], ...);  // 前半放 x2
    DataCopyExStride(x1x2LocalIn[elementCount], this->x1Gm[gmOffset], ...); // 后半放 x1

    // fp16/bf16 → fp32 提升精度
    Cast(xLocalFp32, x1Local, RoundMode::CAST_NONE, elementCount);
    Cast(yLocalFp32, x2Local, RoundMode::CAST_NONE, elementCount);

    // fp32 加法
    Add(xLocalFp32, xLocalFp32, yLocalFp32, elementCount);
}
```

### 4.5 RMS Norm 计算

```cpp
// op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h:168-210
void ComputeRmsNorm(int32_t nums, int32_t elementCount, LocalTensor<T>& gammaLocal)
{
    // 步骤 1：x^2（逐元素平方）
    Mul(yLocalFp32, xLocalFp32, xLocalFp32, elementCount);

    for (int32_t rid = 0; rid < nums; ++rid) {
        // 步骤 2：reduce sum → E(x^2)
        float squareSumTemp = ReduceSumHalfInterval(yLocalFp32[roundOffset], numLastDim);

        // 步骤 3：rstd = 1 / sqrt(E(x^2) / n + epsilon)
        float rstdLocalTemp = 1 / sqrt(squareSumTemp * aveNum + eps);

        // 步骤 4：x = x * rstd（归一化）
        Muls(xLocalFp32[roundOffset], xLocalFp32[roundOffset], rstdLocalTemp, numLastDim);
    }

    // 步骤 5：x = x * gamma（缩放）
    Cast(yLocalFp32, gammaLocal, RoundMode::CAST_NONE, numLastDim);
    for (int32_t rid = 0; rid < nums; ++rid) {
        Mul(xLocalFp32[roundOffset], xLocalFp32[roundOffset], yLocalFp32, numLastDim);
    }

    // 步骤 6（可选）：x = x + beta（偏置）
    if (betaFlag == 1) {
        LocalTensor<T> betaLocal = weightBuf04.Get<T>();
        Cast(yLocalFp32, betaLocal, RoundMode::CAST_NONE, numLastDim);
        for (int32_t rid = 0; rid < nums; ++rid) {
            Add(xLocalFp32[roundOffset], xLocalFp32[roundOffset], yLocalFp32, numLastDim);
        }
    }
}
```

关键优化：`aveNum = 1.0 / numLastDim` 在 host 端预先计算为 **avgFactor**，因此 `1/n * sum(x^2)` 变为 `sum(x^2) * avgFactor`，用乘法代替除法。

### 4.6 Dynamic Quant 计算

```cpp
// op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h:329-353
void ScaleTensor(LocalTensor<float>& srcTensor, LocalTensor<float>& tmpTensor,
                 LocalTensor<float>& scaleTensor, int32_t size, int32_t nums)
{
    // 步骤 1：取绝对值
    Abs(tmpTensor, srcTensor, size); // tmp ← |y * smooth|

    for (int32_t rid = 0; rid < nums; ++rid) {
        // 步骤 2：每行求最大值（reduce max）
        ReduceMaxInplace(tmpTensor[rid * numLastDimAligned], numLastDim);
        maxTemp = tmpTensor[rid * numLastDimAligned].GetValue(0);

        // 步骤 3：计算 scale = max / 127（int8）或 max / 7（int4）
        scaleTemp = this->quantMaxVal / maxTemp;  // quantMaxVal = 127 或 7

        // 存储 scaleOut = 1/scaleTemp = row_max / quantMaxVal（即公式中的 scaleOut）
        scaleTensor.SetValue(rid, 1 / scaleTemp);

        // 步骤 4：量化 = round(input * scaleTemp)
        Muls(srcSlice, srcSlice, scaleTemp, numLastDim);
    }
}
```

常量定义（`helper.h:28-29`）：

```cpp
constexpr float DYNAMIC_QUANT_DIVIDEND = 127.0;        // int8: [-127, 127]
constexpr float DYNAMIC_QUANT_DIVIDEND_INT4 = 7.0;     // int4: [-7, 7]
```

### 4.7 两路量化的条件控制

`doQuant1withFlag` 和 `doQuant2withFlag`（`normal_kernel.h:223-308`）通过标志位控制是否执行对应路的量化：

```cpp
// 第一路量化条件：旧模式 或 outputMask[0]==1
if (this->outQuant1Flag == 0 && !this->isOld) { return; }

// 第二路量化条件：双输出模式（旧模式且两个 smooth 都存在）或 outputMask[1]==1
if (this->outQuant2Flag == 0 && !this->oldDouble) { return; }
```

三路输出条件汇总（`base.h:69-72`）：

```cpp
this->isOld           = (outQuant1Flag == -1) && (outQuant2Flag == -1);  // output_mask 为空
this->oldDouble       = this->isOld && smooth1Exist && smooth2Exist;     // 旧双路模式
this->newSingleFirst  = smooth1Exist && (outQuant1Flag == 1);            // 新单路第一路
this->newSingleSecond = smooth2Exist && (outQuant2Flag == 1);            // 新单路第二路
```

### 4.8 写出结果

```cpp
// op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h:310-327
void CopyOut(int32_t gmOffset, int32_t gmOffsetScale, int32_t rowCount)
{
    // 写出 y1 到 GM
    if (this->isOld || (this->outQuant1Flag == 1)) {
        DataCopyEx(this->y1Gm[gmOffset], outQuant01, numLastDim, rowCount);
        DataCopyEx(this->outScale1Gm[gmOffsetScale], scale1Local, rowCount);
    }
    // 写出 y2 到 GM
    if (this->oldDouble || (this->outQuant2Flag == 1)) {
        DataCopyEx(this->y2Gm[gmOffset], outQuant02, numLastDim, rowCount);
        DataCopyEx(this->outScale2Gm[gmOffsetScale], scale2Local, rowCount);
    }
}
```

---

## 5. 数据流全景图

```
输入                                   计算流程                                  输出
════════════════════════════════════════════════════════════════════════════════════════

x1 (fp16/bf16) ─┐
                ├──►① x = x1 + x2 ───────────────►────────────────────► x (fp16/bf16)
x2 (fp16/bf16) ─┘                                  │
                                                   ▼
gamma (fp16/bf16) ───┐             ② y = x / RMS(x) * gamma (+ beta)
beta  (fp16/bf16) ───┘                             │
                        ┌──────────────────────────┼──────────────────────────┐
                        ▼                          ▼                          ▼
            ③ input1 = y * smooth1   ③ input2 = y * smooth2
                        │                          │
                        ▼                          ▼
            ④ row_max(|input1|)      ④ row_max(|input2|)
            ④ scale1 = max/127       ④ scale2 = max/127
                        │                          │
                        ▼                          ▼
            ⑤ y1 = round(input1      ⑤ y2 = round(input2
                   / scale1)                  / scale2)
                        │                          │
                        ▼                          ▼
                  y1 (int8/int4)            y2 (int8/int4)
                  scale1 (float32)          scale2 (float32)
```

---

## 6. Normal Tiling 的 UB 分配与判定

### 6.1 判定逻辑

```cpp
// op_host/add_rms_norm_dynamic_quant_tiling.cpp:381-411
bool CheckUbNormalTiling()
{
    // ① 扣除权重常驻开销
    if (betaFlag_ == 1) {
        ubConst = numLastDimAligned_ * dtSize_ * NUM_WITH_BETA + UB_RESERVED_BYTE;       // gamma + smooth1 + smooth2 + beta + 768B
    } else {
        ubConst = numLastDimAligned_ * dtSize_ * NUM_WITHOUT_BETA + UB_RESERVED_BYTE;    // gamma + smooth1 + smooth2 + 768B
    }
    int64_t ubAvaliable = ubSize_ - ubConst;

    // ② 每行每元素所需的 UB 字节数
    //    2*dtSize: x1 + x2（fp16/bf16，各 2B）
    //    2*dtSize: y1 + y2 输出缓冲（按 2B 估算）—— 注释 "2 rows for tmpBuffer" 指 xBufFp32 和 yBufFp32
    //    1*sizeof(float): xBufFp32（计算主力缓冲区）
    //    1*sizeof(float): yBufFp32（临时辅助缓冲区）
    int64_t coexistingRowsNum = 2 * dtSize_ + 2 * dtSize_ + 1 * sizeof(float) + 1 * sizeof(float);

    // ③ 每行总 UB 开销 = 每元素开销 × D + 2 个 scale float
    int64_t rowCommons = coexistingRowsNum * numLastDimAligned_ + 2 * sizeof(float);

    // ④ 判定：可用 UB 至少能放下 1 行
    int64_t rowStep = ubAvaliable / rowCommons;
    bool ret = (rowStep >= 1);   // ← 关键：至少一行即可
    if (ret) {
        firstDimPerLoop_ = (rowStep <= MAX_ROW_STEP) ? rowStep : MAX_ROW_STEP; // 最多 16 行
        ubTilingPolicy_ = UB_TILING_POLICY::NORMAL;
    }
    return ret;
}
```

**判定条件：`rowStep >= 1`，即去掉权重常驻开销后，UB 至少能同时容纳 1 行的中间缓冲即可命中 Normal 策略。**

### 6.2 UB 内存布局

```
UB Layout（以 1 行、无 beta 为例）:
┌────────────────────────────────────────────┐
│  weightBuf01: gamma      [D × 2B]          │  ← 权重区（常驻整个 kernel）
│  weightBuf02: smooth1    [D × 2B]          │     optional, smooth1Exist 决定
│  weightBuf03: smooth2    [D × 2B]          │     optional, smooth2Exist 决定
│  weightBuf04: beta       [D × 2B]          │     (betaFlag==1 时存在)
├────────────────────────────────────────────┤
│  inRowsQue:  [x2 | x1]  [rowStep × D × 4B] │  ← 单缓冲(BUFFER_NUM=1), 前半 x2, 后半 x1
├────────────────────────────────────────────┤
│  xBufFp32:   计算主缓冲  [rowStep × D × 4B] │  ← Add/RMS/quant 共用(float32)
├────────────────────────────────────────────┤
│  yBufFp32:   临时缓冲    [rowStep × D × 4B] │  ← smooth/中间计算(float32)
├────────────────────────────────────────────┤
│  scalesBuf:  scale1+2   [2×ceil(rowStep/8)×8 × 4B]│ ← 每行一对 scale(float32)
├────────────────────────────────────────────┤
│  outRowsQue: [y1 | y2]  [rowStep × D × 1B×2]│ ← 单缓冲(BUFFER_NUM=1), 前半 y1, 后半 y2
└────────────────────────────────────────────┘
```

### 6.3 三种 Tiling 策略对比

Normal → SingleRow → SliceD 是**递进降级**关系，代码中按顺序检查：

```
CheckUbNormalTiling()      // rowStep >= 1 → NORMAL, firstDimPerLoop = max(1, min(rowStep, 16))
    ↓ 失败
CheckUbSingleRowTiling()   // UB 够放 1 行的全部数据但不支持多行 → SINGLE_ROW, firstDimPerLoop = 1
    ↓ 失败
CheckUbSliceDTiling()      // 1 行也放不下, 沿 D 维切片 → SLICE_D, lastDimSliceLen = 8864/8832(int4)
```

| 策略 | 触发条件 | 处理方式 |
|------|----------|----------|
| **NORMAL** (key=1) | `rowStep >= 1`，UB 至少容纳 1 行 | 按 `firstDimPerLoop` 行批量处理 |
| **SINGLE_ROW** (key=2) | UB 够放单行全部 D 的元素 | 每次只处理 1 行 |
| **SLICE_D** (key=3) | D 太大，单行也放不下 | 沿 D 维切片循环处理 |

---

## 7. Queue & Buffer 数据流详解

### 7.1 资源一览

```
声明位置 (normal_kernel.h:357-367):

    TQue<QuePosition::VECIN,  1>  inRowsQue;     // 输入队列, BUFFER_NUM=1
    TQue<QuePosition::VECOUT, 1>  outRowsQue;     // 输出队列, BUFFER_NUM=1
    TBuf<TPosition::VECCALC>      xBufFp32;       // 主力计算缓冲区
    TBuf<TPosition::VECCALC>      yBufFp32;       // 辅助计算缓冲区
    TBuf<TPosition::VECCALC>      weightBuf01;    // gamma
    TBuf<TPosition::VECCALC>      weightBuf02;    // smooth_scale1 (optional)
    TBuf<TPosition::VECCALC>      weightBuf03;    // smooth_scale2 (optional)
    TBuf<TPosition::VECCALC>      weightBuf04;    // beta (optional)
    TBuf<TPosition::VECCALC>      scalesBuf;      // 量化 scale 输出
```

**TQue vs TBuf 区别**：

| | TQue | TBuf |
|---|---|---|
| 操作方式 | `AllocTensor → EnQue → DeQue → FreeTensor` | `Get<T>()` 直接获取指针 |
| 生命周期 | 动态分配/释放，每次 Alloc 获得独立 tensor | 静态常驻，整个 kernel 期间有效 |
| 用途 | **数据搬运流水**（生产者-消费者模式） | **计算缓冲区**（随机读写） |
| 位置 | VECIN / VECOUT | VECCALC |

### 7.2 Init 阶段：Buffer 分配

```
                              Init 阶段
  ┌──────────────────────────────────────────────────────────────────────┐
  │                                                                      │
  │  weightBuf01 ← [D_aligned × sizeof(T)]          // gamma 常驻        │
  │  weightBuf02 ← [D_aligned × sizeof(T)]          // smooth1 常驻      │
  │  weightBuf03 ← [D_aligned × sizeof(T)]          // smooth2 常驻      │
  │  weightBuf04 ← [D_aligned × sizeof(T)]          // beta 常驻(可选)   │
  │                                                                      │
  │  inRowsQue   ← [1 × 2 × rowStep × D_aligned × sizeof(T)]            │
  │                 └─ BUFFER_NUM=1, 2× = x1分区 + x2分区                │
  │                                                                      │
  │  outRowsQue  ← [1 × 2 × rowStep × D_aligned × sizeof(T)]            │
  │                 └─ BUFFER_NUM=1, 2× = y1分区 + y2分区                │
  │                                                                      │
  │  xBufFp32    ← [rowStep × D_aligned × sizeof(float)]                │
  │  yBufFp32    ← [rowStep × D_aligned × sizeof(float)]                │
  │  scalesBuf   ← [2 × numRowsAligned × sizeof(float)]                 │
  │                 └─ scale1区 + scale2区                               │
  │                                                                      │
  └──────────────────────────────────────────────────────────────────────┘
```

### 7.3 单次迭代数据流全景

```
rowStep = 2 为例，一次处理 2 行

═══════════════════════════════════════════════════════════════════════════════════

 ① CopyInWeights() —— 只执行一次，循环前
 ─────────────────────────────────────────
   GM ──DataCopyEx──→ weightBuf01  [gamma]
   GM ──DataCopyEx──→ weightBuf02  [smooth1]   if exist
   GM ──DataCopyEx──→ weightBuf03  [smooth2]   if exist
   GM ──DataCopyEx──→ weightBuf04  [beta]      if betaFlag
   
   weightBuf01~04 在整个循环期间 **只读不写**


 ② CopyInX1X2()  —— 拷入 x1, x2
 ─────────────────────────────────────────
   inRowsQue.AllocTensor<T>() → x1x2LocalIn (指向 inRowsQue 内部)
   
   inRowsQue 布局 (1 × 2 × rowStep × D_aligned):
   ┌─────────────────────┬─────────────────────┐
   │  X2 区 (rowStep 行)  │  X1 区 (rowStep 行)  │
   │  rowStep × D × 2B   │  rowStep × D × 2B   │
   └─────────────────────┴─────────────────────┘
   
   GM ──DataCopyExStride──→ x1x2LocalIn[0]          (x2 填入前半)
   GM ──DataCopyExStride──→ x1x2LocalIn[elementCount] (x1 填入后半)
   
   inRowsQue.EnQue(x1x2LocalIn)    ← 入队，标记可消费


 ③ AddX1X2()  —— 加法 x = x1 + x2
 ─────────────────────────────────────────
   xBufFp32.Get<float>() → xLocalFp32   ╔══════════════════╗
   yBufFp32.Get<float>() → yLocalFp32   ║ 两个 TBuf 直接   ║
                                         ║ Get<>() 取指针   ║
   inRowsQue.DeQue<T>() → x1x2Local     ╚══════════════════╝
   │
   │  x1Local = x1x2Local[elementCount .. 2×elementCount-1]
   │  x2Local = x1x2Local[0 .. elementCount-1]
   │
   ├─ Cast: xBufFp32 ← x1Local    (fp16 → fp32)
   ├─ Cast: yBufFp32 ← x2Local    (fp16 → fp32)
   ├─ inRowsQue.FreeTensor()      ← 释放，inRowsQue 变空闲
   ├─ Add:  xBufFp32 ← xBufFp32 + yBufFp32    → x = x1 + x2
   
   此时占用状态:
   ┌────────────┬──────────────────────────────┐
   │ xBufFp32   │ x = x1+x2 (fp32)             │
   │ yBufFp32   │ x2 (fp32) ← 即将被覆写        │
   │ inRowsQue  │ 空闲                         │
   │ outRowsQue │ 空闲                         │
   └────────────┴──────────────────────────────┘


 ④ CopyOutX()  —— 写出中间结果 x 到 GM
 ─────────────────────────────────────────
   outRowsQue.AllocTensor<T>() → xOut
   │
   ├─ Cast: xOut ← xBufFp32    (fp32 → fp16/bf16)
   ├─ outRowsQue.EnQue(xOut)
   ├─ outRowsQue.DeQue<T>() → x
   ├─ GM ←──DataCopyExStride── x  (写出 x)
   └─ outRowsQue.FreeTensor(x)

   xBufFp32 不变，仍然保存 x = x1 + x2


 ⑤ ComputeRmsNorm()  —— RMS 归一化
 ─────────────────────────────────────────
   输入: xBufFp32 = x (fp32), weightBuf01 = gamma
   输出: xBufFp32 = y = x * rstd * gamma [+ beta]

   [xBufFp32]  ──Mul──→ [yBufFp32]      yBufFp32 = x²
                           │
            ReduceSumHalfInterval(yBufFp32[row]) → squareSum (Σx²)
                           │
            rstd = 1 / sqrt(squareSum * aveNum + eps)
                           │
            Muls: xBufFp32[row] *= rstd           xBufFp32 = x * rstd

   [weightBuf01] ──Cast──→ [yBufFp32]            yBufFp32 = gamma (fp32)
                           │
            Mul: xBufFp32[row] *= yBufFp32        xBufFp32 = x * rstd * gamma

   (if betaFlag)
   [weightBuf04] ──Cast──→ [yBufFp32]            yBufFp32 = beta (fp32)
                           │
            Add: xBufFp32[row] += yBufFp32        xBufFp32 = x * rstd * gamma + beta

   此时占用状态:
   ┌────────────┬──────────────────────────────┐
   │ xBufFp32   │ y (RMS Norm 结果, fp32)       │ ← 下一步量化的输入
   │ yBufFp32   │ beta 或 gamma (fp32)          │ ← 即将被覆写
   │ inRowsQue  │ 空闲                         │
   │ outRowsQue │ 空闲                         │
   └────────────┴──────────────────────────────┘


 ⑥ ComputeDynamicQuant()  —— 两路动态量化
 ─────────────────────────────────────────
   输入: xBufFp32 = y (fp32)
   输出: outRowsQue = [y1_quant | y2_quant], scalesBuf = [scale1 | scale2]

   ┌─── doQuant1withFlag ──────────────────────────────────────┐
   │                                                            │
   │  [yBufFp32]   ←── 作为工作缓冲区                            │
   │  [inRowsQue]  ←── AllocTensor<float>() → tmpFp32           │
   │  [outRowsQue] ←── AllocTensor<float>() → zLocalFp32        │
   │                   ┌─────────────┬─────────────┐            │
   │                   │ y1量化结果区  │ y2量化结果区  │            │
   │                   └─────────────┴─────────────┘            │
   │                                                            │
   │  if smooth1Exist:                                          │
   │    weightBuf02 ──Cast→ yBufFp32[末尾]  (smooth1 → fp32)    │
   │    Mul: yBufFp32[row] ← xBufFp32[row] * smooth1            │
   │  else:                                                     │
   │    Muls: yBufFp32[row] ← xBufFp32[row] * 1.0               │
   │                                                            │
   │  ScaleTensor(yBufFp32, tmpFp32, scale1Local):              │
   │    Abs(tmpFp32, yBufFp32)           → tmpFp32 = |y*smooth1|│
   │    ReduceMaxInplace(tmpFp32[row])   → max per row          │
   │    scale1 = 127 / max                                       │
   │    Muls(yBufFp32[row], scale1)      → 缩放                  │
   │                                                            │
   │  yBufFp32 ──Cast:RINT→int→Cast:NONE→half→Cast:TRUNC→      │
   │                                      outQuant01 (y1, int8) │
   │                                                            │
   │  inRowsQue.FreeTensor(tmpFp32)                             │
   │                                                            │
   │  注意: xBufFp32 全程 **只读不写**，保留 y 供 doQuant2 使用  │
   └────────────────────────────────────────────────────────────┘

   ┌─── doQuant2withFlag ──────────────────────────────────────┐
   │                                                            │
   │  [inRowsQue] ←── AllocTensor<float>() → tmpFp32 (复用)     │
   │                                                            │
   │  if smooth2Exist:                                          │
   │    weightBuf03 ──Cast→ tmpFp32  (smooth2 → fp32)           │
   │    Mul: xBufFp32[row] ← xBufFp32[row] * tmpFp32            │
   │  else:                                                     │
   │    Muls: xBufFp32[row] ← xBufFp32[row] * 1.0              │
   │                                                            │
   │  ScaleTensor(xBufFp32, tmpFp32, scale2Local):              │
   │    ← xBufFp32 **原地修改** (不再需要 y)                     │
   │                                                            │
   │  xBufFp32 ──Cast:RINT→int→half→Cast:TRUNC→                │
   │                               outQuant02 (y2, int8)        │
   │                                                            │
   │  inRowsQue.FreeTensor(tmpFp32)                             │
   └────────────────────────────────────────────────────────────┘

   outRowsQue.EnQue(zLocalFp32)  ← 入队 [y1_quant | y2_quant]


 ⑦ CopyOut()  —— 写出量化结果到 GM
 ─────────────────────────────────────────
   outRowsQue.DeQue<T_Y>() → outY12
   scalesBuf.Get<float>() → scaleLocal
   
   if quant1_enabled:
     GM[y1] ←──DataCopyEx── outY12[0 .. EC-1]              (y1)
     GM[scale1] ←──DataCopyEx── scaleLocal[0 .. rowCount-1] (scale1)
   
   if quant2_enabled:
     GM[y2] ←──DataCopyEx── outY12[EC .. 2*EC-1]           (y2)
     GM[scale2] ←──DataCopyEx── scaleLocal[numRowsAligned..] (scale2)
   
   outRowsQue.FreeTensor(outY12)
```

### 7.4 Buffer 状态转移表（一行迭代内）

```
Step          xBufFp32         yBufFp32        inRowsQue       outRowsQue
─────  ──────────────────  ────────────────  ──────────────  ──────────────
Init       空闲              空闲              空闲            空闲
② CopyIn   空闲              空闲              [x2|x1] EnQ     空闲
③ Add      x1+x2 (fp32)      x2 (fp32)        空闲(Free)      空闲
④ CopyOutX x1+x2 (不变)      x2 (不变)         空闲            临时 Alloc→Free
⑤ RMSNorm  y (结果)          gamma/beta(fp32)  空闲            空闲
⑥ Quant1   y (只读!)         quant1_working    临时 tmpFp32    Alloc [y1|y2]
⑥ Quant2   y*smooth2→量化    (不使用)          临时 tmpFp32    (同上)
⑦ CopyOut  (已覆写)          (不使用)          空闲            DeQ→Free
```

**关键设计决策**：

| 设计点 | 说明 |
|--------|------|
| doQuant1 不修改 xBufFp32 | 操作 yBufFp32，保留 y 供 doQuant2 使用 |
| doQuant2 原地修改 xBufFp32 | 不再需要 y，直接用 xBufFp32 省 buffer |
| inRowsQue 复用为 tmpFp32 | AddX1X2 后已 Free，量化阶段复用作 1 行临时的 fp32 缓冲（存 smooth2、Abs 中间结果） |
| outRowsQue 同时存 y1/y2 | `AllocTensor<float>` 后 `ReinterpretCast<T_Y>()`，前半段放 y1，后半段放 y2 |

### 7.5 一次迭代的完整调用链

```
Process() 循环体 (rowStep 行):

CopyInX1X2() ───── inRowsQue:  [空闲] → [x2|x1] → EnQue ────┐
AddX1X2()    ───── inRowsQue:  DeQue → x1x2Local              │
                  xBufFp32:    [空闲] → [x1+x2]                │
                  yBufFp32:    [空闲] → [x2]                   │
                  inRowsQue:   FreeTensor → [空闲]             │
CopyOutX()   ───── outRowsQue: Alloc → EnQ → DeQ → Free       │
                  GM[x] ← xBufFp32 (写出中间结果)              │
ComputeRmsNorm()   xBufFp32:   [x1+x2] → [y] (原地修改)       │
                   yBufFp32:   gamma/beta 中转                  │
ComputeDynamicQuant()                                           │
  doQuant1:        yBufFp32:   [y*smooth1] → [量化中间值]      │
                   inRowsQue:  Alloc→tmpFp32→Abs→ReduceMax     │
                   scalesBuf:  scale1                           │
                   outRowsQue: Alloc [y1|y2]                    │
  doQuant2:        xBufFp32:   [y] → [y*smooth2→量化] (覆盖)   │
                   inRowsQue:  Free→Alloc→tmpFp32 (复用)       │
                   scalesBuf:  scale2                           │
                   outRowsQue: DeQ→y1→GM, y2→GM                │
CopyOut()          outRowsQue: FreeTensor → [空闲]              │
────────────────────────────────────────────────────────────────┘
→ 进入下一轮迭代 (gmOffset += rowStep × D)
```

---

## 8. SingleRow 模板分析

### 8.1 触发条件

当 Normal Tiling 失败（`rowStep < 1`），但 UB 总容量 ≥ 单行需求时触发：

```cpp
// op_host/add_rms_norm_dynamic_quant_tiling.cpp:413-428
bool CheckUbSingleRowTiling()
{
    // 2 tmp buffer, 2 rows copy in and 1 rows copy out
    int64_t ubRequired = ((2 + 1 + 1) * this->dtSize_ + 2 * sizeof(float)) * this->numLastDimAligned_;
    ubRequired = ubRequired + 2L * ROW_FACTOR * sizeof(float);
    bool ret1 = (((int64_t)this->ubSize_) >= ubRequired);
    if (ret1) {
        this->firstDimPerLoop_ = 1;   // 每次只处理 1 行
        this->ubTilingPolicy_ = UB_TILING_POLICY::SINGLE_ROW;
    }
    return ret1;
}
```

- `2 * dtSize_`：inRowsQue 搬运 x1 + x2
- `1 * dtSize_`：yQue 暂存 x 输出
- `1 * dtSize_`：smoothBuf 常驻 smooth1
- `2 * sizeof(float)`：xBufFp32 + yBufFp32
- `2L * ROW_FACTOR * sizeof(float)`：scalesQue 批量 128 行的 scale

与 Normal 核心区别：**D 太大导致 `rowStep` 行放不下，只能每次处理 1 行**。

### 8.2 资源一览

```
声明位置 (single_row_kernel.h:292-300):

    TQue<QuePosition::VECIN,  1>  inRowsQue;    // 输入流水队列（复用度极高）
    TQue<QuePosition::VECOUT, 1>  yQue;         // 中间/量化输出队列
    TQue<QuePosition::VECOUT, 1>  scalesQue;    // scale 批量输出队列
    TBuf<TPosition::VECCALC>      xBufFp32;     // 仅 1 行 × D × 4B
    TBuf<TPosition::VECCALC>      yBufFp32;     // 仅 1 行 × D × 4B
    TBuf<TPosition::VECCALC>      smoothBuf;    // smooth1 常驻（1 行 × D × 2B）
```

### 8.3 Init 阶段：Buffer 分配

```
Init 阶段 (single_row_kernel.h:44-53):

  inRowsQue  ← [1 × 2 × D_aligned × sizeof(T)]    // x1区 + x2区
  yQue       ← [1 × 1 × D_aligned × sizeof(T)]    // 单区，复用于 x输出 和 y1/y2输出
  xBufFp32   ← [1 × D_aligned × sizeof(float)]    // 仅 1 行
  yBufFp32   ← [1 × D_aligned × sizeof(float)]    // 仅 1 行
  smoothBuf  ← [1 × D_aligned × sizeof(T)]        // smooth1 常驻
  scalesQue  ← [1 × 2 × 128 × sizeof(float)]      // 128行 scale1 + 128行 scale2
```

### 8.4 循环结构

Normal 模板是外层大循环 + rowStep 批处理；SingleRow 是**双层循环 + scale 批量写出**：

```cpp
void Process()
{
    // ① 一次性 load smooth1 到 smoothBuf（如果存在）
    if (smooth1 needed) {
        DataCopyEx(smoothBuf, smooth1Gm, numLastDim);
    }

    int32_t outLoopCount = rowWork / ROW_FACTOR;  // ROW_FACTOR = 128
    int32_t outLoopTail  = rowWork % ROW_FACTOR;

    for (int32_t loopIdx = 0; loopIdx < outLoopCount; ++loopIdx) {
        scalesLocalOut = scalesQue.AllocTensor<float>();  // 申请一批 scales

        for (int32_t innerIdx = 0; innerIdx < ROW_FACTOR; ++innerIdx) {  // 128 行
            CopyInX1X2(gmOffset);
            AddSingleRow(gmOffset);
            CopyInGamma();
            ComputeRmsNorm(gmOffset);
            CopyInSmooth();
            ComputeDynamicQuant(innerIdx, scalesLocalOut, gmOffset);
            CopyOut(gmOffset);
            gmOffset += numLastDim;
        }
        scalesQue.EnQue(scalesLocalOut);          // 128 行 scale 入队
        CopyOutScale(gmOffsetReduce, ROW_FACTOR); // 批量写出 128 行 scale 到 GM
        gmOffsetReduce += ROW_FACTOR;
    }
    // tail 处理（< 128 行）同理...
}
```

**与 Normal 的结构对比**：

| | Normal | SingleRow |
|---|---|---|
| 外层循环 | `for rowIdx < rowMoveCnt` | `for loopIdx < outLoopCount` |
| 内层循环 | 无（`rowStep` 行并行） | `for innerIdx < 128` 逐行串行 |
| 权重搬运 | 一次性拷入 TBuf 常驻 | **每行从 GM 流式拷入 inRowsQue** |
| Scale 写出 | 逐行写出 | **累积 128 行批量写出** |

### 8.5 inRowsQue 流水线：一队列多用途

SingleRow 最大的特点是 **inRowsQue 被高度复用为一根流水线**，在一行内先后传递不同数据：

```
一行内 inRowsQue 的 5 次周转:

  时刻         操作                       inRowsQue 内容        调用方
 ──────  ───────────────────────  ─────────────────────────  ────────────
  t1     AllocTensor<T>           [x1 | x2] (2×D×2B)       CopyInX1X2
  t2     EnQue → DeQue → Free     空闲                      AddSingleRow
  t3     AllocTensor<T>           [gamma] (D×2B)            CopyInGamma
  t4     DeQue → Free             空闲                      ComputeRmsNorm
  t5     (opt) Alloc → [beta]     [beta]                    CopyInBeta
  t6     DeQue → Free             空闲                      ComputeRmsNorm
  t7     AllocTensor<T>           [smooth2] (D×2B)          CopyInSmooth
  t8     DeQue → Free             空闲                      ComputeDynamicQuant
 ──────  ───────────────────────  ─────────────────────────  ────────────
```

对应的代码片段：

```cpp
// t1-t2: 搬运 x1/x2
void CopyInX1X2(int32_t gmOffset) {
    auto x1x2LocalIn = inRowsQue.AllocTensor<T>();
    DataCopyEx(x1x2LocalIn[0], x1Gm[gmOffset], numLastDim);                    // x1 放前半
    DataCopyEx(x1x2LocalIn[numLastDimAligned], x2Gm[gmOffset], numLastDim);    // x2 放后半
    inRowsQue.EnQue(x1x2LocalIn);
}

// t3: 搬运 gamma
void CopyInGamma() {
    auto gammaCopyIn = inRowsQue.AllocTensor<T>();
    DataCopyEx(gammaCopyIn[0], gammaGm, numLastDim);
    inRowsQue.EnQue(gammaCopyIn);
}

// t7: 搬运 smooth2（用于第二路量化）
void CopyInSmooth() {
    if (oldDouble || newSingleSecond) {
        auto smoothCopyIn = inRowsQue.AllocTensor<T>();
        DataCopyEx(smoothCopyIn[0], smooth2Gm, numLastDim);
        inRowsQue.EnQue(smoothCopyIn);
    }
}
```

### 8.6 yQue：一队列复用 x 输出和量化输出

```
yQue 在同一行内两次周转:

  ① AddSingleRow:  Alloc([x]) → EnQ → DeQ → DataCopyEx→GM[x] → Free
       存储: fp16/bf16 格式的 x = x1 + x2
       
  ② ComputeDynamicQuant:  Alloc([y1|y2]) → EnQ → 
       存储: [y1_quant(int8) | y2_quant(int8)]
       
  ③ CopyOut:  DeQ → y1→GM, y2→GM → Free
```

代码实现：

```cpp
// ① yQue 用于写出 x
void AddSingleRow(int32_t gmOffset) {
    // ... x1+x2 计算 ...
    auto xLocal = yQue.AllocTensor<T>();
    Cast(xLocal, xBufLocal, RoundMode::CAST_RINT, numLastDim);   // fp32 → fp16/bf16
    yQue.EnQue<T>(xLocal);
    auto x = yQue.DeQue<T>();
    DataCopyEx(this->xGm[gmOffset], x, numLastDim);              // 写出 x
    yQue.FreeTensor(x);
}

// ② yQue 用于量化输出
void ComputeDynamicQuant(...) {
    auto yLocal = yQue.AllocTensor<T_Y>();
    auto y1Local = yLocal[0];                          // 前半: y1
    auto y2Local = yLocal[numLastDimAligned];           // 后半: y2
    // ... 量化计算填充 y1/y2 ...
    yQue.EnQue(yLocal);
}

// ③ 写出量化结果
void CopyOut(int32_t gmOffset) {
    auto res12 = yQue.DeQue<T_Y>();
    auto res1 = res12[0];
    auto res2 = res12[numLastDimAligned];
    DataCopyEx(y1Gm[gmOffset], res1, numLastDim);      // y1 → GM
    DataCopyEx(y2Gm[gmOffset], res2, numLastDim);      // y2 → GM
    yQue.FreeTensor(res12);
}
```

### 8.7 scalesQue：批量 scale 累积

与 Normal 逐行写 scale 不同，SingleRow 用队列批量 128 行再写出：

```
Normal (逐行):
  每行: scaleLocal.SetValue(rid, 1/scaleTemp)
       DataCopyEx(scaleGm[gmOffsetScale], scaleLocal, rowCount)  ← 立即写出

SingleRow (批量):
  128 行累积: scaleTensor.SetValue(innerIdx, 1/scaleTemp)        ← 写入 UB 队列
             scaleTensor.SetValue(innerIdx + ROW_FACTOR, ...)    ← scale2 偏移 128
  128 行后:   scalesQue.EnQue(...)
             DataCopyEx(scaleGm[gmOffsetReduce], scales, 128)    ← 批量写出
```

```cpp
// ScaleTensor in SingleRow — 单行版本
void ScaleTensor(LocalTensor<float>& srcTensor, LocalTensor<float>& tmpTensor,
                 LocalTensor<float>& scaleTensor, int32_t idx)
{
    Abs(tmpTensor, srcTensor, numLastDim);
    ReduceMaxInplace(tmpTensor, numLastDim);
    float maxTemp = tmpTensor.GetValue(0);
    float scaleTemp = quantMaxVal / maxTemp;
    scaleTensor.SetValue(idx, 1 / scaleTemp);  // idx ∈ [0,127] for scale1
    Muls(srcTensor, srcTensor, scaleTemp, numLastDim);
}
```

### 8.8 量化顺序反转：doQuant2 先于 doQuant1

SingleRow 的量化顺序与 Normal **相反**，且 temp buffer 复用策略不同：

```cpp
void ComputeDynamicQuant(int32_t idx, LocalTensor<float>& scalesLocalOut, int32_t gmOffset)
{
    xLocalFp32 = xBufFp32.Get<float>();   // = y (RMS Norm 结果)
    yLocalFp32 = yBufFp32.Get<float>();   // 工作缓冲区
    smooth2Local = inRowsQue.DeQue<T>();  // ← smooth2 已在 CopyInSmooth 入队
    tmpTensor = smooth2Local.ReinterpretCast<float>(); // 复用 smooth2 tensor 作 Abs 缓冲

    // ═══ 第 1 步: doQuant2（使用 smooth2 tensor 作 temp） ═══
    if (quant2 enabled) {
        yLocalFp32 = y * smooth2 (or y)     // yBufFp32 覆写
        ScaleTensor(yLocalFp32, tmpTensor, scalesLocalOut, idx + ROW_FACTOR);
        //                   ↑ tmpTensor = smooth2Local (来自 inRowsQue)
        inRowsQue.FreeTensor(smooth2Local);   // 释放 smooth2
        RoundFloat2IntQuant(y2Local, yLocalFp32, numLastDim);
    }
    // smooth2 tensor 已释放，inRowsQue 空闲

    // ═══ 第 2 步: doQuant1（复用 xBufFp32 作 temp） ═══
    if (quant1 enabled) {
        yLocalFp32 = y * smooth1 (or y)     // yBufFp32 再次覆写
        ScaleTensor(yLocalFp32, xLocalFp32, scalesLocalOut, idx);
        //                   ↑ tmp = xBufFp32（y 已用完，直接覆写为 Abs 结果）
        RoundFloat2IntQuant(y1Local, yLocalFp32, numLastDim);
    }

    yQue.EnQue(yLocal);  // [y1 | y2] 入队
}
```

**为什么先 doQuant2 后 doQuant1？** 因为 smooth2 是通过 inRowsQue 流式传入的，必须先消费释放掉，才能让后续逻辑复用 inRowsQue。而 smooth1 在 smoothBuf 常驻，随时可用。

**Temp Buffer 复用对比**：

| | Normal | SingleRow |
|---|---|---|
| doQuant1 temp | `inRowsQue.AllocTensor<float>()` | `xBufFp32`（y 已用完，直接覆写） |
| doQuant2 temp | `inRowsQue.AllocTensor<float>()`（先 Free 再 Alloc） | `smooth2Local.ReinterpretCast<float>()`（零开销复用） |
| doQuant1 修改 xBufFp32? | **否**（只读） | **是**（覆写为 Abs） |
| doQuant2 修改 xBufFp32? | **是**（原地量化） | **否**（操作 yBufFp32） |

### 8.9 Buffer 状态转移（一行内）

```
Step              xBufFp32        yBufFp32       inRowsQue       yQue          scalesQue
──────  ─────────────────────  ──────────────  ──────────────  ────────────  ───────────
Init            空闲             空闲            空闲            空闲          空闲
CopyInX1X2      空闲             空闲            [x1|x2] EnQ     空闲          空闲
AddSingleRow    x1+x2 (fp32)     x2 (fp32)      空闲(Free)      Alloc x→Free  空闲
CopyInGamma     不变             不变            [gamma] EnQ     空闲          空闲
ComputeRmsNorm  y (结果)         gamma/beta     空闲(DeQ→Free)  空闲          空闲
CopyInSmooth    不变             不变            [smooth2] EnQ   空闲          空闲
ComputeDynQuant
  doQuant2      y (只读)         quant2_work     DeQ→Abs→Free   Alloc [y1|y2] Alloc(批首)
  doQuant1      Abs残值(覆写)    quant1_work     空闲           (同上)        SetValue
CopyOut         不变             不变            空闲            DeQ→GM→Free   (累积中)
```

---

## 9. Normal vs SingleRow 结构对比总表

| 维度 | Normal | SingleRow |
|------|--------|-----------|
| **rowStep** | `rowStep ≥ 1`（通常 2~16） | 固定 `1` |
| **权重策略** | TBuf 常驻（weightBuf01~04） | inRowsQue 流式（每行拷入），仅 smooth1 常驻 smoothBuf |
| **Queue 数量** | 2（inRowsQue + outRowsQue） | 3（inRowsQue + yQue + scalesQue） |
| **TBuf 数量** | 7（4 weights + xBuf + yBuf + scales） | 3（xBuf + yBuf + smoothBuf） |
| **xBufFp32 大小** | `rowStep × D × 4B`（多行） | `1 × D × 4B`（单行） |
| **Scale 写出** | 逐行即时写出 | 128 行批量写出 |
| **inRowsQue 复用** | 2 次/迭代（x1x2 + tmpFp32） | **5 次/行**（x1x2 → gamma → beta → smooth2 → tmp） |
| **yQue 复用** | 无（使用 outRowsQue） | 2 次/行（x 输出 → y1/y2 输出） |
| **量化顺序** | doQuant1 → doQuant2 | **doQuant2 → doQuant1** |
| **doQuant1 temp** | inRowsQue AllocTensor | **xBufFp32（覆写 y）** |
| **doQuant2 temp** | inRowsQue AllocTensor | **smooth2 tensor（零开销转换）** |
| **xBufFp32 生命周期** | 全程保留 y 到 doQuant1 后 | doQuant1 覆写（因为 doQuant1 在最后） |
| **适用场景** | D 较小，UB 能放多行 | D 较大，UB 只够 1 行 |
| **UB 效率** | 高（多行并行，weight 常驻） | 低（单行串行，weight 重复搬运） |

### 核心设计哲学

```
Normal:  "空间换时间" — 用更大的 UB 常驻权重，多行并行处理
         适合 D ≤ ~8K，rowStep ≥ 2

SingleRow: "流水线换空间" — 用队列顺序周转代替常驻存储
           权重每行从 GM 重新搬运，牺牲带宽换 UB 容量
           适合 D 较大（~8K~32K），仅够放 1 行中间数据
```

---

## 10. SingleRow vs Normal(rowStep=1) UB 占用分析

### 10.1 核心问题

即使 Normal 退化为 rowStep=1，它也比 SingleRow 多占约 **6D** 的 UB 空间。这就是为什么 CheckUbNormalTiling 失败后 SingleRow 仍能命中。

### 10.2 逐项拆解（rowStep=1, 无 beta）

#### Normal Init 分配

```
inRowsQue   = 2 × rowStep × D × sizeof(T)  =  4D    // [x2|x1]
outRowsQue  = 2 × rowStep × D × sizeof(T)  =  4D    // [y1|y2]
xBufFp32    = rowStep × D × sizeof(float)  =  4D
yBufFp32    = rowStep × D × sizeof(float)  =  4D
weightBuf01 = D × sizeof(T)                =  2D    // gamma 常驻
weightBuf02 = D × sizeof(T)                =  2D    // smooth1 常驻
weightBuf03 = D × sizeof(T)                =  2D    // smooth2 常驻
scalesBuf   = 2 × 8 × sizeof(float)        = 64     // ceil(rowStep/8)×8 × 8B
─────────────────────────────────────────────────
Total = 22D + 64
```

#### SingleRow Init 分配

```
inRowsQue   = 2 × D × sizeof(T)            =  4D    // [x2|x1]
yQue        = D × sizeof(T)                =  2D    // x输出 或 y1/y2输出（复用）
xBufFp32    = D × sizeof(float)            =  4D
yBufFp32    = D × sizeof(float)            =  4D
smoothBuf   = D × sizeof(T)                =  2D    // 仅 smooth1 常驻
scalesQue   = 2 × 128 × sizeof(float)      = 1024   // 批量 128 行
─────────────────────────────────────────────────
Total = 16D + 1024
```

#### 差值

```
Normal - SingleRow = (22D + 64) - (16D + 1024) = 6D - 960

当 D = 4096:  Normal 多用 6×4096 - 960 ≈ 23.6 KB
当 D = 8192:  Normal 多用 6×8192 - 960 ≈ 47.2 KB
当 D = 16384: Normal 多用 6×16384 - 960 ≈ 95.1 KB
```

### 10.3 差值的三个来源

#### 来源 1：Weight 常驻 vs 流式 — 省 4D（最大头）

```
Normal:
  weightBuf01(gamma) + weightBuf02(smooth1) + weightBuf03(smooth2) = 6D
  三个权重全部锁在 TBuf 中常驻，循环期间不释放

SingleRow:
  smoothBuf(smooth1) = 2D
  仅 smooth1 常驻。gamma 和 smooth2 不独占 TBuf，而是每行通过
  inRowsQue 流式周转——Alloc → 从 GM 拷入 → EnQ → DeQ → Free
────────────────────────────────────────────────────────────────
差值: 4D
```

SingleRow 的 inRowsQue 一行内周转过程：

```
CopyInGamma:  Alloc → [gamma] → EnQ  ─┐
                                        ├→ 只在 UB 短暂逗留
ComputeRmsNorm:              DeQ → Free┘

CopyInSmooth: Alloc → [smooth2] → EnQ  ─┐
                                          ├→ 消费后立即释放
ComputeDynamicQuant:          DeQ → Free ─┘
```

#### 来源 2：outRowsQue 估算浪费 — 省 2D

```
Normal outRowsQue:
  Init: 2 × rowStep × D × sizeof(T) = 2 × 1 × D × 2 = 4D
  布局: [y1(fp16区, D×2B) | y2(fp16区, D×2B)]
  问题: 实际 y1/y2 是 int8(1B)，只用了一半

SingleRow yQue:
  Init: D × sizeof(T) = D × 2 = 2D
  布局: x输出 时为 fp16(D×2B)，刚好填满
        y1/y2输出时 [y1(int8, D×1B) | y2(int8, D×1B)] = 2D，也刚好填满
────────────────────────────────────────────────────────────────
差值: 2D
```

Normal 用 `sizeof(T)=2`（fp16 精度）统一估算 outRowsQue 大小，但量化输出实际是 int8（1B），造成 **50% 估算浪费**。SingleRow 的 yQue 因为要复用存 x 输出（fp16），设计为 D×2B，恰好 int8 y1+y2 也等于 D×2B，没有浪费。

#### 来源 3：scalesBuf vs scalesQue — 多占 960（反向）

```
Normal:  2 × ceil(rowStep/8)×8 × 4 = 64 字节
SingleRow: 2 × 128 × 4 = 1024 字节
────────────────────────────────────────────────────────────────
差值: +960 (SingleRow 反而多占)
```

SingleRow 批量累积 128 行 scale 再写出，scalesQue 比 Normal 多占约 960 字节。但这相比前面省下的 6D（D=4096 时为 24KB）可以忽略。

### 10.4 量化阶段的零开销 Temp Buffer

除了 Init 分配的静态差异，量化阶段 temp buffer 的复用策略也降低了 SingleRow 的瞬时 UB 压力：

| | Normal | SingleRow |
|---|---|---|
| doQuant2 temp | `inRowsQue.AllocTensor<float>()` → 额外申请 | `smooth2Local.ReinterpretCast<float>()` → **零开销** |
| doQuant1 temp | `inRowsQue.AllocTensor<float>()` → Free 后再 Alloc | `xBufFp32` → **零开销**（y 已用完，直接覆写） |

SingleRow 巧用 `ReinterpretCast` 把已经存在的 smooth2 tensor / xBufFp32 当作 Abs 缓冲区，完全避免了为量化阶段额外申请临时空间。

### 10.5 一句话总结

> SingleRow 比 Normal(rowStep=1) 省 UB，本质上是因为**放弃了 Weight 常驻策略**：gamma 和 smooth2 不再独占 TBuf，而是每行通过 inRowsQue 流式搬运。代价是每行多两次 GM→UB 的 DataCopyEx（gamma 和 smooth2 各一次），用**带宽换 UB 容量**，让 D 较大（~8K~32K）的场景也能跑在 Normal 已淘汰的 UB 限制下。

---

## 11. 产品限制（910B）

| 项目 | 限制 |
|------|------|
| y1/y2 数据类型 | 仅支持 **INT8** 和 **INT4** |
| output_mask | 支持 |
| x1/x2/gamma 数据类型 | FLOAT16、BF16 |
| epsilon | 必须大于 0 |

---

## 12. Normal vs SingleRow 性能理论分析

> **硬件基准**：910B AIV 模式，UB = 192 KB，AI Core = 40 个。

### 12.1 先算清：各 Tiling 的 D 值有效范围

基于 `CheckUbNormalTiling` 和 `CheckUbSingleRowTiling` 的实际公式，代入 UB = 196608 字节（192 KB）、`dtSize_ = 2`、无 beta：

#### Normal Tiling 的 D 上限

```
ubConst     = D_aligned × 2 × 3 + 768          = 6 × D_aligned + 768    (gamma+smooth1+smooth2, 768 预留)
ubAvailable = 196608 - (6 × D_aligned + 768)    = 195840 - 6 × D_aligned
rowCommons  = (4 + 4 + 4 + 4) × D_aligned + 8  = 16 × D_aligned + 8

判定: rowStep = ubAvailable / rowCommons >= 1
即:   195840 - 6D_aligned >= 16D_aligned + 8
      195832 >= 22D_aligned
      D_aligned <= 8901
────────────────────────────────
Normal 有效范围: D <= ~8.7K
```

D 与 rowStep 对应关系：

```
D        D_aligned  ubAvailable  rowCommons   rowStep
───────  ─────────  ───────────  ──────────   ───────
1024     1024       189696       16392        11
2048     2048       183552       32776        5
4096     4096       171264       65544        2
6144     6144       158976       98312        1
8192     8192       146688       131080       1
8704     8704       143616       139272       1    ← 临界
8896     8896       142464       142344       1    ← rowStep=1 恰好
8928     8928       142272       142856       0    ← Normal 失败
```

#### SingleRow Tiling 的 D 上限

```
ubRequired = (2 + 1 + 1) × 2 × D_aligned     // inRowsQue(x1+x2) + yQue + smoothBuf
           + 2 × 4 × D_aligned                // xBufFp32 + yBufFp32
           + 2 × 128 × 4                      // scalesQue
         = 16 × D_aligned + 1024

判定: ubRequired <= 196608
即:   16 × D_aligned + 1024 <= 196608
      16 × D_aligned <= 195584
      D_aligned <= 12224
────────────────────────────────
SingleRow 有效范围: D <= ~12K
```

#### SliceD Tiling

当 D > ~12K，SingleRow 也失败，进入 SliceD 沿 D 维切片。

#### 三者有效范围总图

```
D:   0 ──────────── 8.7K ──────────── 12K ──────────── 32K+ ──→
     │←── Normal ──→│←─ SingleRow ──→│←─── SliceD ────→│
                     ↑                ↑
               Normal 失败        SingleRow 失败
               (rowStep<1)       (UB 不够 1 行)
```

**关键事实：Normal 和 SingleRow 只在 D ≈ 8.7K 附近有一小段交集（Normal rowStep=1 vs SingleRow），超过 8.7K 后 Normal 完全无法运行，不存在"SingleRow vs Normal 谁更快"的竞争，只有"SingleRow vs SliceD"的选择。**

### 12.2 单行 GM 带宽对比

在交集区 D=8192（rowStep=1，无 beta，smooth1+smooth2 均存在）做公平对比：

```
Normal(rowStep=1) 单行带宽:

  GM→UB (读):
    x1:        8192 × 2B = 16 KB    (DataCopyExStride)
    x2:        8192 × 2B = 16 KB    (DataCopyExStride)
    weights:   0                    (TBuf 常驻，循环前一次性搬入)
    ─────────────────────────
    读合计:    32 KB

  UB→GM (写):
    x:         8192 × 2B = 16 KB    (fp16)
    y1:        8192 × 1B =  8 KB    (int8)
    y2:        8192 × 1B =  8 KB    (int8)
    scale1/2:  8B, 可忽略
    ─────────────────────────
    写合计:    32 KB

  总带宽/行 ≈ 64 KB
```

```
SingleRow 单行带宽:

  GM→UB (读):
    x1:        8192 × 2B = 16 KB    (DataCopyEx)
    x2:        8192 × 2B = 16 KB    (DataCopyEx)
    gamma:     8192 × 2B = 16 KB    (inRowsQue 流式)   ← 额外
    smooth2:   8192 × 2B = 16 KB    (inRowsQue 流式)   ← 额外
    ─────────────────────────
    读合计:    64 KB

  UB→GM (写):
    (同 Normal)
    ─────────────────────────
    写合计:    32 KB

  总带宽/行 ≈ 96 KB
```

**SingleRow 每行多 32 KB GM 读取（gamma + smooth2），约为 Normal(rowStep=1) 的 1.5×。**

### 12.3 计算量对比

二者逐行计算量完全相同，约 ~10D 次 fp32 运算：

```
Add:       D 次 fp32 加法      (x1 + x2)
Mul:       D 次 fp32 乘法      (x²)
ReduceSum: ~2D 次 fp32 加法    (二分折叠 → Σx²)
Muls:      D 次 fp32 乘法      (x * rstd)
Mul:       D 次 fp32 乘法      (x * gamma)
Abs:       D 次 fp32 绝对值
ReduceMax: ~2D 次 fp32 max     (二分折叠 → row_max)
Muls:      D 次 fp32 乘法      (量化缩放)
─────────────────────────────
~10D fp32 运算 + Cast 链路
```

### 12.4 结合 AI Core 算力的瓶颈判定

910B 单个 AI Core 向量单元约 256 fp32 FLOPS/cycle @ ~1.1 GHz ≈ **~280 GFLOPS**（fp32 向量）。

单 Core GM 带宽 ≈ 总带宽 / 40 core。910B 总 HBM 带宽 ~1.2 TB/s，每 core 约 **30 GB/s**（均匀分布理想值）。

以 D=8192 代入运算时间和搬运时间：

```
每行运算量: 10 × 8192 = 81920 fp32 ops
计算时间:   81920 / 280G ≈ 0.29 μs

每行带宽 (Normal rowStep=1):  64 KB / 30 GB/s ≈ 2.13 μs
每行带宽 (SingleRow):         96 KB / 30 GB/s ≈ 3.20 μs
```

**结论：在 D=8192 时，运算时间 (0.29 μs) ≪ 搬运时间 (2.1~3.2 μs)，算子完全 memory-bound。SingleRow 多出的 1.07 μs 几乎全都是等 GM 搬运的时间，即相比 Normal(rowStep=1) 慢约 50%。**

### 12.5 Pipe 并行度差异

```
Normal(rowStep=1) — 权重常驻，VECIN 只需要搬 x1/x2:

  VECIN:   │ CopyInX1X2(i) │  空闲  │ CopyInX1X2(i+1) │
  VECCALC: │  空闲 │ Compute(i)     │  空闲 │ Compute(i+1)
  VECOUT:  │  空闲 │ CopyOut(i-1)  │  空闲 │ CopyOut(i) │
           ├──────┼───────────────┼───────┼──────────────┤
                  三管重叠较好

SingleRow — inRowsQue 串行化，每行 3 个同步断点:

  断点①: AddSingleRow 等 CopyInX1X2 的 EnQue
  断点②: ComputeRmsNorm 等 CopyInGamma 的 EnQue
  断点③: ComputeDynamicQuant 等 CopyInSmooth 的 EnQue

  VECIN:   │x1x2│gamma│smooth2│ │x1x2│gamma│smooth2│
  VECCALC: │空等│Add│空等│RMS│空等│Quant│ │Add│空等│RMS...
           ├────┼───┼───┼──┼──┼──┼────┤
            断点①  断点②  断点③

VECCALC 在 3 个窗口期空转等 VECIN 搬运完成，形成"流水线气泡"。
这个开销与 GM 搬运延迟同量级（每次等待 ≈ 搬运 D 个 fp16 元素的延迟）。
```

### 12.6 各 D 值区间的实际性能推断

#### D < 8.7K（Normal 有效，且 rowStep ≥ 2）

```
场景: Normal rowStep≥2 vs SingleRow (假设强行跑 SingleRow)

Normal 优势:
  - rowStep 行摊销 weight 搬运（权重已在 UB）
  - 三管重叠好，VECCALC 几乎无等待
  - 无额外 GM 读取

SingleRow 劣势:
  - 每行多 32 KB GM 读 (gamma + smooth2)，纯带宽惩罚
  - 3 个同步断点，VECCALC 有空泡
  - D 较小 (1K~4K) 时断点相对开销大, D 较大 (4K~8K) 时带宽惩罚主导

预估: SingleRow 比 Normal(rowStep≥2) 慢 30% ~ 60%
       但实际不会选择 SingleRow，因为 Normal 能跑得更好
```

#### D ≈ 8.7K~12K（SingleRow 独占区间）

```
此区间 Normal 已经失败 (rowStep<1)，SingleRow 是唯一不切 D 的选择。

  D=10240 单行估算:
    运算: 102400 ops ≈ 0.37 μs
    搬运: 96KB / 30GB/s ≈ 3.2 μs (read) + 2.1 μs (write) ≈ 5.3 μs
    断点气泡: ~0.5~1.0 μs
    总计: ~6~7 μs/行

  Normal 在此 D 无法运行，无法对比。

  实际竞争对象是 SliceD:
    SliceD 每行需要多次沿 D 的循环迭代（每 8864 元素一次），
    意味着更精细的流水线打断和更多 GM 读写次数，
    SingleRow 在此区间应该优于 SliceD。
```

#### D > 12K（SliceD 独占区间）

```
SingleRow 也失败了，只能 SliceD。

  例如 D=16384:
    SliceD 沿 D 切片: 16384 / 8864 ≈ 2 次迭代
    每次迭代重新搬运权重片段，引入更多 GM 读写和同步开销
```

### 12.7 综合对比

```
                     D < 8.7K          8.7K < D <= 12K      D > 12K
                     ─────────         ────────────────      ───────
Normal              有效 (rowStep≥1)   不可用                 不可用
SingleRow           可用但不会被选中    唯一不切D的选择         不可用
SliceD              不会触发           不会触发               唯一选择

GM 读/行 (Normal)   4D                  -                      -
GM 读/行 (SingleRow) 8D                 8D                     -
Pipe 同步点/行       1                   ~3                     -
VECCALC 利用率      高                  中(有气泡)              -
单行相对延迟        基线                 1.0× (无对手)          -
```

### 12.8 一句话总结

> SingleRow 的性能代价不在"和 Normal 比慢多少"——它们在 UB 约束下几乎不共存。**有效的性能考量是 D > 8.7K 时 SingleRow vs SliceD**：SingleRow 每行多 50% GM 读取且有 3 个同步点，但避免了沿 D 维切片带来的更频繁的流水线打断和权重重复搬运。它的设计目标是成为 Normal 和 SliceD 之间的**中间地带**——当 D 大到让 Normal 装不下，又没大到必须切 D 时，用额外的 bandwidth 和流水线同步换"还能一行跑完"。
