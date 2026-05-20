# embedding_bag_regbase_1d_sum.h 代码详解

## 1. 文件概览

本文件实现了 EmbeddingBag 算子在 **1D offsets 输入、SUM 模式** 下的 Ascend C regbase（SIMD/MicroAPI）kernel。

**数学公式：**
```
无 perSampleWeights (NoPerSample):
  y[bag][dim] = Σ_{i in bag} weight[indices[i]][dim]

有 perSampleWeights (PerSample):
  y[bag][dim] = Σ_{i in bag} perSampleWeights[i] × weight[indices[i]][dim]
```

**模板参数：**
| 参数 | 含义 | 典型值 |
|------|------|--------|
| `T` | weight/y 的数据类型 | float / half / bfloat16 |
| `U` | indices 的数据类型 | int32 |
| `E` | offsets 的数据类型 | int32 |
| `I` | offset2bag/bagSize/maxIndices 的数据类型 | int32 |

---

## 2. 类结构

```
EmbeddingBagRegBaseIndx1dBase<T,U,E,I>    ← 基类（common.h），提供公共成员和工具函数
    │
    └── EmbeddingBagRegBaseIndx1dSum<T,U,E,I>  ← 本文件，实现 SUM 逻辑
```

因为是模板继承，基类成员必须通过 `this->` 访问。

---

## 3. Init() — 初始化（行36-74）

### 3.1 GM 地址绑定（行38-44）

```cpp
this->weightGm_.SetGlobalBuffer((__gm__ T*)(gmParam[WEIGHT_INPUT_IDX]));
```

| 语法 | 说明 |
|------|------|
| `gmParam[WEIGHT_INPUT_IDX]` | host 传入的8个GM地址数组，索引定义在common.h: 0=weight,1=indices,2=offsets,3=perSampleWeights,4=y,5=offset2bag,6=bagSize,7=maxIndices |
| `(__gm__ T*)` | 将通用指针转为 `__gm__` 属性指针，表示 Global Memory 地址 |
| `SetGlobalBuffer()` | 将GM地址绑定到 GlobalTensor 对象，之后可通过 `weightGm_[offset]` 访问 |

### 3.2 多核分工计算（行45-61）

```cpp
if (GetBlockIdx() >= tiling_.usedCoreNum) { return; }
// 超出有效核数的核心直接退出，不参与计算
```

**2D tiling 分配**：将 bags×embeddingDim 分配到多个核：

```
核ID → 2D tile坐标:
  rowTileIdx = GetBlockIdx() / colTileNum    ← bag方向（行）的tile编号
  colTileIdx = GetBlockIdx() % colTileNum    ← embeddingDim方向（列）的tile编号
```

```cpp
this->weightCoreOfset_ = (GetBlockIdx() % tiling_.colTileNum) * tiling_.colNormalNum;
// 本核负责的 embeddingDim 起始位置
// 例: colTileNum=4, colNormalNum=128, blockIdx=5 → colTileIdx=1, offset=128

this->offsetStart_ = GetBlockIdx() / tiling_.colTileNum * tiling_.rowNormalNum;
// 本核负责的 bag 起始编号

this->curCoreBag_ = (最后一个行tile) ? rowTailNum : rowNormalNum;
// 本核负责的 bag 数量（最后一个tile可能不满）

this->curCoreEmbedDim_ = (最后一个列tile) ? colTailNum : colNormalNum;
// 本核负责的 embeddingDim 片段长度
```

```cpp
this->weightLoop_ = ops::CeilDiv(this->curCoreEmbedDim_, tiling_.weightDimFactor);
// embeddingDim片段分几次处理（每次处理 weightDimFactor 个维度）

this->tailLoopWeightNmber_ = this->curCoreEmbedDim_ - (this->weightLoop_ - 1) * tiling_.weightDimFactor;
// 最后一次 weightLoop 处理的实际维度数（可能不满 weightDimFactor）
```

### 3.3 y 输出初始化（行48-50）

```cpp
if (GetBlockIdx() == 0) {
    InitGlobalMemory(this->yGm_, tiling_.embeddingDim * tiling_.nBags, (T)(0));
}
```

- 只有 **核心0** 执行：将 y 的全部输出空间初始化为 0
- SUM 模式下空 bag 的 y 应该是 0（不是 -inf）
- 核0单独初始化避免多核同时写同一区域

### 3.4 UB 缓冲区分配（行62-73）

```cpp
if (tiling_.isNeedSampleWeight == 1) {
    pipe_.InitBuffer(this->inQueueperSampleWeights_, 1, tiling_.indicesFactor * sizeof(T));
    pipe_.InitBuffer(this->perSampleWeightsBuf_, (tiling_.weightRowFactor) * sizeof(float));
}
// perSampleWeights 只在 SUM+有权重 时才分配UB空间
```

**缓冲区一览：**

| 变量 | 类型 | 位置 | 含义 | 大小 |
|------|------|------|------|------|
| `inQueueWeight_` | TQue<VECIN,1> | 输入 | weight行数据（多行连续存放） | weightRowFactor×weightDimFactor×sizeof(T) |
| `inQueueIndices_` | TQue<VECIN,1> | 输入 | indices值 | indicesFactor×sizeof(U) |
| `inQueueOffsets_` | TQue<VECIN,1> | 输入 | offsets值 | (offsetsFactor+1)×sizeof(E) |
| `inQueueperSampleWeights_` | TQue<VECIN,1> | 输入 | perSampleWeights值 | indicesFactor×sizeof(T) |
| `outQueueY_` | TQue<VECOUT,1> | 输出 | y累加结果 | weightDimFactor×sizeof(T) |
| `outQueueBagSize_` | TQue<VECOUT,1> | 输出 | bagSize结果 | (offsetsFactor+1)×sizeof(I) |
| `outQueueOffset2bag_` | TBuf<VECOUT> | 输出 | offset2bag临时 | weightRowFactor×sizeof(I) |
| `maxIndicesCalcBuf_` | TBuf<VECCALC> | 计算 | max模式有效indices | weightRowFactor×sizeof(I) |
| `perSampleWeightsBuf_` | TBuf<VECCALC> | 计算 | perSample→float转换 | weightRowFactor×sizeof(float) |

**TQue vs TBuf：**
- **TQue**：有队列管理（AllocTensor/DeQue/EnQue/FreeTensor），深度参数控制缓冲区数量
- **TBuf**：固定一块内存，通过 `Get<T>()` 获取 LocalTensor，无队列管理，每次 `Get` 返回同一块内存

```cpp
SyncAll();  // 多核同步屏障，确保所有核初始化完成后再开始处理
```

---

## 4. Process() — 入口（行530-541）

```cpp
__aicore__ inline void Process()
{
    if (tiling_.nBags <= 0 || GetBlockIdx() >= tiling_.usedCoreNum) { return; }

    if (tiling_.isNeedSampleWeight == 1) {
        ProcessPerSample();       // 有 perSampleWeights → 带权重的累加流程
    } else {
        ProcessNoPerSample();     // 无 perSampleWeights → 纯累加流程
    }

    this->DisposalBagSize(this->bagSizeGm_[tiling_.nBags], tiling_.inclueLastOfst);
    // includeLastOffset=true 时写 bagSize[nBags]=0
}
```

---

## 5. ProcessNoPerSample() — 纯累加主流程（行212-271）

核心调度逻辑，包含三层循环嵌套。

### 5.1 准备（行214-219）

```cpp
LocalTensor<U> indicesLocal = this->inQueueIndices_.template AllocTensor<U>();
this->inQueueIndices_.template EnQue(indicesLocal);
// 预分配一个空indices缓冲区放入队列
// 后续 CopyIndicesFromGm 会 DeQue→填充→EnQue 复用它

int64_t offsetsLoop = ops::CeilDiv(this->curCoreBag_, tiling_.offsetsFactor);
int64_t tailOffsetsFactor = this->curCoreBag_ - (offsetsLoop - 1) * tiling_.offsetsFactor;
// offsetsLoop: 本核的bag数量分几批处理
// tailOffsetsFactor: 最后一批的实际bag数量
```

### 5.2 offsetsLoop 外层循环（行220-268）

#### 拷贝 offsets（行223-233）

```cpp
if (最后一行tile的最后一次offsetsLoop) {
    this->CopyOffsetsFromGm(curOffsetStart, curLoopOffsetsNumber);
    // 只拷 curLoopOffsetsNumber 个offset值（不够多读一个）

    LocalTensor<E> offsetsLocal_ = this->inQueueOffsets_.template DeQue<E>();
    SetFlag<HardEvent::MTE2_S>(...); WaitFlag<HardEvent::MTE2_S>(...);
    // MTE2_S: 等 MTE2（GM→UB）搬运完成，标量才能读取

    offsetsLocal_(curLoopOffsetsNumber) = static_cast<E>(tiling_.indicesNumel);
    // 手动补末尾值 = indices总数
    // ComputeBagSize 需要 offsets[i+1]-offsets[i]，最后一个bag需要这个补值

    this->inQueueOffsets_.template EnQue(offsetsLocal_);
} else {
    this->CopyOffsetsFromGm(curOffsetStart, curLoopOffsetsNumber + 1);
    // 非末尾：多拷一个offset值，保证每个bag都有 offsets[i+1]
}
```

#### 计算 bagSize（行234-236）

```cpp
LocalTensor<E> offsetsLocal = this->inQueueOffsets_.template DeQue<E>();
this->ComputeBagSize(curLoopOffsetsNumber + 1, offsetsLocal);
// ComputeBagSize: bagSize[i] = offsets[i+1] - offsets[i] (MicroAPI向量减法)
// 参数是 curLoopOffsetsNumber+1（N个差值需要N+1个offset）

LocalTensor<I> bagSizeLocal = this->outQueueBagSize_.template DeQue<I>();
```

#### 遍历每个 bag — 三分支缓存策略（行237-259）

```cpp
for (uint64_t bagIdx = 0; bagIdx < curLoopOffsetsNumber; ++bagIdx) {
    int64_t curBagIndiceNumber = (int64_t)bagSizeLocal(bagIdx);  // 标量读取
    if (curBagIndiceNumber == 0) { curOffsetStart++; continue; }  // 空 bag跳过

    int64_t indiceStart = offsetsLocal(bagIdx);  // bag的起始indices位置
```

**分支1 — indices已在UB中：**
```cpp
if (indiceStart >= this->copyIndicesStart_ &&
    indiceStart + curBagIndiceNumber < this->copyIndicesEnd_) {
    HandleBagSumNoPerSample(...);
    // 上一个bag拷贝indices时已覆盖到当前bag的范围 → 直接复用
}
```

**分支2 — bag太大一次拷不完：**
```cpp
else if (curBagIndiceNumber > tiling_.indicesFactor) {
    HandleBigBagSumNoPerSample(...);
    // indices数量超过UB缓冲区容量 → 分多次拷入
}
```

**分支3 — indices不在UB中但能一次拷入：**
```cpp
else {
    int64_t indicesCopyLen = min(tiling_.indicesFactor, tiling_.indicesNumel - indiceStart);
    // 防止拷贝超过 indices 数组末尾（GM越界保护）

    this->CopyIndicesFromGm(indiceStart, indicesCopyLen);
    this->copyIndicesStart_ = indiceStart;
    this->copyIndicesEnd_ = indiceStart + tiling_.indicesFactor;
    // 记录当前UB中indices的范围，下一个bag可能复用

    HandleBagSumNoPerSample(...);
}
```

#### 写 bagSize 到 GM（行260-267）

```cpp
SetFlag<HardEvent::S_MTE3>(...); WaitFlag<HardEvent::S_MTE3>(...);
// S_MTE3: 等标量修改bagSizeLocal完成（减paddingCount），MTE3才搬运

DataCopyExtParams copyParam{1, curLoopOffsetsNumber * sizeof(I), 0, 0, 0};
DataCopyPad(this->bagSizeGm_[outBagSizeStart], bagSizeLocal, copyParam);
// DataCopyPad: UB→GM异步搬运
// copyParam字段: blockCount=1(连续一段), blockLen=字节长度, srcStride/dstStride=0(无间隔)

this->outQueueBagSize_.template FreeTensor(bagSizeLocal);
// 释放缓冲区，下一个offsetsLoop迭代复用
```

---

## 6. HandleBagSumNoPerSample() — 普通bag累加（行150-210）

**适用条件：** indices数量 ≤ weightRowFactor×indicesLoop，且 indices 已在UB中。

### 循环结构

```
weightLoop (embeddingDim分段):
  │  MTE3_V同步 + MTE3_S同步
  │  AllocTensor outYLocal_, Duplicate(outY, 0)
  │  MTE3_S同步
  │  indicesLoop (indices分段):
  │    │  CopyOffset2bagToGm (仅weightLoop==0)
  │    │  AllocTensor weightLocal_
  │    │  逐个遍历indices:
  │    │    │  skip paddingIdx
  │    │    │  CopyWeightNoPerSampleFromGm → weightLocal_
  │    │  ComputeAdd(outY += Σweight[j])
  │    │  FreeTensor(weightLocal_)
  │  V_MTE3同步
  │  CopyYToGm
  │  FreeTensor(outYLocal_)
bagSizeLocal(bagIdx) -= paddingCount
EnQue(indicesLocal_)
```

### 逐行解读

```cpp
int64_t indicesLoop = ops::CeilDiv(curBagIndiceNumber, tiling_.weightRowFactor);
int64_t tailLoopIndicesNumber = curBagIndiceNumber - (indicesLoop - 1) * tiling_.weightRowFactor;
// indices分几批处理，每批最多weightRowFactor个
```

```cpp
LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template DeQue<U>();
// 从队列取出indices数据（已在UB中）

SetFlag<HardEvent::MTE2_S>(...); WaitFlag<HardEvent::MTE2_S>(...);
// 确保indices的GM→UB搬运完成
```

**weightLoop迭代内：**

```cpp
SetFlag<HardEvent::MTE3_V>(...); WaitFlag<HardEvent::MTE3_V>(...);
// 等上一个迭代的UB→GM搬运完成，V才能开始写UB缓冲
// 防止下一个迭代覆盖正在被MTE3搬运的数据

SetFlag<HardEvent::MTE3_S>(...); WaitFlag<HardEvent::MTE3_S>(...);
// 等MTE3完成，标量才能读UB数据
```

```cpp
LocalTensor<T> outYLocal_ = this->outQueueY_.template AllocTensor<T>();
Duplicate(outYLocal_, static_cast<T>(0), static_cast<int32_t>(tiling_.weightDimFactor));
// 从队列分配输出缓冲区，初始化为0（SUM累加起始值）
// Duplicate: 向量填充指令，将weightDimFactor个元素设为0
```

**indicesLoop迭代内：**

```cpp
if (weightLoopIdx == 0) {
    this->CopyOffset2bagToGm(indiceStart, curIndicesNumber, curOffsetStart);
}
// offset2bag[indices位置] = bag编号
// 只在第一个weightLoop写一次（与embeddingDim无关）
// CopyOffset2bagToGm内部: Duplicate填充 → V_MTE3同步 → DataCopyPad到GM
```

```cpp
int64_t validRowNumber = curIndicesNumber;
// 有效行数（非padding），用于ComputeAdd
```

```cpp
LocalTensor<T> weightLocal_ = this->inQueueWeight_.template AllocTensor<T>();
// 分配weight缓冲区，存放从GM拷入的embedding行
```

**逐个遍历indices：**

```cpp
int64_t indiceLocalIdx = indiceStart + indicesIdx - this->copyIndicesStart_;
// indices在UB中的本地偏移（相对于copyIndicesStart_）

U weightIndex = indicesLocal_(indiceLocalIdx);
// 标量读取：indices值，即weight表的行号
```

```cpp
if (weightIndex == tiling_.paddingIdx) {
    paddingCount = weightLoopIdx == 0 ? paddingCount + 1 : paddingCount;
    validRowNumber--;
    continue;
}
// paddingIdx: 忽略的索引值（如-1表示padding）
// paddingCount只在第一个weightLoop累加（bagSize只需减一次）
// validRowNumber: 有效行数递减
```

```cpp
int64_t weightOffset = weightIndex * tiling_.embeddingDim + weightOfset;
// weight矩阵中本核负责的embeddingDim片段的起始偏移
// weightIndex: 行号, embeddingDim: 行宽, weightOfset: 列偏移

this->CopyWeightNoPerSampleFromGm(weightOffset, curWeightNumber, weightLocal_[weightLocalOffset]);
weightLocalOffset += tiling_.weightDimFactor;
// 从GM拷一行weight到UB
// curWeightNumber: 本次weightLoop处理的维度数
// weightLocalOffset: 在weightLocal_中的存放位置
// 多行连续存放: 行0在0, 行1在weightDimFactor, 行2在2*weightDimFactor...
```

**向量累加：**

```cpp
this->ComputeAdd(curWeightNumber, (uint16_t)validRowNumber, outYLocal_, weightLocal_);
// ComputeAdd (common.h): MicroAPI向量累加
//   outYLocal += Σ_{j=0..validRowNumber-1} weightLocal[j行]
//   在float精度下累加（T可能是half/bfloat16，转为float保证精度）
//   内部: load outY → for each row: load weight → Add → store outY

this->inQueueWeight_.template FreeTensor(weightLocal_);
// 释放weight缓冲区
```

**结果搬运：**

```cpp
SetFlag<HardEvent::V_MTE3>(...); WaitFlag<HardEvent::V_MTE3>(...);
// V_MTE3: 等V计算完成，MTE3才能搬运UB数据到GM

int64_t outYOfset = curOffsetStart * tiling_.embeddingDim + weightOfset;
this->CopyYToGm(outYOfset, curWeightNumber, outYLocal_);
// outYOfset: y输出中本核负责的位置偏移

this->outQueueY_.template FreeTensor(outYLocal_);
// 释放y缓冲区

weightOfset += curWeightNumber;
// 列偏移前进，处理下一个embeddingDim片段
```

**bag收尾：**

```cpp
bagSizeLocal(bagIdx) = bagSizeLocal(bagIdx) - paddingCount;
// 标量修改bagSize：减去padding数量

this->inQueueIndices_.template EnQue(indicesLocal_);
// indices缓冲区放回队列（下一个bag可能复用）
```

---

## 7. HandleBigBagSumNoPerSample() — 大bag累加（行76-148）

**适用条件：** bag 的 indices 数量 > indicesFactor，需要分多次拷入 indices。

与 HandleBagSumNoPerSample 的区别：

| 特征 | NoPerSample | BigBagNoPerSample |
|------|-------------|-------------------|
| indices来源 | 已在UB中 | 分多次从GM拷入 |
| indices外层循环 | indicesLoop (按weightRowFactor分) | indicesCopyLoop (按indicesFactor分) → 内层indicesLoop |
| indices缓冲管理 | DeQue一次，EnQue一次 | 每个indicesCopyLoop: CopyIndices→DeQue→处理→EnQue |
| 嵌套层数 | weightLoop × indicesLoop | weightLoop × indicesCopyLoop × indicesLoop |

**关键新增逻辑：**

```cpp
int64_t indicesCopyLoop = ops::CeilDiv(curBagIndiceNumber, tiling_.indicesFactor);
// indices分几批从GM拷入UB（每批最多indicesFactor个）

for (indicesCopyLoopIdx) {
    this->CopyIndicesFromGm(indiceStart, curIndicesCopyNumber);
    // 拷入一批indices到UB

    LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template DeQue<U>();
    this->copyIndicesStart_ = indiceStart;
    this->copyIndicesEnd_ = this->copyIndicesStart_ + curIndicesCopyNumber;

    SetFlag<HardEvent::MTE2_S>(...); WaitFlag<HardEvent::MTE2_S>(...);
    // 等indices搬运完成

    for (indicesLoopIdx) {
        // 每批indices再按weightRowFactor细分处理
        // 与NoPerSample的indicesLoop逻辑相同
    }

    this->inQueueIndices_.template EnQue(indicesLocal_);
    // indices放回队列，下一批拷入时DeQue复用
}
```

---

## 8. HandleBagSumPerSample() — 带权重的普通bag累加（行273-354）

与 HandleBagSumNoPerSample 的核心区别：每个 embedding 行乘以 perSampleWeights 后再累加。

**新增逻辑：**

```cpp
LocalTensor<T> perSampleWeightsLocal_ = this->inQueueperSampleWeights_.template DeQue<T>();
// 从队列取出 perSampleWeights 数据
```

```cpp
LocalTensor<float> perSampleWeightCountLocal = this->perSampleWeightsBuf_.template Get<float>();
// TBuf: 存放perSampleWeights转为float后的值
// Get<float>() 每次返回同一块UB内存

SetFlag<HardEvent::V_S>(...); WaitFlag<HardEvent::V_S>(...);
// V_S: 等V计算完成，标量才能读UB
```

**indices遍历中：**

```cpp
if (indiceStart + indicesIdx <= tiling_.sampleWeightNum - 1) {
    T perSample = perSampleWeightsLocal_(indiceLocalIdx);
    // 标量读取perSampleWeights值

    if constexpr (IsSameType<T, float>::value) {
        perSampleWeightCountLocal(indicesIndex) = perSample;
        // float类型：直接赋值
    } else if constexpr (IsSameType<T, half>::value) {
        perSampleWeightCountLocal(indicesIndex) = static_cast<float>(perSample);
        // half→float: 精度提升
    } else {
        perSampleWeightCountLocal(indicesIndex) = ToFloat(perSample);
        // bfloat16→float: 用ToFloat辅助函数
    }
} else {
    perSampleWeightCountLocal(indicesIndex) = static_cast<float>(0);
    // 超出perSampleWeights数组范围：权重设为0（安全保护）
}
```

```cpp
this->ComputeAddPerSample(
    curWeightNumber, (uint16_t)validRowNumber, outYLocal_, weightLocal_, perSampleWeightCountLocal);
// ComputeAddPerSample (common.h):
//   outYLocal += Σ_{j} perSampleWeightCountLocal[j] × weightLocal[j行]
//   内部: load outY → for each row: load weight → Muls(weight, perSample[j]) → Add → store outY
```

**收尾：**

```cpp
this->inQueueIndices_.template EnQue(indicesLocal_);
this->inQueueperSampleWeights_.template EnQue(perSampleWeightsLocal_);
// 两个缓冲区都放回队列
```

---

## 9. HandleBigBagSumPerSample() — 带权重的大bag累加（行356-453）

与 HandleBigBagSumNoPerSample 类似，但增加了 perSampleWeights 的分批拷入。

**新增逻辑：**

```cpp
for (indicesCopyLoopIdx) {
    this->CopyIndicesFromGm(indiceStart, curIndicesCopyNumber);
    this->CopyPerSampleWeightsFromGm(indiceStart, curIndicesCopyNumber);
    // indices和perSampleWeights同时从GM拷入UB

    LocalTensor<U> indicesLocal_ = this->inQueueIndices_.template DeQue<U>();
    LocalTensor<T> perSampleWeightsLocal_ = this->inQueueperSampleWeights_.template DeQue<T>();

    SetFlag<HardEvent::MTE2_S>(...); WaitFlag<HardEvent::MTE2_S>(...);
    // 等两个搬运都完成

    for (indicesLoopIdx) {
        // 与PerSample的indicesLoop逻辑相同
    }

    this->inQueueIndices_.template EnQue(indicesLocal_);
    this->inQueueperSampleWeights_.template EnQue(perSampleWeightsLocal_);
}
```

---

## 10. ProcessPerSample() — 带权重的主流程（行455-528）

与 ProcessNoPerSample 结构相同，区别：
1. 额外分配 perSampleWeights 缓冲区
2. 分支3拷入indices时同时拷入 perSampleWeights
3. 调用 HandleBagSumPerSample / HandleBigBagSumPerSample

**perSampleWeights拷入的边界保护：**

```cpp
int64_t sampleWeightsDataLen = tiling_.indicesFactor;
if (indiceStart + tiling_.indicesFactor > tiling_.sampleWeightNum) {
    sampleWeightsDataLen =
        tiling_.sampleWeightNum > indiceStart ? tiling_.sampleWeightNum - indiceStart : 0;
}
this->CopyPerSampleWeightsFromGm(indiceStart, sampleWeightsDataLen);
// 防止拷贝超过 perSampleWeights 数组末尾
// 如果起始位置已超出数组：dataLen=0，CopyPerSampleWeightsFromGm内部直接return
```

---

## 11. 硬件事件同步速查表

| 事件 | 含义 | 典型用途 |
|------|------|----------|
| MTE2_S | MTE2(GM→UB)完成 → S可读 | 等indices/offsets搬运完再标量读取 |
| MTE2_V | MTE2(GM→UB)完成 → V可算 | 等weight搬运完再向量计算 |
| S_MTE3 | S(标量写)完成 → MTE3可搬 | 等bagSize标量修改完再搬运到GM |
| V_MTE3 | V(向量算)完成 → MTE3可搬 | 等ComputeAdd完再CopyYToGm |
| MTE3_V | MTE3(UB→GM)完成 → V可写UB | 等上一个迭代的搬运完再覆盖UB缓冲 |
| MTE3_S | MTE3(UB→GM)完成 → S可读UB | 等搬运完再标量读取 |
| S_V | S(标量写)完成 → V可算 | 等perSampleWeights写入TBuf完再向量计算 |
| V_S | V完成 → S可读 | 等向量计算完再标量读取 |

---

## 12. 数据流向总图

```
GM                          UB                          GM
┌──────────┐    MTE2     ┌──────────────┐    MTE3    ┌──────────┐
│ weight    │ ─────────→ │ weightLocal_ │           │ y        │
│ indices   │ ─────────→ │ indicesLocal │           │ offset2bag│
│ offsets   │ ─────────→ │ offsetsLocal │           │ bagSize  │
│ perSample │ ─────────→ │ perSampleWt  │           │          │
└──────────┘             │              │ ←──────── └──────────┘
                         │ outYLocal_   │  Duplicate
                         │ bagSizeLocal │  ComputeAdd/ComputeAddPerSample
                         │ perSampleBuf │
                         └──────────────┘
```

---

## 13. Tiling 关键参数速查

| 参数 | 含义 |
|------|------|
| `weightDimFactor` | 每次weightLoop处理的embeddingDim维度数（向量计算粒度） |
| `weightRowFactor` | weightLocal_中最多存放的行数（UB中一次能放多少embedding行） |
| `indicesFactor` | indicesLocal_的最大容量（一次能从GM拷入多少indices） |
| `offsetsFactor` | offsetsLocal_中一次处理的bag数量 |
| `colTileNum` | embeddingDim方向分的tile数 |
| `colNormalNum` | 每个列tile的正常维度数 |
| `colTailNum` | 最后一个列tile的维度数 |
| `rowTileNum` | bag方向分的tile数 |
| `rowNormalNum` | 每个行tile的正常bag数 |
| `rowTailNum` | 最后一个行tile的bag数 |
| `usedCoreNum` | 实际使用的核数 |
| `nBags` | 总bag数 |
| `embeddingDim` | embedding维度 |
| `indicesNumel` | indices总数 |
| `paddingIdx` | padding索引值（-1表示无padding） |
| `isNeedSampleWeight` | 是否使用perSampleWeights |
| `sampleWeightNum` | perSampleWeights数组长度 |
| `inclueLastOfst` | 是否包含最后一个offset |