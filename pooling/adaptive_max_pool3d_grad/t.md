好的，现在完整讲解SIMD的Tiling设计。

***

## **SIMD Tiling 设计详解**

### **一、Tiling 总体流程**

```
PlainText
```

用户输入 (N,C,D\_in,H\_in,W\_in) + (N,C,D\_out,H\_out,W\_out)

    │

    ↓

┌─────────────────────────────────────────────────────────────┐

│  GetPlatformInfo: 获取硬件参数                               │

│    coreNum, ubSize, vRegSize, ubBlockSize                   │

├─────────────────────────────────────────────────────────────┤

│  GetShapeAttrsInfo: 解析输入形状                             │

│    gradInput: (N,C,D\_in,H\_in,W\_in)                          │

│    gradOutput: (N,C,D\_out,H\_out,W\_out)                      │

│    inputDtype, inputFormat                                   │

├─────────────────────────────────────────────────────────────┤

│  IsCapable: 判断SIMD能否处理                                 │

│    条件: NCDHW格式 + UB装得下                                │

├─────────────────────────────────────────────────────────────┤

│  DoOpTiling: 核心Tiling逻辑                                 │

│    ├── DoUBTiling: UB空间切分                                │

│    │   ├── SearchBestTiling: 搜索最优切分策略                │

│    │   │   ├── TrySplitNC: 尝试按NC切分 (isCheckRange=0)    │

│    │   │   └── SplitUnalignDHW: 按DHW切分 (isCheckRange=1)  │

│    │   ├── DoBufferCalculate: 计算Buffer大小                 │

│    │   ├── 计算Outer/Tail                                    │

│    │   └── 计算ProBatchSize                                  │

│    ├── DoBlockTiling: 多核分配                               │

│    └── SetTilingData: 写入TilingData结构体                   │

├─────────────────────────────────────────────────────────────┤

│  PostTiling: 设置TilingKey和BlockDim                        │

└─────────────────────────────────────────────────────────────┘

***

### **二、InitializationVars：初始化基础参数**

```
C++
```

void InitializationVars() {

    // 1. 读取输入输出维度

    gradInputD/H/W = 输入(梯度输入)维度

    gradOutputD/H/W = 输出(梯度输出)维度

    

    // 2. 硬件参数

    vRegSize = 256字节 (64个int32)

    ubBlockSize = 32字节 (一个DataCopy block)

    availableUb = ubSize - 2048 (预留2KB)

    

    // 3. 数据类型

    inputBytes = 4 (float) 或 2 (half)

    indexBytes = 4 (int32) 或 8 (int64)

    // int64条件: 输出总元素数 > INT32\_MAX 或 输入平面大小 > INT32\_MAX

    

    // 4. 计算对齐参数

    maxDataNumInOneBlock = max(32/4, 32/4) = 8 (float+int32)

    proDataNumInOneBeatT2 = vRegSize/ubBlockSize × (ubBlockSize/indexBytes)

                          = 256/32 × 8 = 64 (int32时)

    

    // 5. 重叠检测

    isOverlap = (D\_in%D\_out!=0 || H\_in%H\_out!=0 || W\_in%W\_out!=0) ? 1 : 0

}

**关键参数含义**：

**参数**

**含义**

**典型值**

vRegSize

向量寄存器大小

256字节

ubBlockSize

DataCopy最小块大小

32字节

maxDataNumInOneBlock

一个block能装多少个元素

8 (float32/int32)

proDataNumInOneBeatT2

一次VReg操作能处理多少个INDEX元素

64 (int32)

availableUb

可用UB大小

ubSize - 2KB

***

### **三、SearchBestTiling：搜索最优切分策略**

这是Tiling的核心，决定如何将计算空间切分到UB中。

```
PlainText
```

SearchBestTiling:

├── 策略1: TrySplitNC (isCheckRange=0)

│   "尽量不切DHW，只按NC切分"

│   → 每个block处理完整的D×H×W，只切NC

│   → 优点: 不需要边界检查，性能最优

│   → 条件: UB能装下完整的D×H×W

│

└── 策略2: SplitUnalignDHW (isCheckRange=1)

    "UB装不下完整D×H×W，必须切DHW"

    → 每个block只处理部分D/H/W

    → 缺点: 需要边界检查(FilterMask3D)

    → 条件: 策略1失败时

#### **3.1 TrySplitNC：按NC切分**

```
PlainText
```

目标: 找到最大的highAxisInner，使得UB装得下且核数够用

步骤1: 尝试不切NC（整个NC在一个block）

  highAxisInner = NC / coreUsedForBestPerformance

  dOutputInner = D\_out, hOutputInner = H\_out, wOutputInner = W\_out

  if (IsMeetUBSize() && IsMeetTargetCoreNum()) → 成功

步骤2: 如果步骤1失败，二分搜索最大的highAxisInner

  highAxisInner = 1 → 检查是否满足

  二分搜索 \[1, NC] 范围:

    mid = (left + right) / 2

    highAxisInner = mid

    if (满足UB和核数) → bestSplit = mid, left = mid + 1

    else → right = mid - 1

  highAxisInner = bestSplit

**二分搜索的原因**：IsMeetUBSize() 随 highAxisInner 单调递增（NC越多，Buffer越大），所以可以二分。

#### **3.2 SplitUnalignDHW：按DHW切分**

```
PlainText
```

目标: 逐步缩小DHW的Inner，直到UB装得下且核数够用

初始: dOutputInner = D\_out, hOutputInner = H\_out, wOutputInner = W\_out

循环:

  while (不满足核数 || 不满足UB) {

    DynamicAdjustmentDWH()  // 缩小某个维度的Inner

  }

DynamicAdjustmentDWH 优先级:

  1. 先切D (dOutputInner > 1 → 减半)

  2. 再切H (hOutputInner > 1 → 减半)

  3. 最后切W (wOutputInner → 减半)

  

  优先切D/H是因为:

  - W方向对齐要求高（32元素对齐），切W浪费更多padding

  - D/H切分更"干净"，padding浪费少

***

### **四、DoBufferCalculate：计算Buffer大小**

```
C++
```

void DoBufferCalculate() {

    // 1. 计算每个block对应的输入空间范围

    dInputInner = CeilDiv(dOutputInner × D\_in / D\_out) + 1  // +1: corner可能偏移1

    hInputInner = CeilDiv(hOutputInner × H\_in / H\_out) + 1

    wInputInner = CeilDiv(wOutputInner × W\_in / W\_out) + 1

    

    // 2. 对齐

    wOutputInnerAligned = CeilAlign(wOutputInner, 32)  // W对齐到32

    wInputInnerAligned = CeilAlign(wInputInner, 32)

    

    // 3. Buffer大小

    gradBufferSize = highAxisInner × dOutputInner × hOutputInner × wOutputAligned 

    × sizeof(T)

    argmaxBufferSize = highAxisInner × dOutputInner × hOutputInner × 

    wOutputAligned × sizeof(INDEX)

    outputBufferSize = highAxisInner × dInputInner × hInputInner × wInputAligned 

    × sizeof(float)

    

    // 4. 总大小（双缓冲）

    totalBufferSize = outputBufferSize + (gradBufferSize + argmaxBufferSize) × 2

}

**为什么 dInputInner = CeilDiv(dOutputInner × D\_in / D\_out) + 1？**

```
PlainText
```

考虑 D\_in=7, D\_out=3, dOutputInner=2 (处理od=0和od=1)

od=0: start=0, end=2 → 输入范围 \[0,2)

od=1: start=2, end=4 → 输入范围 \[2,4)

dInputInner = CeilDiv(2 × 7 / 3) + 1 = CeilDiv(4.67) + 1 = 5 + 1 = 6

实际需要: end(1) - start(0) = 4 - 0 = 4

但+1是因为corner偏移可能让范围多1

更精确的算法是用 GetStart/GetEnd，但Tiling时不知道具体的block索引，

所以用近似值 +1 留余量

**UB布局**：

```
PlainText
```

┌────────────────────────────────────────────────────────────┐

│ outputBuf (1份)                                            │

│ 大小: highAxisInner × dInputInner × hInputInner × wInputAligned × 4 │

├────────────────────────────────────────────────────────────┤

│ gradBuf\[0] + argmaxBuf\[0] (双缓冲第1份)                    │

├────────────────────────────────────────────────────────────┤

│ gradBuf\[1] + argmaxBuf\[1] (双缓冲第2份)                    │

└────────────────────────────────────────────────────────────┘

***

### **五、Outer/Tail 计算**

```
C++
```

// W维度

wOutputOuter = CeilDiv(W\_out, wOutputInner)

wOutputTail = (W\_out % wOutputInner == 0) ? wOutputInner : W\_out % wOutputInner

// H维度 (同理)

// D维度 (同理)

// NC维度 (同理)

**Tail的含义**：最后一个block可能不满，用Tail记录实际大小。

**示例**：W\_out=10, wOutputInner=4

```
PlainText
```

wOutputOuter = CeilDiv(10, 4) = 3

wOutputTail = 10 % 4 = 2  (最后一个block只有2个W)

Block 0: W=\[0,4)  → 4个W

Block 1: W=\[4,8)  → 4个W

Block 2: W=\[8,10) → 2个W (Tail)

***

### **六、DoUBTiling 中的 ProBatchSize 计算**

```
C++
```

// 1. 初始值

wProBatchSize = 1

hProBatchSize = 1

dProBatchSize = 1

// 2. 检查1D路径是否可行

wFullBatchCount = wOutputInner / wProBatchSize  // = wOutputInner

if (wFullBatchCount × 2 × indexBytes > vRegSize) {

    return;  // W维度太大，只能用1D路径，ProBatchSize保持1

}

// 3. 计算H方向并发数

hFullBatchCount = hOutputInner / hProBatchSize  // = hOutputInner

hConcurrentCount = vRegSize / (wFullBatchCount × indexBytes)

// 调整hConcurrentCount使其能整除hFullBatchCount

while (hFullBatchCount % hConcurrentCount != 0 && hConcurrentCount > 1) {

    hConcurrentCount--;

}

hProBatchSize = hFullBatchCount / hConcurrentCount

// 4. 计算D方向并发数

dFullBatchCount = dOutputInner / dProBatchSize

hwFullBatchCount = wFullBatchCount × hFullBatchCount

dConcurrentCount = vRegSize / (hwFullBatchCount × indexBytes)

// 调整dConcurrentCount使其能整除dFullBatchCount

while (dFullBatchCount % dConcurrentCount != 0 && dConcurrentCount > 1) {

    dConcurrentCount--;

}

dProBatchSize = dFullBatchCount / dConcurrentCount

**ProBatchSize的本质**：

```
PlainText
```

ProBatchSize = FullBatchCount / ConcurrentCount

ConcurrentCount = VReg能放下的维度并发数

ProBatchSize = 每组有多少个元素在VReg中并行处理

示例: hOutputInner=6, vRegSize=256, wFullBatchCount=4, indexBytes=4

hConcurrentCount = 256 / (4 × 4) = 16 → 但hFullBatchCount=6 < 16

hConcurrentCount = 6

6 % 6 == 0 → 不需要调整

hProBatchSize = 6 / 6 = 1

这意味着H方向6行全部并发，每行1个元素一组

**为什么需要整除调整？**

```
PlainText
```

如果 hFullBatchCount=6, hConcurrentCount=4

6 % 4 = 2 ≠ 0 → 不能均匀分组

调整: hConcurrentCount=3 (6%3==0)

hProBatchSize = 6/3 = 2

这意味着H方向3组并发，每组2行

***

### **七、DoBlockTiling：多核分配**

```
C++
```

// 1. 计算总block数

totalBaseBlockNum = highAxisOuter × dOutputOuter × hOutputOuter × wOutputOuter

// 2. 每个核处理多少个block

normalCoreProcessNum = CeilDiv(totalBaseBlockNum, totalCoreNum)

// 3. 实际使用多少个核

usedCoreNum = CeilDiv(totalBaseBlockNum, normalCoreProcessNum)

// 4. 最后一个核处理多少个block

tailCoreProcessNum = totalBaseBlockNum - normalCoreProcessNum × (usedCoreNum - 1)

**示例**：totalBaseBlockNum=10, totalCoreNum=4

```
PlainText
```

normalCoreProcessNum = CeilDiv(10, 4) = 3

usedCoreNum = CeilDiv(10, 3) = 4

tailCoreProcessNum = 10 - 3 × 3 = 1

核0: block 0,1,2  (3个)

核1: block 3,4,5  (3个)

核2: block 6,7,8  (3个)

核3: block 9      (1个, tail)

***

### **八、TilingKey 与模板实例化**

```
C++
```

uint64\_t GetTilingKey() const {

    uint32\_t idxDtype = (outDataCount <= MAX\_INT32 && inputPlaneSize <= 

    MAX\_INT32) 

                        ? TPL\_INT32 : TPL\_INT64;

    return GET\_TPL\_TILING\_KEY(TPL\_SIMD\_KERNEL, idxDtype, isCheckRange);

}

**TilingKey**

**含义**

SIMD + INT32 + isCheckRange=0

不切DHW，int32索引

SIMD + INT32 + isCheckRange=1

切DHW，int32索引，需边界检查

SIMD + INT64 + isCheckRange=0

不切DHW，int64索引

SIMD + INT64 + isCheckRange=1

切DHW，int64索引，需边界检查

***

### **九、完整 Tiling 流程图**

```
PlainText
```

┌──────────────────────────────────────────────────────────────────────┐

│  输入: (N,C,D\_in,H\_in,W\_in) + (N,C,D\_out,H\_out,W\_out)              │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  InitializationVars                                                  │

│  ├── 读取维度: gradInput(D/H/W), gradOutput(D/H/W)                  │

│  ├── 硬件参数: vRegSize=256, ubBlockSize=32, availableUb=ubSize-2KB │

│  ├── 数据类型: inputBytes=4(float), indexBytes=4/8(int32/int64)     │

│  ├── 对齐参数: maxDataNumInOneBlock=8, proDataNumInOneBeatT2=64     │

│  └── 重叠检测: isOverlap = D\_in%D\_out || H\_in%H\_out || W\_in%W\_out  │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  IsCapable?                                                          │

│  ├── 格式 != NCDHW → false (交给SIMT)                               │

│  └── 最小切分(1×1×1×min(W,64))的totalBuffer > availableUb → false   │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓ true

┌──────────────────────────────────────────────────────────────────────┐

│  SearchBestTiling                                                    │

│  ├── TrySplitNC (isCheckRange=0):                                    │

│  │   ├── 尝试 highAxisInner = NC/coreUsedForBestPerformance          │

│  │   │   DHW完整，只切NC                                             │

│  │   │   if (IsMeetUBSize && IsMeetTargetCoreNum) → 成功             │

│  │   └── 二分搜索 \[1, NC] 找最大highAxisInner                        │

│  │                                                                   │

│  └── SplitUnalignDHW (isCheckRange=1):                               │

│      ├── 初始: DHW完整, highAxisInner=1                              │

│      └── 循环缩小: D→H→W 优先级                                      │

│          每次缩小一个维度的Inner                                       │

│          直到 IsMeetUBSize && IsMeetTargetCoreNum                     │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  DoBufferCalculate                                                   │

│  ├── dInputInner = CeilDiv(dOutputInner × D\_in/D\_out) + 1           │

│  ├── hInputInner = CeilDiv(hOutputInner × H\_in/H\_out) + 1           │

│  ├── wInputInner = CeilDiv(wOutputInner × W\_in/W\_out) + 1           │

│  ├── wOutputAligned = CeilAlign(wOutputInner, 32)                    │

│  ├── wInputAligned = CeilAlign(wInputInner, 32)                      │

│  ├── gradBufferSize = highAxisInner × dOut×hOut×wOutAligned × 4      │

│  ├── argmaxBufferSize = highAxisInner × dOut×hOut×wOutAligned × 4/8  │

│  ├── outputBufferSize = highAxisInner × dIn×hIn×wInAligned × 4       │

│  └── totalBufferSize = outputBuf + (gradBuf+argmaxBuf) × 2           │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  计算Outer/Tail                                                      │

│  ├── wOutputOuter = CeilDiv(W\_out, wOutputInner)                     │

│  ├── wOutputTail = W\_out % wOutputInner (为0则=Inner)                │

│  ├── hOutputOuter/Tail (同理)                                        │

│  ├── dOutputOuter/Tail (同理)                                        │

│  └── highAxisOuter/Tail (同理)                                       │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  计算ProBatchSize                                                    │

│  ├── wProBatchSize = 1 (初始)                                        │

│  ├── if wFullBatchCount × 2 × indexBytes > vRegSize → 保持1D        │

│  ├── hConcurrentCount = vRegSize / (wFullBatchCount × indexBytes)    │

│  │   调整到能整除hFullBatchCount                                      │

│  │   hProBatchSize = hFullBatchCount / hConcurrentCount               │

│  ├── dConcurrentCount = vRegSize / (hwFullBatchCount × indexBytes)   │

│  │   调整到能整除dFullBatchCount                                      │

│  │   dProBatchSize = dFullBatchCount / dConcurrentCount               │

│  └── 最终: wProBatchSize/hProBatchSize/dProBatchSize                 │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  DoBlockTiling                                                       │

│  ├── totalBaseBlockNum = highAxisOuter × dOuter × hOuter × wOuter    │

│  ├── normalCoreProcessNum = CeilDiv(total, coreNum)                  │

│  ├── usedCoreNum = CeilDiv(total, normalCoreProcessNum)              │

│  └── tailCoreProcessNum = total - normal × (used-1)                  │

└───────────────────────────┬──────────────────────────────────────────┘

                            ↓

┌──────────────────────────────────────────────────────────────────────┐

│  SetTilingData + PostTiling                                          │

│  ├── 写入24个字段到TilingData结构体                                   │

│  ├── TilingKey = SIMD + INT32/INT64 + isCheckRange                   │

│  └── BlockDim = usedCoreNum                                          │

└──────────────────────────────────────────────────────────────────────┘

***

### **十、设计要点总结**

1. **两级约束**：UB容量约束（IsMeetUBSize）+ 核数约束（IsMeetTargetCoreNum）
2. **优先不切DHW**：TrySplitNC 优先，避免边界检查开销
3. **切分优先级**：D > H > W，因为W对齐浪费最多
4. **ProBatchSize自适应**：根据VReg容量自动计算最优并行度
5. **整除保证**：hConcurrentCount 必须整除 hFullBatchCount，确保均匀分组
6. **+1余量**：dInputInner 计算 +1，为corner偏移留余量
7. **双缓冲**：grad和argmax各2份，计算和拷贝流水线化

