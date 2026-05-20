# EmbeddingBag Regbase 算子 Ascend C 编码规范技术总结

---

## 一、为什么要在 float 精度下计算

### 问题
embedding 行的数据类型 `T` 可能是 half（2字节）或 bfloat16（2字节），直接用低精度累加会导致：
- half 精度范围小（±65504），累加几行就容易溢出
- half/bfloat16 只有 10/8 位有效数字，累加后精度损失严重（大数吃小数）

### 解法：Load → Cast → Compute → Cast → Store

```
UB(half/bf16)  →  寄存器(half/bf16)  →  Cast  →  寄存器(float)  →  计算(float)  →  Cast  →  寄存器(half/bf16)  →  UB(half/bf16)
```

**具体实现（load_store_utils.h）：**

```cpp
// Load: UB低精度 → 寄存器低精度 → Cast → 寄存器float
template <typename T>
void LoadOneTensorForDtypeT(__local_mem__ T *input, RegTensor<float> &dst, MaskReg &preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;                         // 先用half寄存器接收
        DataCopy<half, DIST_UNPACK_B16>(xFp16, input + offset);  // UB→寄存器（拆包）
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);   // half→float 类型转换
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        // 同理：bf16寄存器接收 → Cast→float
    } else {
        DataCopy(dst, input + offset);                  // float直接拷入，无需转换
    }
}

// Store: 寄存器float → Cast → 寄存器低精度 → UB低精度
template <typename T>
void StoreOneTensorForDtypeT(__local_mem__ T *output, RegTensor<float> &src, MaskReg &preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> yFp16;
        Cast<half, float, castTraitB322B16>(yFp16, src, preg);     // float→half 转换（含舍入）
        DataCopy<half, DIST_PACK_B32>(output + offset, yFp16, preg); // 寄存器→UB（打包）
    }
    // bf16同理，int32/int16等有对应的CastTrait
}
```

**关键点：**
- `DIST_UNPACK_B16`：从UB加载16位数据时自动拆包（2个16位元素拆成1个32位槽位）
- `DIST_PACK_B32`：从寄存器存储到UB时自动打包（1个32位槽位打包成2个16位元素）
- `CastTrait`：控制 Cast 的行为——RegLayout（寄存器布局）、SatMode（饱和截断）、MaskMergeMode（mask外区域处理）、RoundMode（舍入模式）

---

## 二、向量寄存器的用途与布局

### 硬件背景
昇腾 AI Core 的 Vector 引擎有一组 256 字节的向量寄存器。不同数据类型占不同的元素数量：

| 类型 | sizeof | 一条寄存器容纳的元素数 |
|------|--------|----------------------|
| float | 4B | 64 |
| half | 2B | 128 |
| bfloat16 | 2B | 128 |
| int32 | 4B | 64 |
| int16 | 2B | 128 |

### 寄存器在代码中的用法

**ComputeAdd 示例（SUM累加）：**

```cpp
RegTensor<T> weightReg;        // 接收weight行（T类型，实际不直接用于计算）
RegTensor<T> outYReg;          // 接收outY当前值（T类型，同样不直接用于计算）
RegTensor<float> weightCastReg; // weight行转float后的值 → 参与Add计算
RegTensor<float> outYCastReg;   // outY转float后的值 → 参与Add计算

// flow:
//   DataCopy(weightReg, addr)     ← UB→寄存器（T类型）
//   Cast(weightCastReg, weightReg) ← T→float类型转换
//   Add(outYCastReg, outYCastReg, weightCastReg) ← float精度累加
//   Store(outYCastReg→outYLocal)  ← float→T转换→UB
```

**为什么声明了 T 类型寄存器却不用？**
- `weightReg/outYReg` 声明了但没有显式使用——因为 `LoadOneTensorForDtypeT<T>` 内部已经处理了从 T 到 float 的完整流程（先 Load T 类型到临时寄存器，再 Cast 到 float），所以外部不需要显式操作 T 寄存器
- 这些声明是为了**编译时分配寄存器资源**（MicroAPI 需要知道总共用了多少寄存器，避免溢出）

**ComputeMax 示例（MAX比较）：**

```cpp
RegTensor<T> weightReg;       // 加载weight行数据
RegTensor<T> outYReg;         // 加载当前最大值
RegTensor<I> maxIndicesCalcReg; // 广播当前行号（Duplicate）
RegTensor<I> maxIndicesReg;    // 存储当前最大值对应的行号

// 流程:
//   DataCopy(outYReg, addr)          ← 加载当前max值
//   DataCopy(weightReg, addr)         ← 加载一行weight
//   Duplicate(maxIndicesCalcReg, value) ← 广播行号到所有位置
//   Compare(cmpMask, weightReg, outYReg) ← 逐元素比较: weight > currentMax ?
//   Select(maxIndicesReg, calcReg, maxIndicesReg, cmpMask) ← 条件选择: 若GT则更新行号
//   Max(outYReg, weightReg, outYReg)  ← 取最大值更新outY
```

---

## 三、Mask 为什么必须设置

### 什么是 Mask
昇腾 Vector 引擎的每条指令可以同时处理最多 128 个元素（float时64个），但实际数据长度往往不是寄存器宽度的整数倍。**Mask 控制哪些元素参与计算，哪些被忽略。**

### 没有Mask会怎样
- 最后一次迭代的数据可能只有 3 个有效元素，但指令会处理 64 个
- 无Mask时，超出有效范围的元素会被当成垃圾数据处理 → 累加结果被污染

### Mask 的三种生成方式

**1. UpdateMask — 按类型生成逐元素mask**

```cpp
MaskReg maskReg = UpdateMask<float>(counter);
// counter=64 → 全1 mask（处理64个float元素）
// counter=3  → 只有前3位是1（处理3个元素，其余61个位置不计算）
// 每次迭代后 counter -= vfLen，直到最后不足一个完整寄存器时产生部分mask
```

**2. MaskPack — 从I类型mask扩展到T类型mask**

```cpp
iMaskRegUpdate = UpdateMask<I>(counter1);       // I=int32: 64位mask
MaskPack(tMaskRegUpdate, iMaskRegUpdate);        // I→T(half): 每个I位扩展成2个T位 → 128位mask
```

**为什么需要 MaskPack？**
当操作涉及不同大小的数据类型（如 T=half, I=int32），同一个逻辑位置在不同类型中占据不同数量的 mask 位：
- int32 类型：逻辑位置 k 占 1 个 mask 位
- half 类型：逻辑位置 k 占 2 个 mask 位（因为一个int32位置对应两个half位置）

MaskPack 将 int32 的 1:1 mask 转换为 half 的 1:2 mask，保证两种类型的操作覆盖相同的逻辑范围。

**3. MaskUnPack — 反向收缩（T→I）**

```cpp
// Compare在T(half)精度下比较 → 生成T尺寸的cmpMask
// Select操作I(int32)寄存器 → 需要I尺寸的mask
MaskUnPack(cmpMaskT2, cmpMask);   // half的128位 → int32的64位（每2位合并成1位）
Select(maxIndicesReg, maxIndicesCalcReg, maxIndicesReg, cmpMaskT2);  // 用I尺寸mask更新行号
```

**为什么 Select 不直接用 T 的 cmpMask？**
- Select 操作的是 I（int32）类型寄存器，每个 I 元素占 4 字节，对应 2 个 T（half）元素
- I 寄存器的 mask 以 4 字节为粒度，不能直接使用 2 字节粒度的 T mask
- MaskUnPack 把 2:1 映射回 1:1，保证"第 k 个 half 比较结果为真"→ "第 k 个 int32 被选中"

### 多级 UnPack 的场景

```cpp
// sizeof(I)/sizeof(T) == 4 时（如 I=int32, T=bfloat16, sizeof比值=4）
MaskPack(tMaskRegUpdate, iMaskRegUpdate);         // 第1次Pack: I→T, 1位→4位
MaskPack(tMaskRegUpdate, tMaskRegUpdate);         // 第2次Pack: 扩展4位→更宽

// 反向：
MaskUnPack(cmpMaskT2, cmpMask);     // 第1次: T→中间
MaskUnPack(cmpMaskT4, cmpMaskT2);   // 第2次: 中间→I
```

### MaskMergeMode — mask外区域怎么处理

```cpp
Add<float, MaskMergeMode::ZEROING>(dst, src1, src2, mask);
// ZEROING: mask外的位置结果置为0（安全，不会带入垃圾数据）
// 不指定时: mask外的位置保留dst原值（可能带垃圾，但某些场景可减少额外指令）
```

本算子全部使用 `ZEROING`，确保 mask 外区域不会污染结果。

---

## 四、为什么用 __local_mem__ + __ubuf__ 而不是 LocalTensor 直接访问

### 问题
MicroAPI 的 DataCopy/Cast/Add 等指令需要**裸地址**（指针），不接受 LocalTensor 对象。

### 解法

```cpp
__local_mem__ T* weightLocalAddr = (__ubuf__ T*)weightLocal.GetPhyAddr();
// GetPhyAddr()       → 获取LocalTensor在UB中的物理地址（返回无属性指针）
// (__ubuf__ T*)      → 加上 __ubuf__ 属性，告诉编译器这是UB内存地址
// __local_mem__ T*   → 声明指针存储在 local memory（AI Core内部高速存储）
```

**内存属性层级：**
| 属性 | 含义 |
|------|------|
| `__gm__` | Global Memory（DDR/HBM），所有核共享，延迟最高 |
| `__ubuf__` | UB（Unified Buffer），单核私有的向量计算缓冲区 |
| `__local_mem__` | local memory，单核私有，存放局部变量/指针 |

- `__local_mem__` 修饰指针变量本身存放的位置（local memory 中，访问快）
- `__ubuf__` 修饰指针指向的数据所在的位置（UB 中，供向量引擎访问）
- MicroAPI 指令用 `__local_mem__ __ubuf__ T*` 类型的指针来寻址 UB 数据

---

## 五、__VEC_SCOPE__ 是什么

```cpp
__VEC_SCOPE__ {
    // ... 所有向量计算指令
}
```

- `__VEC_SCOPE__` 是 MicroAPI 的向量计算域标记
- 声明其中的指令由 Vector 引擎执行
- 编译器在此域内分配向量寄存器资源
- 域内声明的 `RegTensor` 在域结束时自动释放

---

## 六、流水线同步为什么用 SetFlag/WaitFlag 而不是 PipeBarrier

### Ascend C 硬件引擎流水线

```
MTE2 ─→ S ─→ V ─→ MTE3
(GM→UB)  (标量) (向量) (UB→GM)
```

各引擎并行工作，需要事件同步确保数据依赖正确。

### SetFlag + WaitFlag 的用法

```cpp
int32_t eventID = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
SetFlag<HardEvent::MTE2_V>(eventID);   // "我要等这个事件"
WaitFlag<HardEvent::MTE2_V>(eventID);  // "阻塞直到事件发生"
```

**FetchEventID 的含义：**
- 每个事件ID是独一无二的（同一事件不能重复使用）
- 事件ID从 TPipe 的资源池中获取，用完释放
- 事件ID数量有限（约32个），需要合理分配，不能在同一函数内无限获取

**为什么每个同步点都要 FetchEventID：**
- 硬件事件是一次性的：SetFlag→WaitFlag 后该事件ID失效
- 下一次同步必须用新的ID
- 如果复用旧ID，WaitFlag 可能立即返回（旧事件已触发）→ 同步失效

### 同步点的设计原则

```
数据搬运 MTE2(GM→UB) 后:
  需要读UB → MTE2_S 或 MTE2_V (等搬运完成再读)

标量写UB后:
  需要向量读 → S_V (等标量写完成再向量读)
  需要MTE3搬运 → S_MTE3 (等标量写完成再搬运)

向量计算完成后:
  需要标量读 → V_S (等向量完成再标量读)
  需要MTE3搬运 → V_MTE3 (等向量完成再搬运)

MTE3搬运(UB→GM)完成后:
  需要覆盖UB → MTE3_V 或 MTE3_S (等搬运完成再写UB)
```

---

## 七、NonAligned DataCopy（DataCopyUnAlign）的用途

### 问题
ComputeBagSize 计算 `offsets[i+1] - offsets[i]` 时，`offsets[i+1]` 相对于 `offsets[i]` 只偏移了1个元素。向量寄存器一次加载连续的一段数据，如何在加载 offsets[i] 的同时也拿到 offsets[i+1]？

### 解法：DataCopy + DataCopyUnAlignPre + DataCopyUnAlign

```cpp
// 正常加载 offsets[i..i+63]（64个E元素，对齐的）
DataCopy(offsetsReg, offsetsLocalAddrUpdate);

// 预取 offsets[i+1..i+64] 的起始位置（非对齐，偏移1个元素）
DataCopyUnAlignPre(u0, offsetsLocalAddrUpdate + 1);

// 从预取位置加载到寄存器（得到 offsets[i+1..i+64]）
DataCopyUnAlign<E>(offsetsShiftOneReg, u0, offsetsLocalAddrUpdate + 1);

// 相减得到 bagSize: offsetsShiftOneReg - offsetsReg = offsets[i+1]-offsets[i]
Sub(offsetsShiftOneReg, offsetsShiftOneReg, offsetsReg, mask);
```

**DataCopyUnAlignPre 的作用：**
- 告诉硬件下一个 DataCopyUnAlign 的源地址偏移1个元素
- 硬件需要在正式加载前做地址对齐预处理（因为 UB 数据通常按32字节对齐组织，偏移1个元素破坏了对齐）

**为什么不用两个普通的 DataCopy 分别加载 offsets 和 offsets+1？**
- 两个对齐加载会重叠（加载 offsets[0..63] 和 offsets[1..64] 有63个重叠元素）
- DataCopyUnAlign 更高效：一次对齐加载 + 一次偏移加载，硬件内部处理对齐

---

## 八、UnPack/Pack 与类型大小不匹配的处理

### 问题
当 `sizeof(I) != sizeof(E)` 时（如 I=int32, E=int32 没问题，但 I=int32, E=int16 时），ComputeBagSize 的减法结果类型是 E（小类型），而 bagSize 需要存为 I（大类型）。

### 解法

```cpp
if constexpr (sizeof(I) / sizeof(E) == DIGIT_2) {
    // E=int16, I=int32: 一个I位置包含2个E值
    UnPack((RegTensor<I>&)offsetsShiftOneReg, (RegTensor<E>&)offsetsShiftOneReg);
    // UnPack: 把E尺寸寄存器重新解释为I尺寸（2个E→1个I），丢弃高位E值

    Cast<I, E, castTraitInt32Int64>(bagSizeReg, offsetsShiftOneReg, maskIRegUpdate);
    // Cast: 把E类型的差值转换为I类型（int16→int32，扩展位宽）

    DataCopy(bagSizeLocalAddr, bagSizeReg, maskIRegUpdate);
    // 存入I尺寸的bagSize数组
}
```

**UnPack 的物理含义：**
- 寄存器中128个 int16 位置 → 64个 int32 位置
- 每2个连续的 int16 合并成1个 int32（取低位那个作为有效值）
- 这是因为 Sub 减法后，有效的差值只在"每对E元素的第1个"位置上

---

## 九、CeilAlign 与 UB 对齐要求

```cpp
pipe_.InitBuffer(this->inQueueWeight_, 1,
    ops::CeilAlign(tiling_.weightRowFactor * tiling_.weightDimFactor * sizeof(T), UB_AGLIN_VALUE));
// UB_AGLIN_VALUE = 32
```

**为什么UB缓冲区必须32字节对齐：**
- 昇腾 UB 内存按 32 字节为最小管理单元
- DataCopyPad 等搬运指令要求源/目标地址32字节对齐
- 不对齐会导致搬运越界或数据错位
- CeilAlign 向上取整到32字节边界，保证缓冲区大小满足对齐要求

---

## 十、DuplicateNegInf — 为什么用位模式而不是 `-INFINITY`

### 问题
Ascend C 的 `Duplicate(local, value, count)` 指令要求 `value` 的类型与 `local` 的类型一致。但 `-INFINITY` 是 float 常量，不能直接赋给 half/bfloat16 类型（会触发隐式转换，精度可能丢失）。

### 解法：用 IEEE 754 位模式

```cpp
constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;   // float -inf 的IEEE754位模式
constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;       // half -inf 的IEEE754位模式
constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;       // bfloat16 -inf 的IEEE754位模式

using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;
// float→uint32, half/bf16→uint16（因为-inf的位模式长度与类型一致）

Duplicate(localTensor.template ReinterpretCast<computeType>(), NEG_INF_PATTERN, dataLen);
// ReinterpretCast: 把T类型的LocalTensor重新解释为uint类型
// Duplicate: 用uint值填充 → 硬件按位写入，不经过类型转换 → 保留精确的-inf位模式
```

**为什么 ReinterpretCast 而不是直接赋值：**
- `Duplicate` 对 T=half 填充一个 uint16 常量 → 硬件不理解（类型不匹配）
- `ReinterpretCast<uint16_t>` 告诉硬件："这些 half 数据的位模式就是 uint16"
- `Duplicate` 用 uint16 值 0xFC00 填充 → 硬件按 uint16 写入，但 UB 中按 half 解释 → 得到精确的 half -inf

---

## 十一、TQue vs TBuf 的选择原则

### TQue（有队列管理的缓冲区）
- 适用于：需要 Alloc/DeQue/EnQue/Free 生命周期管理的场景
- 深度参数：1（单缓冲）或 2（双缓冲）
- 双缓冲的好处：AllocTensor 时如果有空闲缓冲区，不会覆盖正在被 MTE3 搬运的数据
- 适用场景：weight、indices、offsets、y、bagSize 等**每次处理不同数据**的缓冲区

### TBuf（固定内存缓冲区）
- 适用于：每次处理都用同一块内存，不需要队列管理
- `Get<T>()` 返回永远指向同一块 UB 内存
- 适用场景：
  - `perSampleWeightsBuf_`：每次 Get 得到同一块 float 缓冲区，标量写入后向量读取
  - `maxIndicesCalcBuf_`：每次 Get 同一块 int32 缓冲区，存放有效行号
  - `outQueueOffset2bag_`：每次 Get 同一块 int32 缓冲区，Duplicate+DataCopy到GM

### **TBuf 的风险**
- TBuf 始终指向同一块内存 → 下一次 Get 返回的 LocalTensor 会覆盖上一次的数据
- 如果 MTE3 还在搬运上一次的数据，下一次的写操作会污染搬运 → **这就是 maxIndices 精度 bug 的根因**
- 修复方案：对需要保护的数据改用 TQue<depth=2>，让 AllocTensor 分到不同缓冲区

---

## 十二、paddingIdx 的多层处理策略

### 标量层（S阶段）

```cpp
if (weightIndex == tiling_.paddingIdx) {
    paddingCount++;           // 累加padding数量（用于修正bagSize）
    validRowNumber--;         // 减少有效行数（用于ComputeAdd/ComputeMax的行数参数）
    continue;                 // 跳过，不拷weight行，不参与计算
}
```

**paddingCount 只在 weightLoopIdx==0 累加：**
- bagSize 只需要减一次 padding 数量
- weightLoop 有多次迭代，但 paddingCount 在第一次迭代就已完整统计
- 后续迭代不再累加，避免重复减

### 向量层（V阶段）

- ComputeAdd 的 `indicesNumber` 参数传入 `validRowNumber`（已排除padding）
- 只累加有效行，padding 行根本没有拷入 weightLocal_ → 不会污染累加结果
- perSampleWeights 对 paddingIdx 位置的权重设为 0

### bagSize层（S→MTE3）

```cpp
bagSizeLocal(bagIdx) = bagSizeLocal(bagIdx) - paddingCount;
// ComputeBagSize 算出的是含padding的 bagSize
// 减去 paddingCount 得到实际有效 bagSize
```

---

## 十三、GM 越界保护的三道防线

### 1. offsets 末尾补值

```cpp
offsetsLocal_(curLoopOffsetsNumber) = static_cast<E>(tiling_.indicesNumel);
// 最后一个bag没有 offsets[N+1]，手动补 indicesNumel 作为"下一个offset"
// 这样 ComputeBagSize: bagSize[last] = indicesNumel - offsets[last] = 正确值
```

### 2. indices拷贝长度截断

```cpp
int64_t indicesCopyLen = tiling_.indicesFactor < tiling_.indicesNumel - indiceStart ?
                          tiling_.indicesFactor : tiling_.indicesNumel - indiceStart;
// 不超过 indices 数组末尾：min(indicesFactor, indicesNumel - indiceStart)
```

### 3. perSampleWeights 边界保护

```cpp
if (indiceStart + indicesIdx <= tiling_.sampleWeightNum - 1) {
    // 在数组范围内：正常读取和转换
} else {
    perSampleWeightCountLocal(indicesIndex) = static_cast<float>(0);
    // 超出范围：权重设为0，不影响累加
}

// 拷入时也做截断:
if (indiceStart + tiling_.indicesFactor > tiling_.sampleWeightNum) {
    sampleWeightsDataLen = tiling_.sampleWeightNum > indiceStart ? tiling_.sampleWeightNum - indiceStart : 0;
}
```

---

## 十四、2D Tiling 的必要性

### 纯行方向 tiling 的问题
- embeddingDim 很大时（如 643），单个核处理一个 bag 的所有维度需要很多 weightLoop 迭代
- 如果只有行方向 tiling，核数量受限于 bag 数量 → embeddingDim 大时并行度不够

### 2D tiling 的解法

```
核0: bag[0..k], dim[0..colNormalNum-1]
核1: bag[0..k], dim[colNormalNum..2*colNormalNum-1]
核2: bag[k..2k], dim[0..colNormalNum-1]
核3: bag[k..2k], dim[colNormalNum..2*colNormalNum-1]
```

- 每个 weightLoop 处理 `weightDimFactor` 个维度
- 最后一次可能只处理 `tailLoopWeightNmber` 个维度（不满 weightDimFactor）
- 各核的 y 输出写入 GM 的不同位置（`outYOfset = bag * embeddingDim + weightOfset`），自动拼合

---

## 十五、CastTrait 配置的含义

```cpp
constexpr CastTrait castTraitB162B32 = {
    RegLayout::ZERO,       // 寄存器布局：ZERO模式（低16位有效，高16位填0）
    SatMode::UNKNOWN,      // 饱和模式：不饱和截断
    MaskMergeMode::ZEROING,// mask外区域：置零
    RoundMode::UNKNOWN,    // 舍入模式：扩展精度不需要舍入
};

constexpr CastTrait castTraitB322B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,       // 不饱和：超范围值直接截断为最大/最小值
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,  // 舍入模式：RINT（round to nearest integer, ties to even）
};
```

- **float→half/bf16 舍入必须指定**：从32位精度降到16位，需要决定如何舍入
- **half/bf16→float 不需要舍入**：精度提升，直接扩展
- `CAST_RINT`：IEEE 754 标准的"就近舍入，偶数优先"，精度损失最小