---
name: datacopypad-detail
description: DataCopyPad（含 PaddingMode 模板）、SetLoopModePara、ResetLoopModePara 三个 AscendC API 的完整用法手册。新代码统一使用 DataCopyExtParams / DataCopyPadExtParams<T>。重点覆盖 Padding 行为、Loop 模式、单次 DataCopyPad 能表达的轴数上限（4 根，超出需 host for 循环）。
type: reference
---

# DataCopyPad 用法详解（含 Loop 模式）

本文整合三个紧密相关的 AscendC API：

- **`DataCopyPad`**：支持非对齐数据搬运的主接口（GM ↔ UB）
- **`SetLoopModePara`** / **`ResetLoopModePara`**：仅在 Ascend 950 上把单次 DataCopyPad 玩成"3 级嵌套循环"的能力开关，必须成对使用

> **API 选型**：新代码统一使用 `DataCopyExtParams` 与 `DataCopyPadExtParams<T>`，不要用老旧的 `DataCopyParams` / `DataCopyPadParams`（字段类型窄、`paddingValue` 强制 `uint64_t`）。旧 API 的兼容性说明见文末附录。

---

## 一、概述与三个 API 的关系

`DataCopyPad` 解决两件事：

1. **非对齐搬运**：GM 上数据可以按 1B 自由对齐；UB 上每"行"占用按 32B 对齐，padding 由 MTE 自动补。
2. **GM→UB 时可选填充**：通过 `DataCopyPadExtParams<T>` 指定 `leftPadding` / `rightPadding` / `paddingValue`，由 MTE 直接写入指定值。

`SetLoopModePara` / `ResetLoopModePara` 是配套的"开关对"：

- `SetLoopModePara` 在 DataCopyPad 之前调用，**使能 loop mode**：让接下来这一次（且仅这一次）DataCopyPad 把 `blockCount` 这一根 burst 维度，再外扩出 `loop1Size`、`loop2Size` 两根循环维度（共 3 级嵌套 burst-group）。
- `DataCopyPad` 调用完后，必须立即 `ResetLoopModePara` 把寄存器复位，否则**下一次同方向的 DataCopyPad 也会被污染**。

---

## 二、产品支持矩阵

| 能力 | Ascend 950PR / 950DT | Atlas A3 训练/推理 | Atlas A2 训练/推理 |
|------|---------------------|-------------------|-------------------|
| `DataCopyPad` 基本搬运 | ✅ 全通路 | ✅ GM↔UB、UB→TSCM | ✅ GM↔UB、UB→TSCM |
| `DataCopyPad` 额外通路（GM↔A1/B1、GM→VECCALC） | ✅ | ❌ | ❌ |
| `PaddingMode` 模板（Normal / Compact） | ✅ | ❌ | ❌ |
| `SetLoopModePara` / `ResetLoopModePara` | ✅ | ❌ | ❌ |

> 非 Ascend 950 平台只能用 `PaddingMode::Normal`（默认）、不能用 Loop 模式；多于 2 根轴的搬运必须靠 host for 循环承担。

---

## 三、DataCopyPad 函数原型（Ext 系列）

只展示 `DataCopyExtParams` + `DataCopyPadExtParams<T>` 的 4 个重载（覆盖三个方向）。所有重载都标记 `__aicore__ inline`，所属命名空间 `AscendC::`。

**方向 1：GM → VECIN/VECOUT**

```cpp
template <typename T, PaddingMode mode = PaddingMode::Normal>
void DataCopyPad(const LocalTensor<T>& dst,
                 const GlobalTensor<T>& src,
                 const DataCopyExtParams& dataCopyParams,
                 const DataCopyPadExtParams<T>& padParams);
```

**方向 2：GM → VECIN/VECOUT（输入/计算 dtype 不同的混合形式）**

```cpp
template <typename T, typename U,
          /* 约束：U == PrimT<T> 且 T != U */>
void DataCopyPad(const LocalTensor<T>& dst,
                 const GlobalTensor<T>& src,
                 const DataCopyExtParams& dataCopyParams,
                 const DataCopyPadExtParams<U>& padParams);
```

**方向 3：VECIN/VECOUT → GM**

```cpp
template <typename T, PaddingMode mode = PaddingMode::Normal>
void DataCopyPad(const GlobalTensor<T>& dst,
                 const LocalTensor<T>& src,
                 const DataCopyExtParams& dataCopyParams);
```

UB → GM 方向**不需要也不支持** `padParams`：UB 侧若 blockLen 不到 32B，框架会自动补假数据让 UB 读出对齐，搬到 GM 时丢弃假数据。

**方向 4：VECIN/VECOUT → TSCM**

```cpp
template <typename T>
void DataCopyPad(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                 const DataCopyExtParams& dataCopyParams,
                 const Nd2NzParams& nd2nzParams);
```

内部路径实际是 `UB → GM → TSCM`，涉及 AIC/AIV 通信，**性能比单纯 GM↔UB 差**。本算子设计中通常不用。

模板参数说明：

- `T`：操作数 dtype。Ascend 950 支持 `bool/int8_t/uint8_t/int16_t/uint16_t/half/bfloat16_t/int32_t/uint32_t/float/complex32/int64_t/uint64_t/double/complex64`；A2/A3 不支持 `bool/complex32/complex64`。
- `mode`（仅 Ascend 950 上有效）：`PaddingMode::Normal`（默认）或 `PaddingMode::Compact`，详见 §七。

---

## 四、参数结构体

### 4.1 `DataCopyExtParams`

```cpp
struct DataCopyExtParams {
    uint16_t blockCount;     // burst 数据块个数，[1, 4095]
    uint32_t blockLen;       // 每个 burst 字节数（永远 byte），[1, 2097151]
    int64_t  srcStride;      // 源相邻 burst 间隔（见 §五 单位规则）
    int64_t  dstStride;      // 目的相邻 burst 间隔（见 §五 单位规则）
    uint32_t rsv;            // 保留位，构造时传 0
};
```

> arch 5102（Ascend 950）/ arch 3510（Atlas A3）下 stride 用 `int64_t`；GM 端 `srcStride` 支持负值，取值范围 `[-blockLen, 2^40)`；UB 端 stride 范围 `[0, 65535]`（UB 不允许负 stride）。

构造时**最后一个参数是 `rsv` 不要漏**：

```cpp
DataCopyExtParams cp{blockCount, blockLen, srcStride, dstStride, 0};
```

**字段默认值速查**（构造时遗漏的字段会取下列默认；为避免 SDK 升级导致默认值漂移，建议**永远显式赋值**所有字段）：

| 字段 | 类型 | 必填 / 默认 | 用途 |
|------|------|-----------|------|
| `blockCount` | `uint16_t` | 必填，无意义默认 | burst 个数，`[1, 4095]`；填 0 = 整批 0 次（不会报错） |
| `blockLen` | `uint32_t` | 必填，无意义默认 | 每 burst 字节数，`[1, 2097151]`；填 0 = 0 字节搬运 |
| `srcStride` | `int64_t` | 必填 / 0 | 源相邻 burst gap（见 §五 单位规则）；单 burst 时填 0 |
| `dstStride` | `int64_t` | 必填 / 0 | 目的相邻 burst gap（见 §五 单位规则）；UB 端不允许负值 |
| `rsv` | `uint32_t` | **必填 0** | 保留位；纯 aggregate struct 可省略（默认 0），但 SDK 升级若加显式构造会报错。建议永远显式补 0 |

### 4.2 `DataCopyPadExtParams<T>`

```cpp
template <typename T>
struct DataCopyPadExtParams {
    bool    isPad;           // true → 用 paddingValue 填；false → 填随机
                             //   ⚠ 仅在 leftPadding/rightPadding 任一非 0 时该语义成立；
                             //   若两 padding 都为 0 且 blockLen 非 32B 对齐，dummy 段
                             //   恒填首元素值，与 isPad 无关。详见 §6.2。
    uint8_t leftPadding;     // 左侧填充元素个数
    uint8_t rightPadding;    // 右侧填充元素个数
    T       paddingValue;    // 填充的具体数值（T 类型，64-bit 时只能 0）
};
```

仅 GM → UB 方向使用。`leftPadding`、`rightPadding` 各自所占字节数都不能超过 32B。

### 4.3 `LoopModeParams`（仅 Ascend 950）

配合 `SetLoopModePara` 使用：

```cpp
struct LoopModeParams {
    uint32_t loop1Size;        // 内层循环次数，[0, 2^21)
    uint32_t loop2Size;        // 外层循环次数，[0, 2^21)
    uint64_t loop1SrcStride;   // 内层相邻迭代源数据块间隔（永远 byte）
    uint64_t loop1DstStride;   // 内层相邻迭代目的数据块间隔（永远 byte）
    uint64_t loop2SrcStride;   // 外层相邻迭代源数据块间隔（永远 byte）
    uint64_t loop2DstStride;   // 外层相邻迭代目的数据块间隔（永远 byte）
};
```

stride 字段取值范围因方向而异：

| 字段 | `OUT_TO_UB`（GM→UB） | `UB_TO_OUT`（UB→GM） |
|------|---------------------|---------------------|
| `loop1SrcStride` / `loop2SrcStride`（**源**侧） | `[0, 2^40)`（GM） | `[0, 2^21)` 且必须 **32B 对齐**（UB） |
| `loop1DstStride` / `loop2DstStride`（**目的**侧） | `[0, 2^21)` 且必须 **32B 对齐**（UB） | `[0, 2^40)`（GM） |

简记：**UB 侧 stride 必须 32B 对齐，且范围窄；GM 侧 stride 范围宽、无对齐约束。**

### 4.4 `DataCopyMVType`

`Set`/`ResetLoopModePara` 的方向参数：

```cpp
enum class DataCopyMVType : uint8_t {
    UB_TO_OUT = 0,   // UB → GM
    OUT_TO_UB = 1,   // GM → UB
};
```

---

## 五、stride 与 blockLen 的"单位"和"语义"

### 5.1 单位速查表

| 字段 | 单位 |
|------|------|
| `DataCopyExtParams.blockLen` | **永远 byte** |
| `DataCopyExtParams.srcStride / dstStride`（**GM 侧**） | byte |
| `DataCopyExtParams.srcStride / dstStride`（**UB 侧**） | **datablock = 32B** |
| `LoopModeParams.*Stride`（无论方向） | **永远 byte** |
| `DataCopyPadExtParams.leftPadding / rightPadding` | **元素个数** |

→ 写 `DataCopyExtParams` 时，stride 单位看的是**该 stride 描述的那一端**（GM 还是 UB），不是数据搬运方向。

→ 写 `LoopModeParams` 时全部统一 byte，**不要**把 UB 侧 stride 误填成 datablock 数。

### 5.2 语义：gap vs advance（极易混淆）

"stride"这个词在 DataCopyPad 体系里**有两种语义**，名字一样意思不一样。务必区分清楚：

| 类型 | 语义 | 出现位置 |
|------|------|---------|
| **gap** | 前一个数据块的**尾**到后一个数据块的**头**的距离（**不含 blockLen 本身**） | `DataCopyExtParams.srcStride / dstStride` |
| **advance** | 前一次迭代/元素起点到后一次起点的距离（包含整段数据） | `LoopModeParams.loop*SrcStride / DstStride`、以及标准 tensor stride（PyTorch / NumPy / 我们 tilingdata 里的 `axisStride`） |

### 5.3 与 tilingdata `axisStride` 的换算

`axisStride` 是 tensor-style advance（按元素计）。换算到 DataCopyPad / Loop 模式的字节 stride：

```
DataCopyExtParams.srcStride（burst 之间）   = axisStride[burst 上游轴] * sizeof(D_T) - blockLen   // 减 blockLen
DataCopyExtParams.dstStride（burst 之间）   = (UB 上 burst 之间的字节 advance) / 32 - blockLen/32  // 单位 datablock，仍减 blockLen
LoopModeParams.loop1/2SrcStride（GM 侧）    = axisStride[对应外层轴] * sizeof(D_T)                // 直接用，不减
LoopModeParams.loop1/2DstStride（UB 侧）    = (UB 上对应外层轴的字节 advance)                     // 直接用，不减
```

口诀：**`DataCopyExtParams.stride` 减一次 blockLen；`LoopModeParams.stride` 不减。**

### 5.4 验证：用 SetLoopModePara 文档原例倒推

源 GM 384 字节连续，分成 4 个 burst-group、每组 2 × 48B = 96B：

- `blockLen = 48`、`blockCount = 2`、`srcStride = 0`（gap）
  - 组内两个 48B 块紧挨着 → gap=0 ✓；若按 advance 思路填 48 就错了
- `loop1SrcStride = 96`、`loop2SrcStride = 192`（advance）
  - 组 0 起点 = 0、组 1 起点 = 0+96 = 96、组 2 起点 = 0+192 = 192、组 3 起点 = 192+96 = 288，恰好覆盖 [0, 384) ✓
  - 若按 gap 思路（组间隔 96 字节）就只能覆盖到 [0, 96)、[192, 288)、[384, …) 越界

### 5.5 实战写法（reduce 算子 A0R0A1R1 bundled CopyIn）

GM pattern A0 R0 A1 R1，UB bundled layout `[A1.i, R0.i, R1_align]`，要装入 burst 尾轴是 R1：

```cpp
// burst 内：blockLen = 一行 R1 的有效字节数
blockLen = R1 * sizeof(D_T);

// burst 之间：沿 R0 维方向跨一格 → tensor advance = axisStride[R0_idx] * sizeof(D_T)
// 但 DataCopyExtParams.srcStride 是 gap，要减 blockLen
srcStride_DataCopyExt = axisStride[R0_idx] * sizeof(D_T) - blockLen;

// loop1 维度对应 A1，axisStride[A1_idx] 是 R1 个元素（GM 上 A1 维 stride）
loop1SrcStride = axisStride[A1_idx] * sizeof(D_T);   // 直接用，不减
```

UB 端 bundled layout 通常紧密排列，`DataCopyExtParams.dstStride = 0`（gap=0）；`LoopModeParams.loop*DstStride` 是 UB 上一整段的字节数（advance）。

### 5.6 partial chunk 下 `dstStride` 与 `paddedSize` 的关系

partial chunk 场景下（如 reduce 算子 last R chunk，`rLen < rUbFactor`），`dstStride` 的计算必须区分**两套尺寸来源**——`paddedSize` 与 `ubSize` 不能混用。

**两套尺寸的角色**：

| 量 | 来源 | 性质 | 用途 |
|---|------|------|------|
| `paddedSize` | tilingdata（固定 UB layout 行宽，per algorithm）| 与 chunk 是否 partial **无关**，全程一个值 | UB 行步距、`dstStride` 推算 |
| `ubSize` | per-chunk 真实数据长度（partial chunk = `rLen`，full chunk = `rUbFactor`）| **per-iter 变化** | `blockLen` = 字节数；`copyPadBytes` = HW 在 UB 占用的字节数 |

**正确公式**：

```cpp
extParams.blockLen          = ubSize * sizeof(D_T);              // per-chunk 真实数据字节数
const int64_t copyPadBytes  = CeilAlign(extParams.blockLen, 32); // HW 在 UB 上实际占的字节（§6.3 32B 颗粒）
const int64_t target0Bytes  = paddedSize * sizeof(D_T);          // 固定 UB 行步距字节数
extParams.dstStride         = (target0Bytes - copyPadBytes) / 32;// 32B 块数，HW 写完一行后跳过
```

**关键不变量**：`paddedSize ≥ CeilAlign(ubSize, BS_INPUT)` 始终成立 → `target0Bytes ≥ copyPadBytes` → `dstStride ≥ 0` 永远合法。

**两类典型错形态**：

```cpp
// ❌ 错形态 1：target0Bytes 用 ubSize（partial 时变小）
const int64_t target0Bytes = ubSize * sizeof(D_T);      // ← 错
extParams.dstStride = (target0Bytes - copyPadBytes) / 32;
// → partial chunk 下 dstStride = 0，后续行覆盖前行

// ❌ 错形态 2：copyPadBytes 用 paddedSize（多算 padding）
const int64_t copyPadBytes = paddedSize * sizeof(D_T);  // ← 错
extParams.dstStride = (target0Bytes - copyPadBytes) / 32;
// → dstStride 偏小，HW 跳过不够，UB 行间互踩
```

**典型症状**：partial chunk 时输出按行错位 `(paddedSize − rLen)` 个元素的累计错位；full chunk 时恰好 ubSize == paddedSize 看不出问题，partial 一上来就翻车。

参 `[[reduce-design-pitfalls]]` #17（公式 + 反例同源条目）。

---

## 六、GM → UB 的 Padding 行为（重点）

`blockLen + leftPadding + rightPadding` 满不满 32B 决定两条不同分支：

### 6.1 满足 32B 对齐

| `isPad` | 左右填充值 |
|---------|-----------|
| `false` | **随机值** |
| `true`  | `paddingValue` |

### 6.2 不满足 32B 对齐

框架自动补一段 dummy 字节让总长度凑齐 32B 对齐：

| `leftPadding` / `rightPadding` | `isPad` | 左右填充 + dummy 的值 |
|--------------------------------|---------|-------------------|
| 都为 0 | (任意) | **dummy = 搬运数据块的第一个元素值** ← ⚠️ 陷阱 |
| 任一非 0 | `false` | 全部随机值 |
| 任一非 0 | `true`  | 全部 `paddingValue` |

第一行是最容易出 bug 的：你以为 padding 区是随机的或全 0，结果是 valid 数据的**首元素值**。如果该值非 0、又被后续运算（如 reduce、log）读到，结果会偏。

⚠ **`isPad=true` 不足以绕过这条**：当 `leftPadding = rightPadding = 0` 时，无论 `isPad` 取值，dummy 都填首元素值。要让 dummy 走 `paddingValue` 路径，**必须 `leftPadding` 或 `rightPadding` 任一非 0**（命中表格第 3 行）。

对精度敏感的场景（如 ReduceSum 的尾 R 维），标准做法是用 `rightPadding` 把 blockLen 补齐到 32B 边界：`rightPadding = (32 − blockLen % 32) / sizeof(T)`（misalign 非 0 时）。`rightPadding × sizeof(T) < 32B`，永远在字段限内。

### 6.3 UB → GM 方向

不需要 `padParams`。UB 侧 blockLen 不到 32B 时，框架自动补 dummy 让 UB 读出对齐；搬到 GM 时 dummy 被丢弃，GM 上只写入 `blockLen` 字节的有效数据，**不需要 GM 侧 32B 对齐**。

---

## 七、`PaddingMode` 模板（仅 Ascend 950）

```cpp
enum class PaddingMode : uint8_t {
    Normal  = 0,   // 默认：每个 burst 各自补齐到 32B
    Compact = 1,   // 紧凑：多个 burst 共享尾部一次补齐
};
```

差别图示：假设 `blockLen=48B`、`blockCount=4`、`leftPadding=0`、`rightPadding=16B`：

- **Normal**：每个 burst 的 48B + 16B padding = 64B，目的 UB 总长度 = 4 × 64 = **256B**
- **Compact**：4 个 burst 紧密排列共 192B，最后整体加 16B padding = **208B**（向上对齐到 224B 或其他依赖 ≥ 32B 对齐规则）

对于"想节省 UB 空间、不在意每个 burst 独立对齐"的场景，Compact 更紧凑。Ascend 950 之外平台只能用 Normal。

---

## 八、Loop 模式（Ascend 950 专属）

### 8.1 设计目的

一次 `DataCopyPad` 默认只能描述 2 个维度：`blockCount × blockLen`。Loop 模式把它扩成 3 个嵌套循环 + 最内 `blockLen`，相当于：

```
for (i2 = 0; i2 < loop2Size; ++i2)               // ← SetLoopModePara 加的最外层
  for (i1 = 0; i1 < loop1Size; ++i1)             // ← SetLoopModePara 加的中间层
    for (i0 = 0; i0 < blockCount; ++i0)          // ← DataCopyPad 自带的 burst 层
      copy blockLen bytes
        from src + i2*loop2SrcStride + i1*loop1SrcStride + i0*srcStride
        to   dst + i2*loop2DstStride + i1*loop1DstStride + i0*dstStride
```

`PaddingMode::Compact` 与 Loop 模式配合时，整批数据的尾部只补一次 padding（而不是每个 burst 都补），适合多维 burst-group 紧密装入 UB。

### 8.2 使用步骤

固定三步骤：

1. `SetLoopModePara(loopParams, type)` — `type` 是方向枚举
2. `DataCopyPad<T, mode>(...)` — 紧接着调用搬运
3. `ResetLoopModePara(type)` — **必做**，否则寄存器残留会污染下一次同方向 DataCopyPad

### 8.3 适用通路

仅 `GM → VECIN`（`OUT_TO_UB`）和 `VECOUT → GM`（`UB_TO_OUT`）。其他通路（GM↔A1/B1、UB→TSCM、UB→VECCALC）不支持 Loop 模式。

### 8.4 关键约束

- 源/目的起始地址必须 32B 对齐（GM 端也是，不是 1B 自由）。
- **目的数据不能在迭代间重叠**：硬件不报错、不告警，但结果会错乱。
- **不同迭代之间允许交织**：内层迭代相邻目的间隔可以小于"相邻连续目的数据块间隔"，只要不重叠。
- 必须 `ResetLoopModePara`，配对使用。

---

## 九、UB 内轴数 vs 单次 DataCopyPad 能力

### 9.1 单次能表达的轴数上限

| 字段 | 描述 | 对应"轴" |
|------|------|---------|
| `blockLen` | burst 内连续 byte 数 | 最内 1 根轴 |
| `blockCount` | burst 数据块个数 | 外面 1 根轴 |
| `loop1Size` | Loop 模式内层 | 更外 1 根轴（仅 Ascend 950） |
| `loop2Size` | Loop 模式外层 | 最外 1 根轴（仅 Ascend 950） |

总结：

| 平台 | 单次 DataCopyPad 可表达最大轴数 |
|------|-------------------------|
| Ascend 950 + Loop 模式 | **4 根**（loop2 × loop1 × blockCount × blockLen 内连续） |
| Ascend 950（不用 Loop 模式） | 2 根（blockCount × blockLen 内连续） |
| Atlas A2 / A3 | 2 根（blockCount × blockLen 内连续） |

### 9.2 超出上限：host for 循环承担

UB 内逻辑轴数 > 单次能力 → 多出的轴必须用 **kernel 里的 for 循环**：每一层 host for 固定一个外层 idx，循环体内 issue 一次 DataCopyPad（或带 Loop 模式的 DataCopyPad）。

### 9.3 映射规则（针对 reduce 类算子的 bundled layout）

UB bundled layout 的"从内到外"顺序映射到 DataCopyPad 字段：

```
最内（burst 内连续 bytes）       → blockLen
往外一根                         → blockCount
再往外一根                       → loop1Size （仅 Ascend 950）
最外（loop 模式才能再多一根）    → loop2Size （仅 Ascend 950）
更外的轴                         → host kernel for 循环
```

tail R 时 burst 尾轴是最内 R；tail A 时 burst 尾轴是最内 A。

### 9.4 三档典型例子（来自 reduce 设计场景）

| pattern | tail | UB 排布（bundled，从外到内） | 轴数 | 单次能否搞定 |
|---------|------|---------------------------|------|---------|
| **A0R0A1R1**（aSplit=A1，rSplit=R0） | R | `[A1.i, R0.i, R1_align]` | 3 | ✅ Ascend 950 一次：`loop1=A1.i, blockCount=R0.i, blockLen=R1B`<br>❌ A2/A3：需要 host for 跑 A1.i |
| **A0R0A1R1A2R2**（aSplit=A2，rSplit=R0） | R | `[A2.i, R0.i, R1, R2_align]` | 4 | ✅ Ascend 950 刚好用满：`loop2=A2.i, loop1=R0.i, blockCount=R1, blockLen=R2B`<br>❌ A2/A3：需要 host for 跑 A2.i / R0.i / R1（3 层 host loop） |
| **A0R0A1R1A2R2A3R3A4**（aSplit=A4，rSplit=R0） | **A** | `[R0.i, R1, R2, R3, A4.i_align]`<br>A4 是 burst 尾轴、按 block 对齐 | 5 | ❌ 即便 Ascend 950 也只能装 4 根 → 必须 host for 拆一根<br>例：host for R0.i 次，每次 issue 一次 loop mode 装 `[R1, R2, R3, A4.i_align]`（4 根） |

要点：

- **tail A 深 pattern**（axisNum ≥ 7、且 rSplit 偏外）会触发 UB 轴数 > 4 的情形 → 必须 host for
- **tail R 中等 pattern**（axisNum ≤ 6）在 Ascend 950 上单次能搞定；A2/A3 因为没 Loop 模式，几乎一定要 host for
- 选哪根轴 host for：通常选最外那根 UB 轴（如示例的 R0.i），剩 4 根用 Loop 模式装入最连续

---

## 十、约束汇总清单

合并三个 API 的所有约束：

### DataCopyPad

1. `blockCount ∈ [1, 4095]`
2. `blockLen ∈ [1, 2097151]`（byte）
3. `leftPadding` 和 `rightPadding` 各自所占字节数 ≤ 32B
4. `paddingValue` 在 64-bit 数据类型（`int64_t/uint64_t/double` 等）下**只能填 0**
5. `LocalTensor` 起始地址必须 32B 对齐；`GlobalTensor` 起始地址无对齐约束（GM 1B 自由）
6. Atlas A2/A3 不支持 `PaddingMode::Compact`、不支持 GM↔A1/B1 / GM→VECCALC 通路

### SetLoopModePara / ResetLoopModePara

7. 仅 Ascend 950PR / 950DT 支持，Atlas A2/A3 完全不支持
8. 适用通路仅 `OUT_TO_UB`、`UB_TO_OUT`
9. `loop1Size` / `loop2Size ∈ [0, 2^21)`
10. UB 端 stride 范围 `[0, 2^21)` 且必须 **32B 对齐**；GM 端 stride 范围 `[0, 2^40)` 无对齐约束
11. 源/目的起始地址必须 32B 对齐（含 GM 端）
12. 目的数据不同迭代间**不能重叠**（硬件不报错，但结果错乱）
13. 必须以 `SetLoopModePara → DataCopyPad → ResetLoopModePara` 三步成对使用，缺一不可

---

## 十一、完整调用示例

### 11.1 GM → UB（Ext 系列，含 paddingValue）

```cpp
AscendC::LocalTensor<half> srcLocal = inQueueSrc.AllocTensor<half>();

// 搬 20 个 half = 40B 有效数据，rightPadding 2 个元素 (=4B)，右侧填 0
AscendC::DataCopyExtParams      copyParams{1, 20 * sizeof(half), 0, 0, 0};
AscendC::DataCopyPadExtParams<half> padParams{/*isPad=*/true, 0, 2, half(0)};

AscendC::DataCopyPad(srcLocal, srcGlobal, copyParams, padParams);
inQueueSrc.EnQue<half>(srcLocal);
```

### 11.2 UB → GM（Ext 系列）

```cpp
AscendC::LocalTensor<half> dstLocal = outQueueDst.DeQue<half>();

// UB 上有 20 个 half (=40B) 要搬到 GM。UB 侧框架自动补 8B 假数据让 64B 读对齐，
// 写到 GM 时丢弃假数据，GM 只写 40B 有效数据
AscendC::DataCopyExtParams copyParams{1, 20 * sizeof(half), 0, 0, 0};
AscendC::DataCopyPad(dstGlobal, dstLocal, copyParams);
outQueueDst.FreeTensor(dstLocal);
```

### 11.3 Ascend 950 双向 round-trip（Loop 模式 + Compact）

数据布局：int8、外层循环 2 次、内层循环 2 次、每次内层 issue 2 个 burst（每 burst 48B）。总元素数 = 2 × 2 × 2 × 48 = 384 字节。

```cpp
AscendC::LocalTensor<int8_t> srcLocal = inQueueSrc.AllocTensor<int8_t>();

// 1) GM → UB：先 SetLoopModePara，再 DataCopyPad（Compact），再 Reset
AscendC::DataCopyExtParams      copyParams{2, 48 * sizeof(int8_t), 0, 0, 0};
AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, 0};  // 不填充

AscendC::LoopModeParams loopParam2Ub{/*loop1Size=*/2, /*loop2Size=*/2,
                                     /*loop1SrcStride=*/96,  /*loop1DstStride=*/128,
                                     /*loop2SrcStride=*/192, /*loop2DstStride=*/288};
AscendC::SetLoopModePara(loopParam2Ub, DataCopyMVType::OUT_TO_UB);
AscendC::DataCopyPad<int8_t, PaddingMode::Compact>(
    srcLocal, srcGlobal, copyParams, padParams);
AscendC::ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
inQueueSrc.EnQue(srcLocal);

// 2) UB → GM：方向相反，stride 字段对调
AscendC::LocalTensor<int8_t> dstLocal = outQueueDst.DeQue<int8_t>();
AscendC::LoopModeParams loopParam2Gm{2, 2, /*loop1Src(UB)=*/128, /*loop1Dst(GM)=*/96,
                                           /*loop2Src(UB)=*/288, /*loop2Dst(GM)=*/192};
AscendC::SetLoopModePara(loopParam2Gm, DataCopyMVType::UB_TO_OUT);
AscendC::DataCopyPad<int8_t, PaddingMode::Compact>(
    dstGlobal, dstLocal, copyParams);
AscendC::ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
outQueueDst.FreeTensor(dstLocal);
```

### 11.4 5 根轴场景：host for + Loop 模式配合

`A0R0A1R1A2R2A3R3A4` + tail A + aSplit=A4 + rSplit=R0，UB 排布 `[R0.i, R1, R2, R3, A4.i_align]`，5 根超出单次能力。host for 跑最外的 R0.i，剩 4 根用 Loop 模式装入：

```cpp
// 外层 host for —— rSplit chunk 上的 R0.i 个元素
for (uint32_t r0 = 0; r0 < rUbFactor; ++r0) {
    AscendC::DataCopyExtParams copyParams{
        /*blockCount=*/static_cast<uint16_t>(R3),                                // burst 之上一根轴 = R3
        /*blockLen=*/  A4_i * sizeof(D_T),                                       // burst 尾 = A4 有效字节
        /*srcStride=*/ (axisStride[R3_idx] - A4_i) * sizeof(D_T),                // gap (尾→头)：R3 advance − blockLen，byte
        /*dstStride=*/ 0,                                                        // gap (尾→头)：UB 紧密排列 gap=0，单位 datablock
        /*rsv=*/0};
    // blockLen = A4_i * sizeof(D_T)，可能不 32B 对齐 → 必须 rightPadding > 0
    // 否则 dummy 段填首元素值（详见 §6.2）。dstStride 跳过段 stale 由下游 VF 清。
    uint32_t blockLenBytes = static_cast<uint32_t>(A4_i * sizeof(D_T));
    uint32_t misalign = blockLenBytes & 0x1Fu;
    uint8_t rPad = misalign == 0 ? 0
                 : static_cast<uint8_t>((32u - misalign) / sizeof(D_T));
    AscendC::DataCopyPadExtParams<D_T> padParams{true, 0, rPad, D_T(0)};

    AscendC::LoopModeParams loopParam{
        /*loop1Size=*/R2, /*loop2Size=*/R1,
        /*loop1SrcStride=*/ axisStride[R2_idx] * sizeof(D_T),                    // advance (头→头)：R2 起点到起点，byte
        /*loop1DstStride=*/ R3 * A4_i_align * sizeof(D_T),                       // advance (头→头)：UB 上一个 R2 段的总字节
        /*loop2SrcStride=*/ axisStride[R1_idx] * sizeof(D_T),                    // advance (头→头)：R1 起点到起点，byte
        /*loop2DstStride=*/ R2 * R3 * A4_i_align * sizeof(D_T)};                 // advance (头→头)：UB 上一个 R1 段的总字节
    AscendC::SetLoopModePara(loopParam, DataCopyMVType::OUT_TO_UB);

    auto srcOffset = baseGmOffset + r0 * axisStride[R0_idx] * sizeof(D_T);
    auto dstOffset = baseUbOffset + r0 * (R1 * R2 * R3 * A4_i_align);
    AscendC::DataCopyPad<D_T, PaddingMode::Normal>(
        srcLocal[dstOffset], srcGlobal[srcOffset], copyParams, padParams);

    AscendC::ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
}
```

提示：

- `blockLen` 用 `A4_i * sizeof(D_T)` 而非 `A4_i_align`（**填有效字节数，框架按 32B 对齐自动补 padding 到 A4_i_align 处**）
- 两类 stride **语义不同、容易写错**：`DataCopyExtParams.srcStride/dstStride` 是 **gap（尾→头）** 且**减一次 blockLen**；`LoopModeParams.loop*Stride` 是 **advance（头→头）** 直接用 `axisStride × sizeof(D_T)`。详见 §5.2~5.3
- UB 侧 stride 单位区别：`DataCopyExtParams.dstStride` 单位是 **datablock(32B)**，`LoopModeParams.loop*DstStride` 单位是 **byte**
- 每轮都要 `ResetLoopModePara`，否则下一轮被污染

非 Ascend 950 平台（A2/A3）不能用 Loop 模式时，这例要再加 2 层 host for（共 3 层）：

```cpp
for (uint32_t r0 = 0; r0 < rUbFactor; ++r0)
  for (uint32_t r1 = 0; r1 < R1; ++r1)
    for (uint32_t r2 = 0; r2 < R2; ++r2) {
        DataCopyExtParams cp{R3, A4_i * sizeof(D_T), srcStride, dstStride, 0};
        DataCopyPadExtParams<D_T> pp{true, 0, 0, D_T(0)};
        // ... 计算 srcOffset / dstOffset
        DataCopyPad(srcLocal[...], srcGlobal[...], cp, pp);
    }
```

---

## 十二、常见陷阱

| 陷阱 | 描述 | 修正 |
|------|------|------|
| **dummy 默认填首元素值** | GM→UB 时 `blockLen + leftPadding + rightPadding` 不 32B 对齐、且 leftPadding=rightPadding=0 时，dummy 等于 valid 数据的第一个元素值（非 0、非随机） | **`isPad=true` 不足以绕过**。让 dummy 走 paddingValue 必须 leftPadding 或 rightPadding 任一非 0。标准做法：`rightPadding = (32 − blockLen % 32) / sizeof(T)` 把 dummy 拉到 paddingValue 路径；若 `dstStride > 0` 跳过段是 stale，下游 VF 显式清。详见 §6.2 |
| **GM 侧 stride 单位混淆** | 把 GM 侧 stride 误填成 datablock（32B 倍数），导致跨越距离变 32 倍 | DataCopyExtParams 里 GM 端 stride 永远 byte，UB 端永远 datablock；LoopModeParams 里 stride 永远 byte |
| **`leftPadding` / `rightPadding` 单位** | 误以为是 byte，实际是**元素个数** | 填元素数；字节数 = 元素数 × `sizeof(T)`，且不能超 32B |
| **Atlas A2/A3 用了 Loop 模式或 Compact** | 编译可能通过、运行行为不定义 | 用 `__NPU_ARCH__` 宏分支；或保守不用 |
| **漏调 `ResetLoopModePara`** | 寄存器残留，下一次同方向 DataCopyPad 也走 loop 模式（参数还是上次的） | 三步成对，写完 `SetLoopModePara` 立刻写 `ResetLoopModePara` 的位置 |
| **64-bit dtype 的 `paddingValue` 非 0** | `int64_t/uint64_t/double` 等 64-bit T 时 paddingValue 只允许 0 | 64-bit 输入 + 需要非 0 填充时，要先 cast 或用 Duplicate 显式写入 |
| **Loop 模式目的迭代重叠** | 不同迭代写到 UB 同一片地址，硬件不报错但结果错乱 | 设计 stride 时严格保证 `loop1DstStride ≥ blockCount × dstStride`、`loop2DstStride ≥ loop1Size × loop1DstStride`，迭代之间不能重叠（允许相邻迭代之间紧密排列、甚至交织，但不能重叠） |
| **UB 内逻辑轴数超过 4 还想单次搬入** | Loop 模式上限 4 根，超出会写溢 / 报错 | host kernel 加 for 循环拆外层（§9.4 例子） |
| **DataCopyExtParams 漏填 `rsv`** | 行为依 SDK 版本而异：纯 aggregate struct 下 omit 通过编译且默认 0；若 SDK 加显式构造或字段顺序变更可能编译报错。无论哪种情形，依赖默认值都不安全 | **永远显式末尾补 0**：`{count, len, srcStride, dstStride, 0}`，不依赖默认初始化 |

---

## 附录：旧 `DataCopyParams` / `DataCopyPadParams`

读到旧代码时可能见到这套 API，签名形如：

```cpp
struct DataCopyParams      { uint16_t blockCount, blockLen, srcStride, dstStride; };
struct DataCopyPadParams   { bool isPad; uint8_t leftPadding, rightPadding; uint64_t paddingValue; };
```

差异：

- `blockLen` / `blockCount` 均为 `uint16_t`，范围比 Ext 版窄
- `srcStride` / `dstStride` 为 `uint16_t`，**不支持负值**
- `paddingValue` 强制 `uint64_t`，与源 dtype 无关、需要手动 `reinterpret_cast`

**新代码统一使用 `DataCopyExtParams` + `DataCopyPadExtParams<T>`**，本文其余章节及示例不再使用旧版。

---

## 与其他知识的关联

- UB bundled layout 约定与轴数分布：见 [[reduce-normal-pattern-design]] §2.1 rule 1
- tail R 时 padding 区需要在 ReduceSum 前清零（regbase VF）：见 [[reduce-normal-pattern-design]] §11 与 §九
- DataCopy 基础（无 padding）：见 `knowledge/ascendc/membase/04-datacopy.md`
