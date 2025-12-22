# Ascend C指令参数使用指导手册

## 目录

1. [概述](#概述)
2. [指令调用模式](#指令调用模式)
3. [核心参数详解](#核心参数详解)
4. [参数设计范式](#参数设计范式)
5. [参数使用规则](#参数使用规则)
6. [典型使用场景](#典型使用场景)
7. [常见问题与注意事项](#常见问题与注意事项)

---

## 概述

Ascend C指令系统采用统一的参数设计范式，通过模板参数、Tensor操作数、mask控制、迭代参数等机制，实现了灵活且高效的硬件抽象。本手册详细解析指令参数的设计理念和使用方法。

### 设计目标

- **统一性**：所有指令遵循相同的参数模式
- **灵活性**：支持多种调用模式适应不同场景
- **高效性**：通过参数优化实现硬件资源充分利用
- **易用性**：提供简洁的API接口

---

## 指令调用模式

Ascend C指令提供三种调用模式，开发者可根据数据规模和计算需求选择：

### 模式1：整个Tensor参与计算

**特点**：最简单，适用于小规模数据，使用运算符重载

**函数原型示例**：

```cpp
dst = src0 + src1;  // Add操作
dst = src0 - src1;  // Sub操作
dst = src0 * src1;  // Mul操作
```

**参数说明**：

- 无需额外参数
- 运算量为目的LocalTensor的总长度
- 所有元素参与计算

**适用场景**：

- 数据量小（通常≤256字节）
- 简单的一对一计算
- 快速原型开发

**示例**：

```cpp
AscendC::LocalTensor<float> dstLocal = queue.AllocTensor<float>();
AscendC::LocalTensor<float> src0Local = queue.AllocTensor<float>();
AscendC::LocalTensor<float> src1Local = queue.AllocTensor<float>();

// 整个tensor参与计算
dstLocal = src0Local + src1Local;
```

---

### 模式2：Tensor前n个数据计算

**特点**：指定参与计算的元素个数，适用于中等规模数据

**函数原型示例**：

```cpp
template <typename T>
__aicore__ inline void Add(
    const LocalTensor<T>& dst, 
    const LocalTensor<T>& src0, 
    const LocalTensor<T>& src1, 
    const int32_t& count
)
```

**参数说明**：

| 参数名        | 类型              | 说明        |
| ---------- | --------------- | --------- |
| dst        | LocalTensor<T>& | 目的操作数，输出  |
| src0, src1 | LocalTensor<T>& | 源操作数，输入   |
| count      | int32_t         | 参与计算的元素个数 |

**约束条件**：

- count个元素所占空间需要256字节对齐
- 操作数起始地址需要32字节对齐

**适用场景**：

- 数据量中等（几百到几千个元素）
- 需要精确控制计算范围
- 数据连续存储

**示例**：

```cpp
// 计算前512个元素
AscendC::Add(dstLocal, src0Local, src1Local, 512);
```

---

### 模式3：Tensor高维切分计算

**特点**：最灵活，支持大规模数据的分块处理，可精确控制内存访问模式

**函数原型示例**：

```cpp
// mask连续模式
template <typename T, bool isSetMask = true>
__aicore__ inline void Add(
    const LocalTensor<T>& dst,
    const LocalTensor<T>& src0,
    const LocalTensor<T>& src1,
    uint64_t mask,
    const uint8_t repeatTime,
    const BinaryRepeatParams& repeatParams
)

// mask逐bit模式
template <typename T, bool isSetMask = true>
__aicore__ inline void Add(
    const LocalTensor<T>& dst,
    const LocalTensor<T>& src0,
    const LocalTensor<T>& src1,
    uint64_t mask[],
    const uint8_t repeatTime,
    const BinaryRepeatParams& repeatParams
)
```

**核心参数**：

- `mask`：控制每次迭代内参与计算的元素
- `repeatTime`：迭代次数
- `repeatParams`：控制地址步长参数

**适用场景**：

- 大规模数据处理（数千到数万个元素）
- 需要优化内存访问模式
- 需要精确控制计算粒度

**示例**：

```cpp
uint64_t mask = 128;  // 每次迭代处理128个元素
uint8_t repeatTime = 4;  // 迭代4次，共处理512个元素
AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};

AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
```

---

## 核心参数详解

### 1. Tensor操作数参数

#### 1.1 LocalTensor操作数

**定义**：用于存放AI Core中Local Memory（内部存储）的数据

**支持的TPosition**：

- VECIN、VECOUT、VECCALC（通用计算位置）
- A1、A2、B1、B2（矩阵计算专用位置）
- CO1、CO2（Cube计算输出位置）

**参数命名规范**：

- `dst`：目的操作数（输出）
- `src`：源操作数（一元操作）
- `src0`、`src1`：源操作数（二元操作）
- `src0Local`、`src1Local`：LocalTensor类型的源操作数

**对齐要求**：

- 起始地址必须32字节对齐
- 使用`GetSize()`获取的元素个数需要满足计算要求

**数据类型约束**：

- 源操作数和目的操作数的数据类型通常需要保持一致
- 某些指令支持类型转换（如Cast、MulCast）

**示例**：

```cpp
// 创建LocalTensor
AscendC::LocalTensor<half> dstLocal = queue.AllocTensor<half>();
AscendC::LocalTensor<half> src0Local = queue.AllocTensor<half>();
AscendC::LocalTensor<half> src1Local = queue.AllocTensor<half>();

// 使用
AscendC::Add(dstLocal, src0Local, src1Local, 512);
```

#### 1.2 GlobalTensor操作数

**定义**：用于存放Global Memory（外部存储）的全局数据

**使用场景**：

- 数据搬运（DataCopy）
- 大规模数据访问
- Host-Kernel数据传输

**参数命名规范**：

- `srcGlobal`、`dstGlobal`：GlobalTensor类型

**示例**：

```cpp
AscendC::GlobalTensor<half> srcGlobal;
srcGlobal.SetGlobalBuffer((__gm__ half*)srcGm, bufferSize);

AscendC::DataCopy(dstLocal, srcGlobal, 512);
```

---

### 2. Mask参数

Mask参数用于控制每次迭代内哪些元素参与计算，是Ascend C指令系统的核心控制机制。

#### 2.1 Mask连续模式

**定义**：表示前面连续的多少个元素参与计算

**参数类型**：`uint64_t mask`

**取值范围**（与数据类型相关）：

| 数据类型                          | mask取值范围 | 说明             |
| ----------------------------- | -------- | -------------- |
| 16位（half, int16_t, uint16_t）  | [1, 128] | 每次迭代最多处理128个元素 |
| 32位（float, int32_t, uint32_t） | [1, 64]  | 每次迭代最多处理64个元素  |
| 64位（int64_t, uint64_t）        | [1, 32]  | 每次迭代最多处理32个元素  |

**计算规则**：

- mask = 128（half类型）：每次迭代处理前128个连续元素
- mask = 64（float类型）：每次迭代处理前64个连续元素

**使用示例**：

```cpp
// half类型，每次迭代处理128个元素
uint64_t mask = 128;
AscendC::Add(dstLocal, src0Local, src1Local, mask, 4, repeatParams);
```

**适用场景**：

- 数据连续存储
- 需要处理固定数量的元素
- 简单高效的控制方式

#### 2.2 Mask逐bit模式

**定义**：可以按位控制哪些元素参与计算，bit位的值为1表示参与计算，0表示不参与

**参数类型**：`uint64_t mask[]`（数组形式）

**数组长度**（与数据类型相关）：

| 数据类型 | 数组长度 | mask[0]取值范围 | mask[1]取值范围       |
| ---- | ---- | ----------- | ----------------- |
| 16位  | 2    | [0, 2^64-1] | [0, 2^64-1]，不同时为0 |
| 32位  | 1    | (0, 2^64-1] | -                 |
| 64位  | 1    | (0, 2^32-1] | -                 |

**bit位含义**：

- bit位为1：对应位置的元素参与计算
- bit位为0：对应位置的元素不参与计算

**示例**：

```cpp
// half类型，数组长度为2
uint64_t mask[2] = {0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF};  // 全部参与
uint64_t mask[2] = {8, 0};  // 8=0b1000，仅第4个元素参与计算

// float类型，数组长度为1
uint64_t mask[1] = {0xFFFFFFFFFFFFFFFF};  // 全部参与
uint64_t mask[1] = {0x000000000000000F};  // 仅前4个元素参与
```

**适用场景**：

- 需要精确控制每个元素是否参与计算
- 非连续的数据处理
- 复杂的条件计算

**注意事项**：

- 16位类型时，mask[0]和mask[1]不能同时为0
- 32位和64位类型时，mask[0]不能为0

---

### 3. RepeatTime参数

**定义**：重复迭代次数，表示需要执行多少次迭代来完成所有数据的处理

**参数类型**：`uint8_t repeatTime`

**取值范围**：`[0, 255]`

**计算原理**：

- 矢量计算单元每次读取连续的256字节数据进行计算
- 对于大规模数据，需要通过多次迭代（repeat）完成所有数据的读取与计算
- repeatTime表示迭代的次数

**计算方式**：

```
repeatTime = ceil(总数据量 / 单次迭代处理量)
```

**示例**：

```cpp
// 假设有512个half元素（1024字节）
// 每次迭代处理256字节（128个half元素）
// repeatTime = ceil(1024 / 256) = 4
uint8_t repeatTime = 4;
uint64_t mask = 128;  // 每次迭代处理128个元素

AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
```

**注意事项**：

- repeatTime必须与实际数据量匹配
- 如果repeatTime设置过小，部分数据不会被处理
- 如果repeatTime设置过大，可能访问越界

---

### 4. RepeatParams参数

RepeatParams用于控制操作数地址步长，是优化内存访问模式的关键参数。

#### 4.1 UnaryRepeatParams（一元操作）

**结构定义**：

```cpp
struct UnaryRepeatParams {
    uint16_t dstBlkStride;    // 目的操作数同一迭代内DataBlock的地址步长
    uint16_t srcBlkStride;    // 源操作数同一迭代内DataBlock的地址步长
    uint8_t dstRepStride;     // 目的操作数相邻迭代间的地址步长
    uint8_t srcRepStride;     // 源操作数相邻迭代间的地址步长
    bool halfBlock = false;   // CastDeq指令专用，控制结果写入位置
};
```

**参数说明**：

| 参数名          | 类型       | 说明                       | 默认值 |
| ------------ | -------- | ------------------------ | --- |
| dstBlkStride | uint16_t | 目的操作数同一迭代内DataBlock的地址步长 | 1   |
| srcBlkStride | uint16_t | 源操作数同一迭代内DataBlock的地址步长  | 1   |
| dstRepStride | uint8_t  | 目的操作数相邻迭代间的地址步长          | 8   |
| srcRepStride | uint8_t  | 源操作数相邻迭代间的地址步长           | 8   |

**DataBlock Stride（数据块步长）**：

- **含义**：同一迭代内，相邻DataBlock之间的地址间隔
- **单位**：DataBlock个数（1个DataBlock = 32字节）
- **常用值**：
  - `1`：数据连续，无间隔
  - `>1`：数据有间隔，用于处理非连续数据

**Repeat Stride（迭代步长）**：

- **含义**：相邻迭代间，相同DataBlock位置的地址间隔
- **单位**：DataBlock个数
- **常用值**：
  - `8`：数据连续，无间隔（256字节 = 8个DataBlock）
  - `0`：原地操作，不移动
  - `>8`：数据有间隔

**使用示例**：

```cpp
// 数据连续，无间隔
AscendC::UnaryRepeatParams repeatParams = {1, 1, 8, 8};

// 数据有间隔
AscendC::UnaryRepeatParams repeatParams = {1, 2, 8, 16};  // src间隔2个DataBlock

// 原地操作
AscendC::UnaryRepeatParams repeatParams = {1, 1, 0, 0};
```

#### 4.2 BinaryRepeatParams（二元操作）

**结构定义**：

```cpp
struct BinaryRepeatParams {
    uint8_t dstBlkStride;     // 目的操作数同一迭代内DataBlock的地址步长
    uint8_t src0BlkStride;    // 源操作数0同一迭代内DataBlock的地址步长
    uint8_t src1BlkStride;    // 源操作数1同一迭代内DataBlock的地址步长
    uint8_t dstRepStride;     // 目的操作数相邻迭代间的地址步长
    uint8_t src0RepStride;    // 源操作数0相邻迭代间的地址步长
    uint8_t src1RepStride;    // 源操作数1相邻迭代间的地址步长
};
```

**参数说明**：

| 参数名           | 类型      | 说明                       | 默认值 |
| ------------- | ------- | ------------------------ | --- |
| dstBlkStride  | uint8_t | 目的操作数同一迭代内DataBlock的地址步长 | 1   |
| src0BlkStride | uint8_t | 源操作数0同一迭代内DataBlock的地址步长 | 1   |
| src1BlkStride | uint8_t | 源操作数1同一迭代内DataBlock的地址步长 | 1   |
| dstRepStride  | uint8_t | 目的操作数相邻迭代间的地址步长          | 8   |
| src0RepStride | uint8_t | 源操作数0相邻迭代间的地址步长          | 8   |
| src1RepStride | uint8_t | 源操作数1相邻迭代间的地址步长          | 8   |

**使用示例**：

```cpp
// 数据连续，无间隔
AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};

// src0和src1有不同的访问模式
AscendC::BinaryRepeatParams repeatParams = {1, 1, 2, 8, 8, 16};
```

**初始化方式**：

```cpp
// 方式1：使用初始化列表
AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};

// 方式2：使用构造函数
AscendC::BinaryRepeatParams repeatParams(1, 1, 1, 8, 8, 8);
```

---

### 5. Count参数

**定义**：参与计算的元素个数（用于模式2：Tensor前n个数据计算）

**参数类型**：`int32_t count`

**约束条件**：

- count个元素所占空间需要256字节对齐
- count必须大于0
- count不能超过Tensor的实际大小

**计算方式**：

```
count = 需要计算的元素个数
```

**示例**：

```cpp
// 计算前512个元素
AscendC::Add(dstLocal, src0Local, src1Local, 512);

// 计算前256个元素（half类型，256*2=512字节，256字节对齐）
AscendC::Add(dstLocal, src0Local, src1Local, 256);
```

**注意事项**：

- count需要满足256字节对齐要求
- 对于half类型：count必须是128的倍数（128*2=256字节）
- 对于float类型：count必须是64的倍数（64*4=256字节）

---

### 6. ScalarValue参数

**定义**：标量值，用于标量与Tensor的运算

**参数类型**：与Tensor元素类型一致（T或U）

**使用场景**：

- Adds：矢量内每个元素与标量求和
- Muls：矢量内每个元素与标量求积
- LeakyRelu：带泄露的ReLU，需要负斜率参数
- Axpy：标量乘加操作

**示例**：

```cpp
half scalar = 2.0f;
AscendC::Adds(dstLocal, srcLocal, scalar, 512);  // dst = src + 2.0

half alpha = 0.1f;
AscendC::Axpy(dstLocal, srcLocal, alpha, 512);  // dst = dst + alpha * src
```

**类型约束**：

- scalarValue的数据类型需要与源操作数Tensor中的元素保持一致
- 某些指令支持类型转换（如LeakyRelu支持half->float）

---

### 7. RoundMode参数

**定义**：精度转换处理模式，用于Cast等精度转换指令

**参数类型**：`RoundMode`枚举

**枚举定义**：

```cpp
enum class RoundMode {
    CAST_NONE = 0,    // 在转换有精度损失时表示CAST_RINT模式，不涉及精度损失时表示不舍入
    CAST_RINT,        // rint，四舍六入五成双舍入
    CAST_FLOOR,       // floor，向负无穷舍入
    CAST_CEIL,        // ceil，向正无穷舍入
    CAST_ROUND,       // round，四舍五入舍入
    CAST_TRUNC,       // trunc，向零舍入
    CAST_ODD          // Von Neumann rounding，最近邻奇数舍入
};
```

**使用示例**：

```cpp
AscendC::Cast(dstLocal, srcLocal, AscendC::RoundMode::CAST_ROUND, 512);
```

**支持的转换组合**：

- float -> half：CAST_NONE、CAST_ODD
- float -> int32_t：CAST_RINT、CAST_FLOOR、CAST_CEIL、CAST_ROUND、CAST_TRUNC
- half -> int8_t：CAST_FLOOR、CAST_CEIL、CAST_ROUND、CAST_TRUNC、CAST_NONE

---

## 参数设计范式

### 1. 统一的参数顺序

Ascend C指令遵循统一的参数顺序，便于学习和记忆：

**标准顺序**：

```
1. 目的操作数（dst）
2. 源操作数（src/src0/src1）
3. 标量参数（scalarValue，如果有）
4. 控制参数（mask/count）
5. 迭代参数（repeatTime）
6. 步长参数（repeatParams）
7. 其他特殊参数（roundMode、padMode等）
```

**示例对比**：

| 指令类型 | 参数顺序                                                    |
| ---- | ------------------------------------------------------- |
| 一元操作 | `dst, src, mask, repeatTime, repeatParams`              |
| 二元操作 | `dst, src0, src1, mask, repeatTime, repeatParams`       |
| 标量操作 | `dst, src, scalarValue, mask, repeatTime, repeatParams` |
| 精度转换 | `dst, src, roundMode, mask, repeatTime, repeatParams`   |

### 2. 模板参数设计

**类型推导**：

- 使用模板参数`<typename T>`自动推导数据类型
- 支持类型转换：`<typename T, typename U>`

**编译时优化**：

- `template <int countValue>`：编译时确定的值
- `template <bool isSetMask = true>`：默认参数，控制是否设置mask

**示例**：

```cpp
// 自动类型推导
template <typename T>
void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, ...);

// 类型转换
template <typename T, typename U>
void Cast(const LocalTensor<T>& dst, const LocalTensor<U>& src, ...);

// 编译时常量
template <int countValue>
int64_t ScalarGetCountOfValue(uint64_t valueIn);
```

### 3. 参数分组设计

**操作数组**：

- Tensor操作数：dst, src, src0, src1
- 标量操作数：scalarValue

**控制组**：

- 数据量控制：count, mask, repeatTime
- 地址控制：repeatParams（BlkStride, RepStride）

**配置组**：

- 模式配置：roundMode, padMode, reduceMode
- 选项配置：isSetMask（默认true）

### 4. 默认值设计

**常用默认值**：

- `isSetMask = true`：默认设置mask
- `DEFAULT_BLK_STRIDE = 1`：数据连续
- `DEFAULT_REPEAT_STRIDE = 8`：256字节连续

**使用默认值**：

```cpp
// 使用默认isSetMask=true
AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);

// 显式指定isSetMask=false
AscendC::Add<half, false>(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
```

---

## 参数使用规则

### 1. 地址对齐规则

**统一要求**：所有存储单元的对齐要求均为32字节对齐

| 存储单元           | 对齐要求   |
| -------------- | ------ |
| Unified Buffer | 32字节对齐 |
| L1 Buffer      | 32字节对齐 |
| L0C Buffer     | 32字节对齐 |
| BT Buffer      | 32字节对齐 |
| Global Memory  | 32字节对齐 |

**检查方法**：

```cpp
// 确保地址32字节对齐
uint32_t addr = ...;
assert(addr % 32 == 0);

// 确保count满足256字节对齐（模式2）
// half类型：count必须是128的倍数
// float类型：count必须是64的倍数
```

### 2. 地址重叠规则

**目的**：节省地址空间，允许源操作数与目的操作数使用同一块内存

**规则1：单次repeat（repeatTime=1）**

- 源操作数与目的操作数之间要求100%完全重叠
- 不支持部分重叠

**规则2：多次repeat（repeatTime>1）**

- 若存在依赖关系（第N次迭代的目的操作数是第N+1次的源操作数），不支持地址重叠
- 若无依赖关系，可以重叠

**示例**：

```cpp
// 支持：单次repeat，完全重叠
AscendC::Relu(dstLocal, dstLocal, 512);  // 原地操作

// 不支持：多次repeat，存在依赖
// 第1次：dst = Relu(src)
// 第2次：dst = Relu(dst)  // dst被覆盖，不支持重叠

// 支持：多次repeat，无依赖
// src0和src1可以重叠，dst独立
AscendC::Add(dstLocal, src0Local, src0Local, mask, 4, repeatParams);
```

### 3. 数据类型匹配规则

**规则1：基本匹配**

- 源操作数和目的操作数的数据类型通常需要保持一致
- 例外：Cast、MulCast等支持类型转换的指令

**规则2：类型转换**

- 某些指令支持类型转换（如half->float）
- 需要明确指定源类型和目的类型

**示例**：

```cpp
// 类型一致
AscendC::LocalTensor<half> dstLocal, src0Local, src1Local;
AscendC::Add(dstLocal, src0Local, src1Local, 512);

// 类型转换
AscendC::LocalTensor<float> dstLocal;
AscendC::LocalTensor<half> srcLocal;
AscendC::Cast(dstLocal, srcLocal, AscendC::RoundMode::CAST_NONE, 512);
```

### 4. Mask与RepeatTime的关系

**计算关系**：

```
总数据量 = mask * repeatTime（mask连续模式）
```

**验证方法**：

```cpp
uint32_t totalElements = 512;
uint64_t mask = 128;
uint8_t repeatTime = totalElements / mask;  // 4

// 验证
assert(mask * repeatTime == totalElements);
```

**注意事项**：

- mask和repeatTime必须匹配
- 如果数据量不能被mask整除，需要处理尾块
- 可以使用SetMaskCount模式自动处理

### 5. RepeatParams配置规则

**规则1：数据连续场景**

```cpp
// 数据完全连续，无间隔
AscendC::BinaryRepeatParams repeatParams = {
    1,  // dstBlkStride: 目的操作数迭代内连续
    1,  // src0BlkStride: 源操作数0迭代内连续
    1,  // src1BlkStride: 源操作数1迭代内连续
    8,  // dstRepStride: 目的操作数迭代间连续（256字节=8个DataBlock）
    8,  // src0RepStride: 源操作数0迭代间连续
    8   // src1RepStride: 源操作数1迭代间连续
};
```

**规则2：数据有间隔场景**

```cpp
// 源操作数有间隔，目的操作数连续
AscendC::BinaryRepeatParams repeatParams = {
    1,   // dstBlkStride: 目的操作数迭代内连续
    2,   // src0BlkStride: 源操作数0迭代内间隔1个DataBlock
    1,   // src1BlkStride: 源操作数1迭代内连续
    8,   // dstRepStride: 目的操作数迭代间连续
    16,  // src0RepStride: 源操作数0迭代间间隔8个DataBlock
    8    // src1RepStride: 源操作数1迭代间连续
};
```

**规则3：原地操作场景**

```cpp
// 原地操作，不移动地址
AscendC::UnaryRepeatParams repeatParams = {
    1,  // dstBlkStride
    1,  // srcBlkStride
    0,  // dstRepStride: 原地操作
    0   // srcRepStride: 原地操作
};
```

---

## 典型使用场景

### 场景1：小规模数据计算

**数据量**：≤256字节

**推荐模式**：模式1（整个Tensor参与计算）

**示例**：

```cpp
// 简单加法
dstLocal = src0Local + src1Local;

// 简单乘法
dstLocal = src0Local * src1Local;
```

**优点**：

- 代码简洁
- 无需考虑参数配置
- 性能足够

---

### 场景2：中等规模数据计算

**数据量**：几百到几千个元素

**推荐模式**：模式2（Tensor前n个数据计算）

**示例**：

```cpp
// 计算前512个元素
AscendC::Add(dstLocal, src0Local, src1Local, 512);

// 计算前1024个元素（需要256字节对齐）
// half类型：1024*2=2048字节，满足256字节对齐
AscendC::Relu(dstLocal, srcLocal, 1024);
```

**配置要点**：

- count需要满足256字节对齐
- 确保count不超过Tensor大小

---

### 场景3：大规模数据计算

**数据量**：数千到数万个元素

**推荐模式**：模式3（Tensor高维切分计算）

**示例1：数据连续**

```cpp
uint32_t totalElements = 2048;
uint64_t mask = 128;  // 每次迭代处理128个元素
uint8_t repeatTime = totalElements / mask;  // 16次迭代

AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};

AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
```

**示例2：数据有间隔**

```cpp
// 源操作数每隔一个元素读取
uint64_t mask = 64;
uint8_t repeatTime = 8;

AscendC::BinaryRepeatParams repeatParams = {
    1,   // dst连续
    2,   // src0间隔1个DataBlock
    1,   // src1连续
    8,   // dst迭代间连续
    16,  // src0迭代间间隔
    8    // src1迭代间连续
};

AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
```

**示例3：非连续元素计算（mask逐bit模式）**

```cpp
// 只计算第1、3、5、7个元素
uint64_t mask[2] = {0xAAAA, 0xAAAA};  // 0xAAAA = 0b1010101010101010
uint8_t repeatTime = 1;

AscendC::UnaryRepeatParams repeatParams = {1, 1, 0, 0};

AscendC::Relu(dstLocal, srcLocal, mask, repeatTime, repeatParams);
```

---

### 场景4：标量运算

**示例1：Adds（矢量+标量）**

```cpp
half scalar = 2.0f;
AscendC::Adds(dstLocal, srcLocal, scalar, 512);
// 结果：dst[i] = src[i] + 2.0
```

**示例2：Axpy（标量乘加）**

```cpp
half alpha = 0.1f;
AscendC::Axpy(dstLocal, srcLocal, alpha, 512);
// 结果：dst[i] = dst[i] + alpha * src[i]
```

**示例3：LeakyRelu（带参数的激活函数）**

```cpp
half negativeSlope = 0.01f;
uint64_t mask = 128;
uint8_t repeatTime = 4;

AscendC::UnaryRepeatParams repeatParams = {1, 1, 8, 8};

AscendC::LeakyRelu(dstLocal, srcLocal, negativeSlope, mask, repeatTime, repeatParams);
```

---

### 场景5：精度转换

**示例1：float转half**

```cpp
AscendC::LocalTensor<half> dstLocal;
AscendC::LocalTensor<float> srcLocal;

AscendC::Cast(dstLocal, srcLocal, AscendC::RoundMode::CAST_NONE, 512);
```

**示例2：half转int8_t（带取整）**

```cpp
AscendC::LocalTensor<int8_t> dstLocal;
AscendC::LocalTensor<half> srcLocal;

AscendC::Cast(dstLocal, srcLocal, AscendC::RoundMode::CAST_ROUND, 512);
```

---

### 场景6：归约操作

**示例1：ReduceSum（整个Tensor）**

```cpp
AscendC::LocalTensor<float> dstLocal;  // 结果：1个元素
AscendC::LocalTensor<float> srcLocal;   // 输入：512个元素
AscendC::LocalTensor<float> workLocal;  // 工作空间

AscendC::ReduceSum(dstLocal, srcLocal, workLocal, 512);
// 结果：dst[0] = sum(src[0:511])
```

**示例2：WholeReduceSum（每个repeat归约）**

```cpp
uint64_t mask = 128;
uint8_t repeatTime = 4;  // 4个repeat，每个归约后得到1个结果

AscendC::UnaryRepeatParams repeatParams = {1, 1, 1, 8};

AscendC::WholeReduceSum(dstLocal, srcLocal, mask, repeatTime, repeatParams);
// 结果：dst[0:3] = [sum(repeat0), sum(repeat1), sum(repeat2), sum(repeat3)]
```

---

## 常见问题与注意事项

### 1. 参数配置错误

**问题1：mask和repeatTime不匹配**

```cpp
// 错误示例
uint32_t totalElements = 512;
uint64_t mask = 128;
uint8_t repeatTime = 2;  // 错误：2*128=256，不是512

// 正确示例
uint8_t repeatTime = 4;  // 4*128=512
```

**问题2：count不满足对齐要求**

```cpp
// 错误示例（half类型）
AscendC::Add(dstLocal, src0Local, src1Local, 100);  // 100*2=200字节，不满足256字节对齐

// 正确示例
AscendC::Add(dstLocal, src0Local, src1Local, 128);  // 128*2=256字节，满足对齐
```

**问题3：repeatParams配置错误**

```cpp
// 错误示例：数据连续但配置了间隔
AscendC::BinaryRepeatParams repeatParams = {2, 2, 2, 16, 16, 16};  // 错误：数据实际是连续的

// 正确示例
AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};  // 数据连续
```

---

### 2. 地址重叠问题

**问题：多次repeat时地址重叠导致数据错误**

```cpp
// 危险示例：存在依赖的地址重叠
AscendC::Relu(dstLocal, dstLocal, mask, 4, repeatParams);
// 第1次迭代：dst = Relu(dst)
// 第2次迭代：dst = Relu(dst)  // dst已被修改，结果错误

// 正确示例：使用独立的Tensor
AscendC::LocalTensor<half> tmpLocal = queue.AllocTensor<half>();
AscendC::Relu(tmpLocal, dstLocal, mask, 4, repeatParams);
AscendC::Relu(dstLocal, tmpLocal, mask, 4, repeatParams);
```

---

### 3. 数据类型不匹配

**问题：源操作数和目的操作数类型不一致**

```cpp
// 错误示例
AscendC::LocalTensor<float> dstLocal;
AscendC::LocalTensor<half> srcLocal;
AscendC::Add(dstLocal, srcLocal, srcLocal, 512);  // 编译错误：类型不匹配

// 正确示例：使用Cast先转换
AscendC::LocalTensor<float> srcFloatLocal = ...;
AscendC::Cast(srcFloatLocal, srcLocal, AscendC::RoundMode::CAST_NONE, 512);
AscendC::Add(dstLocal, srcFloatLocal, srcFloatLocal, 512);
```

---

### 4. Mask模式选择

**问题：何时使用连续模式，何时使用逐bit模式？**

**连续模式适用**：

- 数据连续存储
- 需要处理固定数量的元素
- 性能优先

**逐bit模式适用**：

- 需要精确控制每个元素
- 非连续的数据处理
- 复杂的条件计算

**示例对比**：

```cpp
// 连续模式：处理前64个元素
uint64_t mask = 64;
AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);

// 逐bit模式：只处理第1、3、5、7...个元素
uint64_t mask[2] = {0xAAAA, 0xAAAA};  // 0xAAAA = 0b1010101010101010
AscendC::Add(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
```

---

### 5. 性能优化建议

**建议1：优先使用模式1（整个Tensor）**

- 代码简洁
- 编译器可以优化
- 适用于小规模数据

**建议2：合理配置repeatParams**

- 数据连续时使用`{1, 1, 1, 8, 8, 8}`
- 避免不必要的地址跳转
- 减少内存访问延迟

**建议3：使用mask连续模式**

- 比逐bit模式性能更好
- 硬件优化更充分
- 代码更简洁

**建议4：避免频繁的类型转换**

- 尽量保持数据类型一致
- 批量转换优于逐个转换
- 考虑使用MulCast等融合指令

---

## 参数配置检查清单

在使用指令前，请检查以下事项：

### 基础检查

- [ ] Tensor操作数地址32字节对齐
- [ ] count参数满足256字节对齐（模式2）
- [ ] mask和repeatTime匹配（mask * repeatTime = 总数据量）
- [ ] 数据类型匹配（或使用支持的转换）

### 地址重叠检查

- [ ] 单次repeat：源操作数和目的操作数100%重叠
- [ ] 多次repeat：检查是否存在依赖关系
- [ ] 存在依赖时：使用独立的Tensor

### RepeatParams检查

- [ ] 数据连续：使用`{1, 1, 1, 8, 8, 8}`（二元）或`{1, 1, 8, 8}`（一元）
- [ ] 数据有间隔：正确配置BlkStride和RepStride
- [ ] 原地操作：RepStride设置为0

### Mask检查

- [ ] 连续模式：mask在有效范围内（16位：[1,128]，32位：[1,64]，64位：[1,32]）
- [ ] 逐bit模式：数组长度正确，mask值有效
- [ ] 16位类型：mask[0]和mask[1]不同时为0

---

## 总结

Ascend C指令参数设计遵循以下核心原则：

1. **统一性**：所有指令使用相同的参数模式
2. **灵活性**：三种调用模式适应不同场景
3. **高效性**：通过参数优化实现硬件资源充分利用
4. **易用性**：提供默认值和简化接口

**关键参数记忆**：

- **dst, src**：操作数
- **mask**：控制参与计算的元素
- **repeatTime**：迭代次数
- **repeatParams**：控制地址步长
- **count**：元素个数（模式2）

**参数关系**：

```
总数据量 = mask × repeatTime（模式3）
总数据量 = count（模式2）
总数据量 = Tensor大小（模式1）
```

通过理解这些参数的设计理念和使用规则，开发者可以高效地使用Ascend C指令系统，实现高性能的算子开发。
