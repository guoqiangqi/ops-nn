# Median算子设计方案

## 1 需求背景（required）

### 1.1 需求来源
本算子为CANN训练营2026第一季算子贡献任务，用于补充CANN神经网络算子库中缺失的Median中位数计算算子，支持PyTorch框架`torch.median`接口的NPU硬件加速。

### 1.2 背景介绍
#### 1.2.1 Median算子功能介绍
Median算子用于计算输入张量在指定维度上的中位数，是深度学习中常用的统计类算子，广泛应用于：
- 数据预处理：异常值检测与去除
- 池化操作：中值池化（Median Pooling）
- 后处理：目标检测中的NMS优化
- 统计分析：特征分布计算

当前CANN算子库中未提供原生的Median算子实现，开发者只能通过CPU fallback方式调用，严重影响模型整体推理和训练性能。本项目基于Ascend C编程语言实现高性能Median算子，支持NPU硬件加速。

#### 1.2.2 Median算子现状分析
PyTorch官方`torch.median`接口支持以下能力：
① 支持float16、float32、bf16、uint8、int8、int16、int32、int64八种数据类型的输入
② 支持任意维度的输入张量（1D~5D）
③ 支持指定任意维度进行中位数计算
④ 支持`keepdim`参数控制输出是否保持原维度
⑤ 当输入维度为None时，计算整个张量的全局中位数

**PyTorch行为对齐说明**：
- 当序列长度n为奇数时，中位数为排序后第`(n-1)/2`个元素（0索引）
- 当序列长度n为偶数时，中位数为排序后第`n/2 - 1`个元素（向下取整，与numpy.median不同）
- 支持广播机制（本算子第一阶段暂不支持，后续可扩展）

## 2 需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。

### 2.2 内部适配模块
适配Aclnn直调接口。

### 2.3 需求模块设计
#### 2.3.1 算子原型
1) 原型设计

|名称|类别|dtype|format|shape|介绍|
|---|---|---|---|---|---|
|input|输入|fp16/fp32/bf16/u8/i8/i16/i32/i64|ND|all|输入张量|
|dim|输入|int|-|-|计算中位数的维度，默认为None|
|keepdim|输入|bool|-|-|是否保持输出维度，默认为False|
|output|输出|同input|ND|同输入（keepdim=True）或减少一维（keepdim=False）|输出中位数张量|

2) 相关约束
Atlas 800I/T A2、Atlas 300I A3训练/推理产品支持float16、float32、bf16、uint8、int8、int16、int32、int64数据类型。

## 3 需求详细设计

### 3.1 使能方式

|上层框架|涉及的框架勾选|
|---|---|
|TF训练/推理||
|Pytorch训练/推理||
|ATC推理||
|Aclnn直调|√|
|OPAT调优||
|SGAT子图切分||

### 3.2 需求总体设计

#### 3.2.1 整体流程图


```mermaid
graph TD
    A[Host Side 参数校验] --> B{空Tensor?}
    B -- 是 --> C[空Tensor边界填充或返回]
    B -- 否 --> D[非连续转Contiguous]
    D --> E{0维标量?}
    E -- 是 --> F[Reshape为1D]
    E -- 否 --> G[保持原shape]
    F --> H[小算子拼接计算]
    G --> H
    H --> I[CheckReduceOutShape]
    I --> J{输出非连续?}
    J -- 是 --> K[l0op::ViewCopy]
    J -- 否 --> L[直接输出]
    K --> M[返回结果]
    L --> M
```

## 3.2.2 host侧设计

Host侧不直接参与计算调度，主要负责**参数校验、空Tensor处理、非连续内存转连续、0维/多维适配、输出Shape校验**。中位数的实际计算通过调用底层l0小算子拼接完成。

### 1) 参数校验（CheckParams / CheckParamsDim）
- **空指针检查**：`self`、`valuesOut`不得为null；`aclnnMedianDim`还需检查`indicesOut`。
- **数据类型检查**：
  - 支持列表：`fp16`、`fp32`、`bf16`、`u8`、`i8`、`i16`、`i32`、`i64`。
  - `valuesOut`必须与`self`同dtype；`indicesOut`必须为`DT_INT64`。
  - 平台差异：Atlas 800I/T A2（DAV_2201）额外支持`bf16`。
- **dim范围检查**：`dim`必须在`[-N, N-1]`范围内；负数dim会映射为正数索引。
- **Shape维度检查**：输入/输出维度数不超过`MAX_SUPPORT_DIMS_NUMS`。
- **输出Shape校验**：`aclnnMedianDim`需根据`keepDim`校验`valuesOut`/`indicesOut`的维度数是否正确（`keepDim=True`同输入维度，`keepDim=False`为输入维度-1；0维输入除外）。

### 2) 空Tensor处理
- **aclnnMedian（全局）**：若输入为空Tensor，按dtype填充边界值后输出：
  - `DT_INT64` → `MIN_INT64`
  - `DT_INT32` → `MIN_INT32`
  - `DT_FLOAT`/`DT_FLOAT16`/`DT_BF16` → `NAN`
  - 其他整型 → `0`
  通过`l0op::Fill`生成填充Tensor，再经`l0op::ViewCopy`写入输出。
- **aclnnMedianDim（指定维度）**：若输入为空Tensor，直接返回空输出，不执行后续计算。

### 3) 数据预处理
- **Contiguous**：若输入内存非连续，调用`l0op::Contiguous`转为连续Tensor。
- **0维适配（aclnnMedianDim）**：若输入为0维标量（`dimNum == 0`），通过`MedianAdaptInputZeroDimTensor` reshape为`[1]`，保证后续Sort/Gather逻辑通用。
- **全局降维（aclnnMedian）**：若输入维度不为1，通过`ReduceOneDim`将多维shape flatten为1维（`[total_elements]`）。

### 4) ReduceShape预计算（aclnnMedianDim）
通过`GetReduceShape`提前计算去掉`dim`轴后的目标shape，供`keepDim=False`时`Reshape`使用。

---

## 3.2.3 小算子拼接流程

本算子采用**小算子拼接（Composite Op）**方案实现，通过编排l0算子完成与PyTorch完全对齐的中位数逻辑。

### （1）aclnnMedianDim 拼接流程（指定维度）

```mermaid
graph TD
    A[Input Tensor] --> B[参数校验]
    B --> C{空Tensor?}
    C -- 是 --> D[返回空输出]
    C -- 否 --> E[l0op::Contiguous]
    E --> F{dimNum == 0?}
    F -- 是 --> G[Reshape to 1D]
    F -- 否 --> H[保持原shape]
    G --> I[GetReduceShape]
    H --> I
    I --> J{dim轴长度 == 1?}
    J -- 是 --> J1[l0op::GatherV2 取唯一值<br/>index=0]<-->J2[跳过Sort与NaN处理]
    J -- 否 --> K1{dim为最后一维?}
    K1 -- 是 --> K2[l0op::Sort axis=-1 stable]
    K1 -- 否 --> L1[l0op::Transpose 交换dim与尾维]
    L1 --> L2[l0op::Sort axis=-1 stable]
    L2 --> L3[l0op::Transpose 还原顺序]
    K2 --> M[计算medianIndex]
    L3 --> M
    M --> N1[l0op::GatherV2 取value]
    M --> N2[l0op::GatherV2 取index]
    N1 --> O{浮点类型?}
    N2 --> O
    O -- 是 --> P1[GetFirstNanIndices]
    O -- 是 --> P2[GetNanMask]
    P1 --> P3[CreateNanTensor + Fill]
    P2 --> P4[l0op::SelectV2 value]
    P3 --> P4
    N2 --> P5[l0op::SelectV2 index]
    O -- 否 --> P6[跳过NaN处理]
    P4 --> Q[CheckReduceOutShape]
    P5 --> Q
    P6 --> Q
    J2 --> Q
    Q --> R{keepDim?}
    R -- 否 --> S1[l0op::Reshape 降维]
    R -- 是 --> S2[保持shape]
    S1 --> T[l0op::Cast indices转INT64]
    S2 --> T
    T --> U{输出非连续?}
    U -- 是 --> V1[l0op::ViewCopy]
    U -- 否 --> V2[直接输出]
    V1 --> W[Output valuesOut / indicesOut]
    V2 --> W
```

**步骤说明：**
1. **Contiguous**：输入非连续时先转连续。
2. **0维适配**：0维标量reshape为`[1]`，避免后续轴越界。
3. **GetReduceShape**：预计算去掉`dim`轴后的shape，用于`keepDim=False`的Reshape。
4. **单元素轴短路（dim轴长度==1）**：
   - 当dim轴仅含单个元素时，中位数即为该元素本身，无需排序。
   - 直接通过`GatherV2(..., dim, index=0)`取值，跳过`Sort`及后续NaN处理链路。
   - 该分支对所有数据类型生效（含BF16），彻底绕开底层Sort算子在BF16单元素轴上的潜在限制，满足任务书"dim轴维度为1"的支持要求。
5. **SortProcess（dim轴长度>1）**：
   - 若`dim`已是最后一维：直接`l0op::Sort(self, -1, false, true, DT_INT32)`。
   - 若`dim`非最后一维：先`Transpose`将`dim`换至最后一维，再`Sort`，最后`Transpose`还原。
   - 必须采用**稳定排序**（`stable=true`），确保NaN行为与PyTorch一致。
   - 返回`sortValues`和`sortIndices`。
6. **计算medianIndex**：`medianIndex = (dim_size - 1) / 2`（向下取整），显式构造为`DT_INT64` Tensor。
7. **GatherV2**：分别对`sortValues`和`sortIndices`执行`GatherV2(..., dim, medianIndexTensor)`。
8. **NaN处理（仅浮点类型，且dim轴长度>1时）**：
   - `GetFirstNanIndices`：通过`Equal`+`MaskedFill`+`ReduceMin`提取首个NaN原始索引。
   - `GetNanMask`：取该轴最后一个值，`NotEqual`自比较生成NaN掩码。
   - `CreateNanTensor` + `Fill`：生成同shape的NaN填充Tensor。
   - `SelectV2`：根据掩码选择NaN或有效中位数值/索引。
9. **Reshape**：若`keepDim=False`，按`GetReduceShape`降维；`keepDim=True`则保持。
10. **Cast**：indices结果强制`Cast`为`DT_INT64`。
11. **CheckReduceOutShape**：校验输出shape。
12. **ViewCopy**：输出非连续时分别拷贝value和indices。

### （2）aclnnMedian 拼接流程（全局中位数）

```mermaid
graph TD
    A[Input Tensor] --> B[参数校验]
    B --> C{空Tensor?}
    C -- 是 --> D[DealMedianEmptyTensor]
    C -- 否 --> E[l0op::Contiguous]
    E --> F{dimNum != 1?}
    F -- 是 --> G[ReduceOneDim]
    F -- 否 --> H[保持1D]
    G --> I{flattenLen > 1?}
    H --> I
    I -- 是 --> J[l0op::Sort axis=-1 stable]
    I -- 否 --> K[跳过Sort]
    J --> L[计算medianIndex]
    K --> L
    L --> M[l0op::GatherV2 axis=0]
    M --> N{浮点类型?}
    N -- 是 --> O[GetNanMask]
    O --> P[CreateNanTensor]
    P --> Q[l0op::SelectV2]
    N -- 否 --> R[跳过NaN处理]
    Q --> S[CheckReduceOutShape]
    R --> S
    S --> T{输出非连续?}
    T -- 是 --> U[l0op::ViewCopy]
    T -- 否 --> V[直接输出]
    U --> W[Output]
    V --> W
```

**步骤说明：**
1. **Contiguous**：非连续输入转连续。
2. **ReduceOneDim**：若输入非1维，将多维shape按元素总数flatten为1维（`[total_elements]`）。
3. **条件Sort**：仅当flatten后的长度`> 1`时调用`l0op::Sort`；长度为1时跳过排序，直接取唯一值。
4. **计算medianIndex**：`(flattenLen - 1) / 2`，构造为`DT_INT64` Tensor。
5. **GatherV2**：沿`axis=0`取出中位数值。
6. **NaN处理（仅浮点）**：`GetNanMask`+`CreateNanTensor`+`SelectV2`。
7. **CheckReduceOutShape**：校验输出shape。
8. **ViewCopy**：非连续输出时执行拷贝。

### （3）拼接约束与关键说明
- **单元素轴支持**：dim轴长度为1时，所有dtype（含BF16）直接走`GatherV2`短路分支，不调用`Sort`，既满足任务书要求又规避底层限制。
- **Sort稳定性**：必须设置`stable=true`，确保NaN在排序后位于序列末尾，与PyTorch行为一致。
- **GatherV2索引类型**：`medianIndex`必须显式构造为`DT_INT64` Tensor。
- **NaN传播**：仅浮点类型走NaN处理分支；整型直接跳过。
- **内存连续性**：`ViewCopy`仅在输出非连续时触发。
- **0维输入**：`aclnnMedianDim`对0维输入预reshape为1维，计算完后再按`keepDim`逻辑输出。
- **空Tensor**：全局median空Tensor返回dtype对应的边界填充值；指定维度median空Tensor返回空。

---

## 3.2.4 kernel侧设计（预留说明）

本算子**第一阶段采用小算子拼接方案**实现，通过编排Ascend底层l0算子（`Sort`、`GatherV2`、`SelectV2`、`Transpose`、`Reshape`、`Cast`、`ViewCopy`等）完成中位数计算，Host侧无自定义Tiling/Kernel逻辑。

单算子Kernel方案（基于Ascend C自定义数据搬入/计算/搬出流程）作为**后续性能优化阶段的预留方向**，本阶段设计文档不涉及UB内存分配、核函数分支及TilingKey设计。

---

### 3.3 支持硬件

|支持的芯片版本|涉及勾选|
|---|---|
|香橙派OrangePi AIpro||
|Atlas 200I/500 A2推理产品||
|Atlas 800I/T A2|√|
|Atlas 300I A3训练/推理产品|√|

## 3.4 算子约束限制（修订）

- **空Tensor**：全局median空Tensor返回边界填充值（INT64→MIN_INT64，INT32→MIN_INT32，浮点→NaN，其他整型→0）；指定维度median空Tensor返回空Tensor。
- **dim范围**：`dim`必须在`[-N, N-1]`范围内，不支持越界访问。
- **多维度计算**：不支持同时在多个维度上计算中位数。
- **单元素轴**：**已支持**dim轴长度为1的场景。当dim轴长度为1时，所有数据类型（含BF16）直接通过`GatherV2`返回唯一值，不触发`Sort`算子。
- **广播机制**：第一阶段暂不支持广播机制。
- **数据连续性**：内部通过`Contiguous`保证计算连续性，对外不强制要求输入连续。



## 4 特性交叉分析

## 5 可维可测分析

### 5.1 精度标准/性能标准

|验收标准|描述(不涉及说明原因)|标准来源|
|---|---|---|
|精度标准|与PyTorch `torch.median` 结果完全一致|PyTorch 2.1.0官方实现|
|性能标准|不低于同等条件下CPU实现性能的2倍|Intel Xeon Platinum 8375C CPU @ 2.90GHz|

### 5.2 兼容性分析
新算子，不涉及兼容性分析

### 5.3 测试用例设计
**功能测试用例**：
1. 1D张量测试：shape=[100], dim=0, keepdim=False/True
2. 2D张量测试：shape=[32, 64], dim=0/1, keepdim=False/True
3. 3D张量测试：shape=[8, 16, 32], dim=0/1/2, keepdim=False/True
4. 4D张量测试：shape=[2, 4, 8, 16], dim=0/1/2/3, keepdim=False/True
5. 5D张量测试：shape=[1, 2, 4, 8, 16], dim=0/1/2/3/4, keepdim=False/True
6. 边界情况测试：shape=[1], shape=[2], shape=[3], dim=0
7. 数据类型测试：float16, float32, bf16, uint8, int8, int16, int32, int64

**精度测试用例**：
- 随机生成100组不同形状、不同数据类型的输入
- 与PyTorch `torch.median` 结果进行逐元素对比
- 要求所有元素完全相等（整数类型）或绝对误差≤1e-6（浮点类型）

**性能测试用例**：
- 测试不同输入形状的性能：shape=[1024, 1024], dim=0/1
- 测试不同数据类型的性能：float16 vs float32
- 与CPU实现进行性能对比
