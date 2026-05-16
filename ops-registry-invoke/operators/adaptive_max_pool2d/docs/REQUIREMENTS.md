# AdaptiveMaxPool2D 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-05-15 | CANNBot |

## 1. 需求背景

- **需求来源**: 用户需求。在 Ascend 950 (arch35 / DAV_3510) 芯片上实现 AdaptiveMaxPool2D 算子，用于深度学习模型中的自适应最大池化操作。该算子在目标检测（如 SPPNet/Fast R-CNN 等）和分类模型中广泛使用，能够将任意大小的输入特征图转换为固定大小的输出特征图。
- **基线对齐**:
  - [x] 框架 API(PyTorch, 版本: 2.x, `torch.nn.functional.adaptive_max_pool2d`)
  - [ ] 论文公式
  - [ ] 用户给定公式

## 2. 运行环境

- **服务器型号**: Atlas A5 训练系列 / Atlas A5 推理系列
- **芯片号**: Ascend950DT / Ascend950PR (Ascend 910B3 即 arch35)
- **编译宏架构**: DAV_3510
- **CANN 版本**: 9.0.0

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | [x] |
| GE IR 构图 | [x] |
| torch_npu 单算子 | [ ] |
| torch.compile 入图 | [ ] |
| GE 图模式-静态 shape | [ ] |
| GE 图模式-动态 shape | [ ] |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: AdaptiveMaxPool2D
- **数学公式**:

  给定输入 tensor $x$ 的空间维度 $(H_{in}, W_{in})$ 和目标输出大小 $(H_{out}, W_{out})$，对每个输出位置 $(oh, ow)$ 计算对应输入窗口的最大值及其在 $H_{in} \times W_{in}$ 平面上的展平索引。

  **窗口边界计算**（PyTorch 标准）:

  $$
  startH = \lfloor oh \times H_{in} / H_{out} \rfloor, \quad endH = \lceil (oh + 1) \times H_{in} / H_{out} \rceil
  $$

  $$
  startW = \lfloor ow \times W_{in} / W_{out} \rfloor, \quad endW = \lceil (ow + 1) \times W_{in} / W_{out} \rceil
  $$

  **窗口大小**（非固定，取决于 oh、ow 位置）:

  $$
  kH(oh) = endH - startH, \quad kW(ow) = endW - startW
  $$

  **输出计算**:

  $$
  output[n][c][oh][ow] = \max_{startH \le h < endH, \, startW \le w < endW} input[n][c][h][w]
  $$

  $$
  indices[n][c][oh][ow] = \underset{startH \le h < endH, \, startW \le w < endW}{\arg\max} \, input[n][c][h][w] = h^* \times W_{in} + w^*
  $$

  其中 $(h^*, w^*)$ 是使 $input[n][c][h][w]$ 取最大值的位置坐标，索引是在 $H_{in} \times W_{in}$ 平面上的展平索引。

- **仓规划**: registry-invoke 方式的自定义算子

### 4.2 输入输出规格

#### 输入

| 名称 | 含义 | Shape | dtype | 备注 |
|------|------|-------|-------|------|
| input | 输入特征图 | (N, C, H_in, W_in) 或 (C, H_in, W_in) | float16, bfloat16, float32 | 支持 3D 和 4D 输入 |
| output_size | 目标输出空间大小 | (H_out, W_out) | int64 (属性) | H_out 和 W_out 为正整数，可大于、小于或等于 H_in、W_in |
| indices_dtype | 输出索引的数据类型 | 标量 | 属性（枚举值） | 取值为 int32 或 int64 |

#### 输出

| 名称 | 含义 | Shape | dtype | 备注 |
|------|------|-------|-------|------|
| output | 池化结果 | (N, C, H_out, W_out) 或 (C, H_out, W_out) | 与 input 同 dtype | 每个输出位置是对应窗口的最大值 |
| indices | 最大值展平索引 | (N, C, H_out, W_out) 或 (C, H_out, W_out) | int32 或 int64 | 由 indices_dtype 属性决定；索引为 H_in*W_in 平面的展平索引 |

### 4.3 数据类型支持

**输入 dtype**:
- [x] float16
- [x] bfloat16
- [x] float32

**输出 output dtype**: 与输入 input 保持一致

**输出 indices dtype**（由 `indices_dtype` 属性决定）:
- [x] int32
- [x] int64

### 4.4 精度要求

本算子包含两个输出，需分别验证精度：

**output（浮点输出）-- 浮点计算类社区标准（MERE/MARE Threshold）**:

| 数据类型 | MERE Threshold | MARE Threshold（10x） | 数值 |
|---------|----------------|----------------------|------|
| float16 | 2^-10 | 10 * 2^-10 | MERE < 0.000977, MARE < 0.00977 |
| bfloat16 | 2^-7 | 10 * 2^-7 | MERE < 0.00781, MARE < 0.0781 |
| float32 | 2^-13 | 10 * 2^-13 | MERE < 0.000122, MARE < 0.00122 |

> 注: MERE = avg(|actual - golden| / (|golden| + 1e-7)), MARE = max(|actual - golden| / (|golden| + 1e-7))

**indices（整数输出）-- 整数计算类标准**:

| 标准 | 说明 |
|------|------|
| 二进制一致 或 绝对误差为 0 | indices 为精确整数索引，NPU 输出必须与 CPU Golden 结果数值一致 |

> 注: 由于 Max 操作在存在多个相同最大值时 argmax 不唯一，indices 的精度验证需要特殊处理：当多个位置具有相同最大值时，允许返回任意一个最大值位置的索引（但对应 output 值必须正确）。

**标杆构造方法**: 使用 PyTorch CPU 实现 `torch.nn.functional.adaptive_max_pool2d(input, output_size, return_indices=True)` 作为 Golden 参考。

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnAdaptiveMaxPool2DGetWorkspaceSize(
    const aclTensor *input,
    const aclIntArray *outputSize,
    const int64_t indicesDtype,
    aclTensor *output,
    aclTensor *indices,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

// 第二段：执行计算
aclnnStatus aclnnAdaptiveMaxPool2D(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 5.2 参数说明

#### 第一段接口参数

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| input | const aclTensor* | 输入 | 输入特征图，支持 3D (C, H, W) 和 4D (N, C, H, W) 格式，dtype 支持 float16、bfloat16、float32 |
| outputSize | const aclIntArray* | 输入 | 目标输出空间大小 (H_out, W_out)，长度为 2 的整数数组，H_out 和 W_out 必须为正整数 |
| indicesDtype | int64_t | 输入 | 输出索引的数据类型，取值为 ACL_INT32 或 ACL_INT64 |
| output | aclTensor* | 输出 | 池化结果，shape 为 (N, C, H_out, W_out) 或 (C, H_out, W_out)，dtype 与 input 一致 |
| indices | aclTensor* | 输出 | 最大值位置的展平索引，shape 与 output 一致，dtype 由 indicesDtype 决定 |
| workspaceSize | uint64_t* | 输出 | 返回需要在 Device 侧申请的 workspace 大小 |
| executor | aclOpExecutor** | 输出 | 返回 op 执行器，包含了算子计算流程 |

#### 第二段接口参数

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| workspace | void* | 输入 | 在 Device 侧申请的 workspace 内存地址 |
| workspaceSize | uint64_t | 输入 | 在 Device 侧申请的 workspace 大小，由第一段接口获取 |
| executor | aclOpExecutor* | 输入 | op 执行器，包含了算子计算流程 |
| stream | aclrtStream | 输入 | 指定执行任务的 Stream |

### 5.3 约束与限制

**输入约束**:
- input 的维度必须为 3（C, H, W）或 4（N, C, H, W）
- input 的 dtype 必须为 float16、bfloat16 或 float32
- outputSize 数组长度必须为 2，且两个值必须为正整数（> 0）
- H_out 和 W_out 可以大于、小于或等于 H_in 和 W_in（支持上采样场景）

**输出约束**:
- output 的 dtype 必须与 input 的 dtype 一致
- output 的 shape 为 input 的 batch/channel 维度 + (H_out, W_out)
- indices 的 dtype 必须与 indicesDtype 参数指定的类型一致
- indices 的 shape 与 output 一致

**边界情况处理**:
- 空 tensor 输入（N=0 或 C=0）：输出为对应 shape 的空 tensor
- H_out = 1 且 W_out = 1：等同于全局最大池化

**类型推导规则**:
- output dtype = input dtype
- indices dtype = indicesDtype 指定的类型

## 6. 图模式 IR 定义

- **IR 算子名称**: AdaptiveMaxPool2D
- **输入输出规格**:
  - 输入: input (Tensor), outputSize (ListInt), indicesDtype (Int)
  - 输出: output (Tensor), indices (Tensor)
- **属性定义**:
  - outputSize: list of int, 长度为 2，目标输出空间大小
  - indicesDtype: int, 索引输出数据类型
- **动态 shape 支持**: 是（支持动态输入 shape，输出 shape 由 outputSize 属性决定）

## 7. 性能要求

- **利用率**: 暂无明确要求，后续根据实际场景定义
- **带宽**: 暂无明确要求
- **延迟**: 暂无明确要求
- **性能基线**: 对标 PyTorch CPU 实现的正确性，性能优于 CPU 实现

## 8. 约束与要求

### 8.1 计算约束

- 窗口内比较操作为精确计算，不涉及浮点累加溢出风险
- 当窗口内存在多个相同最大值时，返回其中任意一个位置的索引均为合法（PyTorch 对此无确定性要求）
- indices 输出为展平索引（h * W_in + w），值域范围 [0, H_in * W_in - 1]

### 8.2 资源约束

- 内存对齐要求: 32 字节对齐
- AI Core 数量: 运行时通过 `GetBlockDim()` 动态获取，禁止写死核数

### 8.3 确定性计算

**适用场景**: 本算子为逐输出点窗口内求最大值，属于独立求 Max 操作，各输出点之间无依赖。

- **默认支持**: 是（output 值具有确定性）
- **累加顺序**: 不涉及（Max 操作无累加）
- **数值精度**: Max 为比较操作，不引入额外精度损失
- **性能影响**: 无（各输出点独立计算）
- **indices 确定性说明**: 当窗口内存在多个相同最大值时，indices 的确定性取决于实现方式。在相同硬件、相同输入条件下，应保证输出一致。

### 8.4 特殊约束

- **上采样场景**: 当 H_out > H_in 或 W_out > W_in 时，窗口计算公式可能产生大小为 1x1 甚至 0 的窗口。实现中需要确保 endH > startH 且 endW > startW（根据 PyTorch 的 ceil/floor 公式，此条件自然满足）。
- **大 shape 支持**: indices 使用展平索引 h * W_in + w，当 H_in * W_in 较大时需要 int64 索引避免溢出。当 H_in * W_in <= INT32_MAX 时可安全使用 int32。
- **非连续 tensor**: 需支持非连续输入 tensor（stride 不规则），在 ACLNN 层通过 Contiguous 转换处理。

## 9. 可行性评估

### 9.1 算子分类

- **类型**: 逐输出点窗口规约（Reduction with variable window per output point）
- **难度级别**: Level 3（多输出 + 变窗口 + 上采样场景）
- **预估开发周期**: 5-8 天

### 9.2 技术可行性

| 评估项 | 结论 | 说明 |
|-------|------|------|
| 芯片支持 | 可行 | DAV_3510 (Ascend950) 支持所有需要的数据类型和操作 |
| 计算复杂度 | 可行 | 逐输出点独立计算，天然适合多核并行 |
| 内存需求 | 可行 | 窗口大小有限，UB 足够容纳单窗口数据 |
| 多输出 | 需关注 | 同时输出 output 和 indices，需要在 Kernel 中同时写两个输出 |
| 上采样场景 | 需关注 | H_out > H_in 时窗口可能退化为 1x1，需确保正确处理 |
| 变窗口大小 | 需关注 | 不同输出位置的窗口大小不同，Tiling 策略需要考虑负载均衡 |

### 9.3 编程框架初步评估

本算子属于「逐输出点窗口规约」类算子，具有以下特点：
- 每个输出点对应输入空间中一个动态大小的窗口
- 需要在窗口内进行 Max + ArgMax 操作
- 输出包含 value (浮点) 和 index (整数) 两个 tensor

根据 `ascendc-atvoss-design` 的适用性判断，atvoss 框架的 Reduction 模式**不适用**于本算子（原因：带索引归约 + 多输出），应采用**手写 AscendC** 方式实现。

### 9.4 风险项

| 风险 | 影响 | 缓解策略 |
|------|------|---------|
| 上采样场景边界计算 | 窗口退化、索引错误 | 严格按 PyTorch floor/ceil 公式实现，覆盖上采样测试用例 |
| indices 溢出 | int32 下大 shape 溢出 | 根据 indicesDtype 属性选择合适的整数类型 |
| 变窗口负载不均 | 多核性能下降 | 按 N*C 维度切分多核任务，单核内逐点处理 |
| 非对齐数据搬运 | 性能损失 | 使用 DataCopyPad 处理非对齐数据 |
