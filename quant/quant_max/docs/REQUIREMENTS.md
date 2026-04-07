# QuantMax 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-04-02 | CANNBot |
| v1.1 | 架构变更：5种调用方式、AtomicCas跨核同步、双缓冲 | 2026-04-02 | CANNBot |

## 1. 需求背景

- **需求来源**: 业务需求。大模型推理场景中，需要对激活值进行 FP8 量化以降低显存占用和提升推理吞吐，同时需要记录输入张量的绝对值最大值（amax）用于动态量化的 scale 更新。QuantMax 将量化和 amax 计算融合为一个算子，减少对 Global Memory 的访问次数，提升端到端性能。
- **基线对齐**:
  - [x] 用户给定公式（见下方算子规格）

## 2. 运行环境

- **服务器型号**: Atlas A5 训练/推理系列
- **芯片号**: Ascend950DT / Ascend950PR
- **编译宏架构**: DAV_3510（arch35）

**环境说明**:
- 当前物理设备为 Ascend910B3（Atlas A2），目标芯片为 Ascend950（Atlas A5）
- 开发验证阶段使用 cann-simulator（cannsim）进行 Ascend950 bit-accurate 仿真
- CANN 版本: 9.0.0

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | [x] |
| torch_npu 单算子 | [x] |
| torch.compile 入图 | [x] |
| GE 图模式-静态 shape | [x] |
| GE 图模式-动态 shape | [x] |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: QuantMax
- **数学公式**:

  $$y = \text{Cast}(x \times scale, \text{dst\_type}, \text{round\_mode})$$

  $$amax = \max(|x|)$$

  其中：
  - $x$ 为输入张量
  - $scale$ 为量化缩放因子（标量或 1 元素 tensor）
  - $\text{dst\_type}$ 指定输出量化类型（HIFLOAT8 / FP8_E5M2 / FP8_E4M3）
  - $\text{round\_mode}$ 指定 FP32 到 FP8 的舍入模式
  - $amax$ 为输入张量 $x$ 所有元素绝对值的最大值（per-tensor 标量）

- **算子类型**: 融合算子（Elementwise Cast + Reduction Max）

### 4.2 输入输出规格

#### 输入

| 参数名 | shape | dtype | 说明 |
|--------|-------|-------|------|
| x | 1-8维 tensor，任意 shape | FLOAT, BFLOAT16, FLOAT16 | 待量化的输入张量 |
| scale | 1维 tensor（1个元素） | FLOAT | 量化缩放因子。x 乘以 scale 后再 cast 到目标 FP8 类型 |

#### 输出

| 参数名 | shape | dtype | 说明 |
|--------|-------|-------|------|
| y | 与 x 相同 shape | FLOAT8_E5M2, FLOAT8_E4M3, HIFLOAT8（由 dst_type 属性决定） | 量化后的输出张量 |
| amax | 1维 tensor（1个元素） | FLOAT, BFLOAT16, FLOAT16（与 x 的 dtype 一致） | x 绝对值的最大值（per-tensor） |

#### 属性

| 属性名 | 数据类型 | 取值范围 | 说明 |
|--------|----------|----------|------|
| round_mode | string | Cast API 支持的 FP32 到 FP8 的 round_mode | FP32 转 FP8 的舍入模式 |
| dst_type | int | 0, 1, 2 | 输出量化数据类型：0=HIFLOAT8, 1=FLOAT8_E5M2, 2=FLOAT8_E4M3 |

### 4.3 数据类型支持

**输入 x 支持的数据类型**：
- [x] FLOAT (fp32)
- [x] FLOAT16 (fp16)
- [x] BFLOAT16 (bf16)

**输出 y 支持的量化目标类型**（由 dst_type 属性选择）：
- [x] HIFLOAT8（dst_type=0）
- [x] FLOAT8_E5M2（dst_type=1）
- [x] FLOAT8_E4M3（dst_type=2）

**输出 amax 数据类型**：
- 与输入 x 的数据类型一致

**数据类型组合矩阵**：

| x dtype | scale dtype | y dtype（dst_type=0） | y dtype（dst_type=1） | y dtype（dst_type=2） | amax dtype |
|---------|-------------|----------------------|----------------------|----------------------|------------|
| FLOAT | FLOAT | HIFLOAT8 | FLOAT8_E5M2 | FLOAT8_E4M3 | FLOAT |
| FLOAT16 | FLOAT | HIFLOAT8 | FLOAT8_E5M2 | FLOAT8_E4M3 | FLOAT16 |
| BFLOAT16 | FLOAT | HIFLOAT8 | FLOAT8_E5M2 | FLOAT8_E4M3 | BFLOAT16 |

### 4.4 精度要求

- **量化输出 y**: 二进制一致（与参考实现逐 bit 对齐）
- **amax 输出**: 二进制一致

> 说明：精度要求为「二进制一致」，即算子输出需与 Golden 参考实现完全一致，不存在浮点误差容忍。

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnQuantMaxGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *scale,
    int64_t         dstType,
    const char      *roundMode,
    aclTensor       *y,
    aclTensor       *amax,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor);

// 第二段：执行计算
aclnnStatus aclnnQuantMax(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 5.2 参数说明

#### 第一段接口参数

| 参数名 | 类型 | 输入/输出 | 说明 |
|--------|------|----------|------|
| x | const aclTensor* | 输入 | 待量化的输入张量，对应公式中 $x$。支持 FLOAT、FLOAT16、BFLOAT16。shape 维度 1-8。不支持空 Tensor。 |
| scale | const aclTensor* | 输入 | 量化缩放因子，对应公式中 $scale$。数据类型固定为 FLOAT。shape 为 [1]（1 维 1 元素）。不支持空 Tensor。 |
| dstType | int64_t | 输入 | 指定输出量化数据类型。0=HIFLOAT8, 1=FLOAT8_E5M2, 2=FLOAT8_E4M3。 |
| roundMode | const char* | 输入 | FP32 转 FP8 的舍入模式字符串。 |
| y | aclTensor* | 输出 | 量化后的输出张量，对应公式中 $y$。数据类型由 dstType 决定。shape 与 x 相同。不支持空 Tensor。 |
| amax | aclTensor* | 输出 | x 绝对值的最大值，对应公式中 $amax$。数据类型与 x 一致。shape 为 [1]（1 维 1 元素）。不支持空 Tensor。 |
| workspaceSize | uint64_t* | 输出 | 返回需要在 Device 侧申请的 workspace 大小。 |
| executor | aclOpExecutor** | 输出 | 返回 op 执行器，包含了算子计算流程。 |

#### 第二段接口参数

| 参数名 | 类型 | 输入/输出 | 说明 |
|--------|------|----------|------|
| workspace | void* | 输入 | 在 Device 侧申请的 workspace 内存地址。 |
| workspaceSize | uint64_t | 输入 | 在 Device 侧申请的 workspace 大小，由第一段接口 aclnnQuantMaxGetWorkspaceSize 获取。 |
| executor | aclOpExecutor* | 输入 | op 执行器，包含了算子计算流程。 |
| stream | aclrtStream | 输入 | 指定执行任务的 Stream。 |

### 5.3 约束与限制

**数据类型约束**：
- x 的数据类型必须为 FLOAT、FLOAT16、BFLOAT16 之一
- scale 的数据类型固定为 FLOAT
- y 的数据类型由 dstType 参数决定，必须与 dstType 值一致
- amax 的数据类型必须与 x 的数据类型一致

**Shape 约束**：
- x: 1-8 维，任意 shape
- scale: 1 维，元素个数为 1
- y: shape 与 x 完全一致
- amax: 1 维，元素个数为 1

**参数约束**：
- dstType 取值范围为 {0, 1, 2}，超出范围返回参数错误
- roundMode 必须为 Cast API 支持的有效舍入模式字符串，不支持空指针
- 不支持空 Tensor（x、scale、y、amax 均不允许为空 Tensor）
- 不支持 0 元素 Tensor

**平台约束**：
- 仅支持 Ascend950DT / Ascend950PR（Atlas A5 系列），FP8 格式为 arch35 独有特性

### 5.4 返回值

aclnnStatus：返回状态码。

第一段接口完成入参校验，出现以下场景时报错：

| 返回值 | 错误码 | 描述 |
|--------|--------|------|
| ACLNN_ERR_PARAM_NULLPTR | 161001 | x、scale、y、amax 存在空指针。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | x 的数据类型不在支持范围之内。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | scale 的数据类型不是 FLOAT。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | dstType 取值不在 {0, 1, 2} 范围内。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | roundMode 为空指针或无效值。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | x 的 shape 维度不在 1-8 范围之内。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | scale 的 shape 不是 [1]。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | y 或 amax 的 shape 不符合要求。 |

## 6. 图模式 IR 定义

本算子支持 GE 图模式（静态 shape 和动态 shape），需通过 `op_graph/quant_max_proto.h` 提供算子原型注册。

## 7. 性能要求

- **利用率**: 无特定要求
- **带宽**: 内存带宽利用率 > 90%
- **延迟**: 无特定要求
- **性能基线**: 无特定对标基线

## 8. 约束与要求

### 8.1 计算约束

- x 乘以 scale 后的中间结果为 FP32 精度（若 x 为 FP16/BF16 需先提升至 FP32 再乘以 scale 再 Cast 到 FP8）
- amax 的归约计算（求绝对值最大值）需保证数值正确性，不受并行切分顺序影响
- FP8 Cast 的舍入模式由 round_mode 属性控制，必须传递给底层 Cast API

### 8.2 资源约束

- Ascend950 UB 大小：248KB
- 32 字节对齐要求
- AI Core 数量：通过 GetBlockDim() 动态获取，禁止写死核数
- 使用双缓冲（TQue VECIN/VECOUT，BUFFER_NUM=2）以实现 CopyIn/Compute/CopyOut 流水并行

### 8.3 确定性计算

**适用场景**: 含 Reduce 操作（求绝对值最大值 amax）
- **默认支持**: 是
- **累加顺序**: Max 归约满足交换律和结合律，并行归约结果天然确定性
- **数值精度**: Max 操作无浮点累加误差，确定性计算不影响精度
- **性能影响**: 无影响
- **实现策略**: 各核独立求局部 max，最终通过 workspace + AtomicCas 票据机制汇总全局 max（最后一个完成的核执行 reduce）

### 8.4 特殊约束

- FP8 数据类型（FLOAT8_E5M2、FLOAT8_E4M3、HIFLOAT8）为 Ascend950（arch35）独有特性，仅在 DAV_3510 架构下可用
- 本算子仅提供 arch35 实现，不提供 arch32 实现
