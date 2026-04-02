# HardSwish 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-24 | CANNBot |

## 1. 需求背景

- **需求来源**: 业务需求，实现 HardSwish 激活函数的自定义算子版本（HardSwish），使用 Ascend C 在昇腾 NPU 上高效执行。HardSwish 是 MobileNetV3 等轻量级网络中广泛使用的激活函数，相比标准 Swish（`x * sigmoid(x)`）计算开销更低，适合移动端和推理场景。
- **基线对齐**:
  - [x] 框架 API(PyTorch, 版本: 2.x, `torch.nn.functional.hardswish`)
  - [ ] 论文公式
  - [ ] 用户给定公式

**PyTorch 参考行为**:

PyTorch 的 `torch.nn.functional.hardswish(input)` 定义如下：

```
HardSwish(x) = x * ReLU6(x + 3) / 6
```

等价分段表达式：

```
HardSwish(x) = 0,              if x <= -3
               x,              if x >= 3
               x * (x + 3) / 6, otherwise
```

用户给定的公式 `y = x * max(0, min(x + 3, 6)) / 6` 与 PyTorch 定义完全等价。

## 2. 运行环境

- **服务器型号**: Atlas A2 训练/推理系列（Atlas 800 训练服务器）
- **芯片号**: Ascend910B（实际设备型号 910B3）
- **编译宏架构**: DAV_2201（目录标识 arch32）
- **CANN 版本**: 9.0.0
- **ASCEND_HOME_PATH**: `/home/developer/Ascend/cann-9.0.0`

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | [x] |
| torch_npu 单算子 | [ ] |
| torch.compile 入图 | [ ] |
| GE 图模式-静态 shape | [ ] |
| GE 图模式-动态 shape | [ ] |

> 注: 本算子仅支持 ACLNN 直接调用，手写 ACLNN 接口（不使用 ATVOSS 框架自动生成）。

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: HardSwish
- **数学公式**: `y = x * max(0, min(x + 3, 6)) / 6`
- **等价表达**: `y = x * clamp(x + 3, 0, 6) / 6`，即 `y = x * ReLU6(x + 3) / 6`
- **分段表达**:
  - `y = 0`，当 `x <= -3`
  - `y = x`，当 `x >= 3`
  - `y = x * (x + 3) / 6`，当 `-3 < x < 3`
- **算子类别**: 逐元素（Elementwise）单目运算
- **仓规划**: 自定义算子

### 4.2 输入输出规格

#### 输入

| 参数名 | 描述 | Shape | dtype | 备注 |
|-------|------|-------|-------|------|
| x | 输入张量 | 任意 shape（最大维度 8） | fp16 / fp32 / bf16 | 支持非连续张量 |

#### 输出

| 参数名 | 描述 | Shape | dtype | 备注 |
|-------|------|-------|-------|------|
| y | 输出张量 | 与输入 x 相同 | 与输入 x 相同 | - |

### 4.3 数据类型支持

- [x] fp16 (float16)
- [x] fp32 (float32)
- [x] bfloat16 (bf16)
- [ ] int8

### 4.4 精度要求

| 数据类型 | 精度标准 | 说明 |
|---------|---------|------|
| fp16 | 双千分之一 | 相对误差 < 0.001 的元素占比 > 99.9% |
| fp32 | 双万分之一 | 相对误差 < 0.0001 的元素占比 > 99.99% |
| bf16 | 双千分之一 | 与 fp16 相同精度标准 |

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnHardSwishGetWorkspaceSize(
    const aclTensor* self,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段：执行计算
aclnnStatus aclnnHardSwish(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.2 参数说明

**GetWorkspaceSize 参数**:

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| self | const aclTensor* | 输入 | 输入张量，支持 fp16/fp32/bf16 |
| out | aclTensor* | 输出 | 输出张量，dtype 与 self 相同，shape 与 self 相同 |
| workspaceSize | uint64_t* | 输出 | 返回所需的 workspace 大小（字节） |
| executor | aclOpExecutor** | 输出 | 返回算子执行器 |

**Execute 参数**:

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| workspace | void* | 输入 | workspace 内存，大小由 GetWorkspaceSize 返回 |
| workspaceSize | uint64_t | 输入 | workspace 大小 |
| executor | aclOpExecutor* | 输入 | 算子执行器 |
| stream | aclrtStream | 输入 | AscendCL 计算流 |

### 5.3 约束与限制

**类型约束**:
- self 支持 fp16、fp32、bf16
- out 的 dtype 必须与 self 的 dtype 相同（单目运算，无类型推导）

**Shape 约束**:
- self 最大维度为 8
- out 的 shape 必须与 self 的 shape 完全相同
- 不涉及广播（单输入单输出算子）

**边界情况处理**:
- 空张量（元素数为 0）：直接返回，workspaceSize 设为 0
- 非连续张量：内部做 Contiguous 转换后计算
- 标量输入（0-D tensor）：正常计算

**返回值**:
- `ACLNN_SUCCESS`：执行成功
- `ACLNN_ERR_PARAM_NULLPTR`：输入参数为空指针
- `ACLNN_ERR_PARAM_INVALID`：参数无效（dtype 不支持、shape 不匹配等）

## 6. 图模式 IR 定义

不适用。本算子仅支持 ACLNN 调用方式，不涉及图模式。

## 7. 性能要求

用户未提出明确的性能指标要求。作为逐元素算子，以带宽受限（Memory Bound）为主要特征，参考以下通用目标：

- **带宽利用率**: 尽量接近理论带宽（HBM 带宽利用率 > 60%）
- **性能基线**: 对标 PyTorch `torch.nn.functional.hardswish` 的 NPU 实现

> 注: 性能要求为参考值，非强制验收标准。

## 8. 约束与要求

### 8.1 计算约束

- HardSwish 计算涉及乘法和除法，需注意 fp16 中间结果溢出问题：
  - `x + 3` 在 fp16 下当 `x` 接近 fp16 最大值（65504）时可能溢出
  - `x * (x + 3)` 乘法中间结果可能溢出
  - 对于 fp16，建议使用 clamp 方式（先 clamp 再乘）降低溢出风险，即先计算 `clamp(x + 3, 0, 6)`，再与 `x` 相乘，最后除以 6
- fp32 和 bf16 场景中间结果溢出风险较低

### 8.2 资源约束

- **内存对齐**: 32 字节对齐
- **AI Core 数量**: 使用 `GetBlockDim()` 动态获取，不硬编码核数
- **UB 容量**: Ascend910B UB 大小为 192KB，Kernel 实现需在此范围内规划 buffer

### 8.3 确定性计算

不适用。HardSwish 是逐元素算子，不涉及 Reduce 操作或矩阵运算，天然具有确定性。

### 8.4 特殊约束

- **ACLNN 手写**: 不使用 ATVOSS 框架自动生成 ACLNN 接口，需手动编写 `aclnn_hard_swish.h` 和 `aclnn_hard_swish.cpp`
- **框架要求**: 用户明确要求手写 ACLNN，需完整实现两段式接口（GetWorkspaceSize + Execute）

## 9. 可行性评估

### 9.1 技术可行性

| 评估项 | 结论 | 说明 |
|-------|------|------|
| 数学公式实现 | 可行 | 涉及加法、clamp、乘法、除法，均为 Ascend C 基础向量运算 |
| 目标芯片支持 | 可行 | Ascend910B (DAV_2201/arch32) 为主流训练芯片，工具链成熟 |
| 数据类型支持 | 可行 | fp32/fp16/bf16 均为 Ascend910B 标准支持类型 |
| ACLNN 手写 | 可行 | 遵循标准两段式接口范式，参考 ACLNN 编程模板即可 |
| 精度达标 | 可行 | 逐元素运算精度容易控制，fp16 需注意中间结果溢出 |

### 9.2 难度评估

| 项目 | 评估 |
|-----|------|
| 算子级别 | Level 1 - 单输入单输出，逐元素运算 |
| 预计开发周期 | 1-2 天 |
| 主要挑战 | fp16 中间结果溢出处理、ACLNN 手写接口 |

### 9.3 关键 API 依赖

| API | 用途 | 芯片支持 |
|-----|------|---------|
| `DataCopy` | GM <-> UB 数据搬运 | 全平台 |
| `Adds` | 标量加法 (`x + 3`) | 全平台 |
| `Mins` / `Maxs` | 标量 min/max (clamp) | 全平台 |
| `Mul` | 向量乘法 (`x * clamp_result`) | 全平台 |
| `Muls` | 标量乘法 (`result * (1/6)`) | 全平台 |

> 以上 API 均为 Ascend C 基础向量运算接口，在 Ascend910B (DAV_2201) 上全面支持。
