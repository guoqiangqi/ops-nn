# MaskedScatter 算子设计方案

## 一、需求背景

### 1.1 需求来源

MaskedScatter 算子是一个常见的数据操作算子，用于根据布尔掩码将输入张量的元素散布到输出张量的对应位置。该算子在深度学习框架中广泛应用于条件赋值、数据筛选等场景。

### 1.2 背景介绍

MaskedScatter 算子实现优化：基于 MaskedScatter 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化实现。

### 1.3 算子现状分析

#### 1.3.1 TBE 版本支持能力

通过对 MaskedScatter 算子 TBE 版本的功能分析，当前支持的能力如下：

- **支持的数据类型**：
  - input：int32、int64、float32、float64
  - mask：bool
  - output：与 input 相同

- **支持的数据格式**：ND（任意维度）

- **支持的张量维度**：1-8 维

#### 1.3.2 算子计算流程

MaskedScatter 算子的计算流程如下：

```
输入：input, mask, output
对于每个索引位置 i：
  if mask[i] == True:
    output[i] = input[i]
  else:
    output[i] 保持不变
输出：output
```

#### 1.3.3 TBE 版本实现路径

- 算子实现路径：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`
- 算子原型路径：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`
- 算子配置路径：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/`

---

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

- 适配 ACLNN 接口调用
- 适配图模式调用

---

## 三、需求模块设计

### 3.1 算子原型

| 参数名 | 类别 | 数据类型 | 数据格式 | Shape | 说明 |
|--------|------|----------|----------|-------|------|
| input | 输入 | int32/int64/float32/float64 | ND | 任意 | 输入张量，提供要散布的数据 |
| mask | 输入 | bool | ND | 任意 | 布尔掩码，指示哪些位置需要更新 |
| output | 输出 | 与 input 相同 | ND | 任意 | 散布后的输出张量 |

### 3.2 相关约束

- input、mask、output 三个张量的形状必须完全相同
- mask 张量必须为布尔类型
- 不支持广播操作
- 支持的硬件：Atlas A2 训练系列产品、Atlas 800I A2 推理产品
- 支持的数据类型：int32、int64、float32、float64

---

## 四、需求详细设计

### 4.1 使能方式

| 框架 | 是否支持 |
|------|:--------:|
| TensorFlow 训练/推理 | - |
| PyTorch 训练/推理 | - |
| ATC 推理 | - |
| ACLNN 直调 | ✓ |
| OPAT 调优 | - |
| SGAT 子图切分 | - |

### 4.2 需求总体设计

#### 4.2.1 Host 侧设计

**Tiling 策略：**

1. **数据规模分析**：
   - 获取 input、mask、output 的总元素数
   - 根据元素数量确定最优的 Block Size

2. **任务均分**：
   - 根据输入长度和块大小动态调整核心数量
   - 确保每个核心处理的数据块数均匀

3. **内存优化策略**：
   - 充分使用 UB 空间
   - 根据 UB 大小计算单核内切分的大小
   - 考虑 double buffer 的使用

4. **Tiling 参数计算**：
   - 计算每个 Tile 块的数据数量
   - 计算每个 core 需要处理的数据块数量
   - 计算最后一个 block 的剩余数据量

**Tiling Key 规划策略：**

- 根据数据规模选择不同的核函数版本
- 小数据量（< 1024）：tilingkey = 0（单 Block 处理）
- 中等数据量（1024-65536）：tilingkey = 1（多 Block 并行）
- 大数据量（> 65536）：tilingkey = 2（多核并行 + 向量化）

#### 4.2.2 Kernel 侧设计

**核函数设计流程：**

1. **Init 阶段**：
   - 初始化核函数参数
   - 获取 Tiling 信息

2. **Process 阶段**：
   - **CopyIn**：将 input、mask、output 数据从 Global Memory 搬入 UB
   - **Compute**：执行 MaskedScatter 计算
   - **CopyOut**：将结果从 UB 搬出到 Global Memory

**计算实现：**

- 使用 Ascend C 的向量指令进行批量处理
- 利用 `Duplicate`、`Select` 等向量操作
- 支持多核并行计算

**支持的数据类型处理：**

- int32、int64、float32、float64 直接计算
- 根据硬件能力选择最优的计算方式

---

## 五、支持硬件

| 芯片版本 | 是否支持 |
|----------|:--------:|
| Atlas A2 训练系列产品 | ✓ |
| Atlas 800I A2 推理产品 | ✓ |
| A200I A2 Box 异构组件 | ✓ |

---

## 六、算子约束

- 不支持广播操作
- input、mask、output 形状必须完全相同
- mask 必须为布尔类型

---

## 七、特性交叉分析

### 7.1 可维可测分析

- 提供完整的单元测试用例
- 支持多种数据类型和 shape 的测试
- 提供性能测试工具

### 7.2 精度标准

| 数据类型 | 精度标准 |
|----------|----------|
| int32/int64 | 完全一致（0 误差） |
| float32 | 相对误差 ≤ 1e-5 |
| float64 | 相对误差 ≤ 1e-8 |

### 7.3 性能标准

| 数据规模 | 性能要求 |
|----------|----------|
| 小（< 1K） | 不低于 TBE 版本 95% |
| 中（1K-64K） | 不低于 TBE 版本 95% |
| 大（> 64K） | 不低于 TBE 版本 95% |

### 7.4 验收标准

| 标准项 | 要求 | 说明 |
|--------|------|------|
| 功能标准 | 与 TBE 版本完全一致 | 支持所有数据类型和 shape |
| 精度标准 | 满足上述精度要求 | 通过 AscendOpTest 验证 |
| 性能标准 | 不低于 TBE 版本 95% | 多场景性能测试 |
| 测试标准 | 覆盖所有功能场景 | 包括边界情况 |

### 7.5 兼容性分析

新算子，不涉及兼容性分析。

---

## 八、版本信息

| 项目 | 版本 |
|------|------|
| 算子版本 | v1.0 |
| CANN 版本 | 8.0+ |
| 目标硬件 | Atlas A2 训练系列产品 |
| 开发语言 | Ascend C |

---

## 九、参考资源

- Ascend C 算子开发文档
- TBE 算子开发文档
- MaskedScatter TBE 参考实现
- Atlas A2 训练系列产品规格
