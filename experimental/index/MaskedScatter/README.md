# MaskedScatter

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- **算子功能**：根据布尔掩码（mask）将输入张量的元素散布到输出张量的对应位置。当 mask 中的元素为 True 时，将输入张量中的对应元素复制到输出张量的对应位置；当 mask 为 False 时，输出张量的对应位置保持原值不变。

- **计算公式**：
  给定输入张量 $input$、布尔掩码张量 $mask$ 和输出张量 $output$，对于每个索引位置 $i$：
  
  $$
  output[i] = \begin{cases} input[i] & \text{if } mask[i] = \text{True} \\ output[i] & \text{if } mask[i] = \text{False} \end{cases}
  $$

- **示例**：
  假设输入张量 $input = [1, 2, 3, 4]$，掩码张量 $mask = [\text{True}, \text{False}, \text{True}, \text{False}]$，原始输出 $output = [10, 20, 30, 40]$
  
  那么执行 MaskedScatter 后，输出 $output = [1, 20, 3, 40]$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1250px">
  <colgroup>
    <col style="width: 60px">
    <col style="width: 80px">
    <col style="width: 200px">
    <col style="width: 200px">
    <col style="width: 60px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>input</td>
      <td>输入</td>
      <td>提供要散布的数据张量</td>
      <td>INT32、INT64、FLOAT、FLOAT16、BFLOAT16、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mask</td>
      <td>输入</td>
      <td>布尔掩码张量，指示哪些位置需要更新</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>散布后的输出张量</td>
      <td>与 input 相同</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- input、mask、output 三个张量的形状必须完全相同
- mask 张量必须为布尔类型
- 不支持广播操作
- 支持 1-8 维张量

## 实现方案

### 核函数设计
- 使用 Ascend C 编程语言实现
- 基于 AIV（AI Vector Core）进行向量计算
- 支持向量化操作和多核并行

### Tiling 策略
- 动态 Tiling：根据数据规模自动选择最优 Block Size
- 小数据量（< 1024）：单 Block 处理
- 中等数据量（1024-65536）：多 Block 并行
- 大数据量（> 65536）：多核并行 + 向量化

### 性能优化
- 向量化指令批量处理
- 连续内存访问模式
- 双缓冲技术隐藏搬运延迟
- 多核并行计算

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | <a href="./examples/test_aclnn_masked_scatter.cpp">test_aclnn_masked_scatter.cpp</a> | 通过 aclnn 接口方式调用 MaskedScatter 算子 |

## 精度与性能

### 精度标准
| 数据类型 | 允许误差 |
|----------|----------|
| FLOAT/FLOAT16/BFLOAT16 | 相对误差 ≤ 1e-5 |
| DOUBLE | 相对误差 ≤ 1e-8 |
| INT32/INT64 | 完全一致（0误差） |

### 性能指标
| 数据规模 | Shape | 元素数量 | 预期性能 |
|----------|-------|----------|----------|
| 小 | [16, 16] | 256 | < 10us |
| 中 | [256, 256] | 65536 | < 50us |
| 大 | [1024, 1024] | 1048576 | < 200us |

性能达到原 TBE 算子的 95% 以上。

## 版本信息

| 项目 | 版本 |
|------|------|
| 算子版本 | v1.0 |
| CANN版本 | 8.0+ |
| 目标硬件 | Atlas A2 训练系列产品 |
