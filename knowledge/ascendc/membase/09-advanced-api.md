# 高阶 API（Advanced API）

高阶 API 建立在基础 API（Membase）之上，提供预封装的、优化的常用算法实现。

## Matmul API

使用相同的 TPipe/TQue 基础设施，但抽象了矩阵乘法的复杂数据流。提供简化的接口：

```cpp
// 1. 设置输入
matmulObj.SetTensorA(gm_a);
matmulObj.SetTensorB(gm_b);
matmulObj.SetBias(gm_bias);

// 2. 迭代计算（内部执行 CopyIn + Compute + CopyOut 循环）
matmulObj.Iterate();

// 3. 获取输出（在 Iterate 循环内部调用）
matmulObj.GetTensorC(gm_c);

// 4. 清理
matmulObj.End();
```

Matmul 高阶 API 头文件：
- `#include "kernel_api.h"` — Kernel 端 API
- `#include "tiling_api.h"` — Host 端 Tiling 辅助

## 其他高阶 API

### 激活函数
Sigmoid、Softmax、GeLU、SiLU、Swish、ReGLU、SwiGLU、GeGLU

### 归一化
LayerNorm、RMSNorm、DeepNorm、BatchNorm、GroupNorm

### 数学函数
Sin、Cos、Tanh、Exp、Log、Power、Erf、Erfc、Floor、Ceil、Round、Fmod、Hypot、Atan、Asin、Acos

### 归约
Sum、Mean、ReduceXorSum

### 量化
AscendQuant、AscendDequant、AscendAntiquant

### 排序/TopK
Sort、TopK

### 其他
Dropout、Pad、Broadcast、Transpose、ArithProgression

## 融合算子

Matmul 高阶 API 支持与向量操作融合：

```
Cube 产生中间结果（CO2）
  → Vector 通过队列接收 Cube 输出（CO2 → VECIN）
    → Vector 执行激活/计算
      → Vector 输出到 GM 或回传 Cube（VECOUT → A1/B1）
```
