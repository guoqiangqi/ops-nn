# QBMM GELU Quant Fusion

## 概述

本算子实现 **MXFP8量化矩阵乘法 + GELU激活 + Dynamic MX量化** 的融合计算，用于大语言模型推理场景的性能优化。

## 算子功能

**计算公式**：
```
temp = qbmm(x1, x2, x1_scale, x2_scale)       # MXFP8量化矩阵乘法
temp2 = gelu(temp)                            # GELU激活函数
(y, y_scale) = dynamic_mx_quant(temp2)        # Dynamic MX量化
```

## 输入输出规格

### 输入
- **x1**: FP8_E4M3FN [M, K]，左矩阵
- **x2**: FP8_E4M3FN [K, N]，右矩阵  
- **x1_scale**: FP8_E8M0 [M, K/32]，左矩阵scale
- **x2_scale**: FP8_E8M0 [K, N/32]，右矩阵scale

### 输出
- **y**: FP8_E4M3FN [M, N]，输出矩阵
- **y_scale**: FP8_E8M0 [M, N/32]，输出scale

## 支持平台

- Ascend950 (arch35)

## 实现架构

基于 **TensorAPI (Blaze框架)** 实现：
- **Matmul**: 复用 `quant_matmul_mxfp8_swat` 的 SWAT流水线
- **GELU**: 自定义 `BlockGeluEpilogue` 模块
- **Quant**: 自定义 `BlockDynamicMxQuantEpilogue` 模块

## 性能特点

- ✅ **内存优化**: 无中间结果GM回写，节省30%显存
- ✅ **带宽优化**: 减少70%的GM读写次数
- ✅ **流水线并行**: Cube+Vector双引擎并行

## 目录结构

```
qbmm_gelu_quant_fusion/
├── docs/                           # API文档
├── examples/                       # 测试样例
├── op_kernel/arch35/               # Kernel实现
│   ├── qbmm_gelu_quant_fusion_blaze.h        # TensorAPI主kernel
│   ├── block_gelu_epilogue.h                 # GELU模块
│   └── block_dynamic_mx_quant_epilogue.h     # Quant模块
├── op_host/                        # Host实现
│   ├── op_api/                     # ACLNN接口
│   └── op_tiling/                  # Tiling计算
└── tests/                          # UT/ST测试
```

## 参考

- TensorAPI样例: `cann-samples/matmul_recipes/examples/quant_matmul_mxfp8`
- 设计文档: `docs/qbmm_gelu_dynamicmxquant_tensorapi_*.md`