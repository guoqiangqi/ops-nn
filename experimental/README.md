# Experimental Operators

本目录包含处于实验阶段的自定义算子，用于 CANN (Compute Architecture for Neural Networks) 平台。

## 目录结构

```
experimental/
├── README.md                    # 本文件
├── activation/                  # 激活函数类算子
├── control/                    # 控制流类算子
├── conv/                       # 卷积类算子
├── foreach/                    # 循环类算子
├── index/                      # 索引类算子
│   ├── gather_elements_v3/     # GatherElements V3 算子
│   └── masked_scatter/         # MaskedScatter 算子
├── loss/                       # 损失函数类算子
├── matmul/                     # 矩阵乘法类算子
├── norm/                       # 归一化类算子
├── optim/                      # 优化器类算子
├── pooling/                    # 池化类算子
├── quant/                      # 量化类算子
├── rnn/                        # 循环神经网络类算子
└── vfusion/                    # 算子融合类
```

## 算子列表

| 算子名称 | 功能描述 | 状态 |
|---------|---------|------|
| gather_elements_v3 | 对输入张量指定维度进行数据聚集 | ✅ 已完成 |
| masked_scatter | 根据 mask 将 updates 填充到输出张量 | ✅ 已完成 |

## 环境要求

- CANN 8.5.0
- Ascend 910B (ascend910b)
- CMake >= 3.16

## 编译方法

experimental 模块需要使用 `-DENABLE_EXPERIMENTAL=ON` 开启：

```bash
mkdir build && cd build
cmake .. -DENABLE_EXPERIMENTAL=ON -DASCEND_COMPUTE_UNIT=ascend910b
make
```

## 许可证

Apache License 2.0
