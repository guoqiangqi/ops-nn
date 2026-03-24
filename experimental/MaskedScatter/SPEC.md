# MaskedScatter 算子 - 技术规格文档

## 1. 算子概述

### 1.1 算子功能
MaskedScatter 算子根据布尔掩码（mask）将输入数据（input）散布到输出（output）的对应位置。

### 1.2 算法原理
```
对于 mask 中每个为 True 的位置，按顺序从 input 中取值填充到 output
对于 mask 中为 False 的位置，填充 fill_value（默认为 0）

示例：
input = [1, 2, 3, 4, 5]
mask  = [True, False, True, False, True]
output = [1, 0, 2, 0, 3]
```

## 2. 接口定义

### 2.1 算子原型
```python
output = MaskedScatter(input, mask, fill_value=0)
```

### 2.2 输入参数
| 参数 | 类型 | 必选 | 形状 | 说明 |
|------|------|------|------|------|
| input | Tensor | 是 | (N,) | 待散布的数据 |
| mask | Tensor | 是 | (M,) | 布尔掩码 |

### 2.3 输出参数
| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| output | Tensor | (M,) | 散布结果 |

### 2.4 属性参数
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| fill_value | scalar | 0 | mask 为 False 时的填充值 |

## 3. 数据类型支持

### 3.1 支持的数据类型
- **输入/输出**: int64, int32, float32, float64, double
- **掩码**: bool

### 3.2 类型转换规则
- 输出类型与 input 类型保持一致
- mask 自动转换为 bool 类型

## 4. 约束条件

### 4.1 形状约束
- input 必须为一维张量
- mask 必须为一维张量
- output 形状与 mask 相同
- input 长度 N >= 1

### 4.2 数值约束
- input 长度必须 >= mask 中 True 的数量（否则多余位置填充 fill_value）

### 4.3 设备约束
- 仅支持 Ascend CANN 平台
- 需要 TBE 编译环境

## 5. 实现方案

### 5.1 核函数设计

#### 5.1.1 V1 版本 - 基础实现
- 适用于小数据量（< 4K 元素）
- 简单循环实现，兼容性好

#### 5.1.2 V2 版本 - 向量化优化
- 适用于中等数据量（4K - 32K 元素）
- 使用向量化加载/存储 (8-element vector)
- 减少内存访问次数

#### 5.1.3 V3/V4 版本 - 多核并行
- 适用于大数据量（> 32K 元素）
- 多核并行处理
- 使用两阶段算法精确计算全局索引

### 5.2 Tiling 策略
根据数据量动态选择：
| 数据量 | Block Size | Tile Size | 核函数版本 |
|--------|------------|-----------|-----------|
| <= 512 | 32 | 64 | V1 |
| <= 4K | 64 | 128 | V2 |
| <= 32K | 128 | 256 | V2 |
| <= 256K | 256 | 512 | V3 |
| > 256K | 512 | 1024 | V4 |

### 5.3 内存优化
- 使用 GM（Global Memory）直接访问
- 向量化操作减少访存开销
- 避免不必要的中间变量

## 6. 性能指标

### 6.1 性能目标
| 数据量 | 性能要求 |
|--------|----------|
| 1K | < 10 μs |
| 10K | < 30 μs |
| 100K | < 200 μs |
| 1M | < 2 ms |

### 6.2 性能优化方向
1. 向量化访存
2. 多核并行
3. 内存预取
4. 减少分支预测

## 7. 错误处理

### 7.1 异常情况
| 错误码 | 错误描述 |
|--------|----------|
| E001 | input 为空 |
| E002 | mask 为空 |
| E003 | input 数据类型不支持 |
| E004 | mask 数据类型错误 |

### 7.2 边界条件
- input 长度 < mask True 数量：多余位置填充 fill_value
- mask 全为 False：输出全为 fill_value
- mask 全为 True：按顺序填充，超出部分填充 fill_value

## 8. 测试用例

### 8.1 功能测试
- 基本功能测试
- 全 True/全 False mask
- input 长度变化
- 数据类型变化

### 8.2 边界测试
- 空输入
- 单元素
- 大数据量
- 极端比例（1:1000）

### 8.3 性能测试
- 不同数据量性能测试
- 多核扩展性测试

## 9. 参考资料

### 9.1 CANN 文档
- [Ascend C 算子开发文档](https://gitcode.com/cann/ops-nn)
- [TBE 算子开发指南](https://gitcode.com/cann/ops-nn/tree/master/experimental)

### 9.2 路径参考
- TBE 实现路径: `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`
- 算子原型路径: `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`
