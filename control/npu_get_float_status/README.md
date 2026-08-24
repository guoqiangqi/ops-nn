# NPUGetFloatStatus

## 功能描述

NPUGetFloatStatus 算子用于读取 NPU 硬件浮点溢出状态寄存器。

- 输入 `addr`（float32, ND, shape [8]）：接收溢出标志写回的 tensor（side effect）
- 输出 `data`（float32, ND, shape [8]）：固定全零，不承载状态信息

### 实现说明

在 ascend950 上为空壳实现（950 不支持 `get_overflow_status` 接口）：
- `overflowStatus` 固定为 0，表示无溢出
- 不修改输入 tensor
- 输出固定全零

## 产品支持

| 产品 | 支持情况 |
|------|---------|
| Ascend 910B | × |
| Ascend 950PR/Ascend 950DT | ✓ |

## 数据类型支持

| 输入 | 输出 |
|------|------|
| float32 | float32 |

## 算子原型

```
REG_OP(NPUGetFloatStatus)
    .INPUT(addr, TensorType({DT_FLOAT}))
    .OUTPUT(data, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(NPUGetFloatStatus)
```

## 框架兼容

兼容 TensorFlow 算子 NPUGetFloatStatus。
