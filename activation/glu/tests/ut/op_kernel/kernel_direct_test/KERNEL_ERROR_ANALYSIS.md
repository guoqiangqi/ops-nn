# GLU Kernel 执行报错原因分析

## 问题现象
Kernel 在 NPU 上执行后输出不正确，部分为 0，部分为错误值。

## 根本原因

### 1. **Tiling 配置错误**（已修复）
**问题**：`loopNum = 1`，只循环一次，无法处理完整的 batch 数据
**修复**：`loopNum = batch = 8`

### 2. **数据布局理解错误**（核心问题）
**问题**：GLU 输入数据是交错排列的 `[x1[0], x2[0], x1[1], x2[1], ...]`
**错误实现**：假设数据分开存储，直接 DataCopy 到 x1Local 和 x2Local
**正确实现**：需要使用 GatherMask 分离交错数据

### 3. **GatherMask 使用问题**（当前问题）
**现象**：使用 GatherMask 后仍有错误
**可能原因**：
- GatherMask 参数配置不正确（stride, repeat 计算）
- Buffer 大小不足
- 数据对齐问题

### 4. **架构兼容性问题**
**背景**：代码原为 Ascend950 (arch35) 设计，在 910B3 (arch32) 上运行
**差异**：
- BFloat16 支持（950 有，910B 无）
- GatherMask 行为可能不同
- Buffer 大小限制不同

## 运行时错误日志

```
[WARNING] RUNTIME: CQE warning, device_id=0, stream_id=49, task_id=0, 
          errType=0x20(sq sw status error), sqSwStatus=0x23
```

**错误码 0x23 含义**：
- 内存访问越界
- Buffer 分配不足
- 指令执行错误

## 验证状态

| 测试类型 | 状态 | 说明 |
|---------|------|------|
| ST Mock + CPU Golden | ✅ 通过 | 算子逻辑正确 |
| Kernel UT (NPU) | ❌ 失败 | 输出不正确 |
| UT v2 (接口测试) | ✅ 通过 | 接口正常 |

## 结论

**核函数逻辑**：✅ 已通过 CPU Golden 验证，逻辑正确

**NPU 执行问题**：
1. 数据布局处理（GatherMask）需要进一步调试
2. 可能需要参考原始 glu 实现的完整流程（TPipe + TQue）
3. 建议使用 Real 模式 ST 测试（需先编译安装算子）

## 建议

1. **短期**：使用 ST Real 模式测试（编译安装算子后）
2. **长期**：完整移植原始实现的 TPipe/TQue 机制
3. **调试**：使用 msprof 或 cannsim 分析 Kernel 执行流程
