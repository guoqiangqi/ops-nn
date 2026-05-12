# Tiling 概念

## 为什么需要 Tiling

AI Core 内部存储（Local Memory）无法容纳算子的全部输入/输出数据。数据必须**分块处理**。

## Tiling 相关概念

| 概念 | 说明 |
|------|------|
| **Tiling 策略** | 数据分割算法 |
| **Tiling 实现（TilingFunc）** | 在 Host CPU 上计算 tiling 参数（AI Core 的 Scalar 单元标量计算能力弱） |
| **TilingData** | 从 Host 传递到 Device 的 tiling 参数结构体 |
| **TilingKey** | 区分不同 tiling 场景的编译二进制版本 |

## 数据划分层次

1. **多核划分**：将总数据按核数均匀分配（`totalLength / GetBlockNum()`）
2. **核内 Tiling**：每个核内部再划分多个 tile 分步处理（`perCoreLength / tileNum`）
3. **Double Buffer**：每个 tile 进一步拆分以支持双缓冲（`tileLength = tileSize / BUFFER_NUM`）

## 数据流

```
Host 端 Tiling 计算 → TilingData 结构体 → 传递到 Device
→ Device kernel 解析 TilingData → 控制 CopyIn/Compute/CopyOut 流程
```

## 高级：Tiling 下沉

将 Tiling 计算从 Host CPU 迁移到 Device 端 AI CPU，使所有计算保持在 Device 上。
