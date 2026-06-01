# 向量计算 API

所有向量计算操作 `LocalTensor<T>`。API 分多级，Level 0 提供完全控制（mask、repeatTime、stride），Level 2 简化为基于 count 的操作。

## 二元操作（Binary）

| 操作 | 公式 | 示例 |
|------|------|------|
| `Add` | dst = src0 + src1 | `Add(dst, src0, src1, count)` |
| `Sub` | dst = src0 - src1 | `Sub(dst, src0, src1, count)` |
| `Mul` | dst = src0 * src1 | `Mul(dst, src0, src1, count)` |
| `Div` | dst = src0 / src1 | `Div(dst, src0, src1, count)` |
| `Max` | dst = max(src0, src1) | `Max(dst, src0, src1, count)` |
| `Min` | dst = min(src0, src1) | `Min(dst, src0, src1, count)` |
| `And` | dst = src0 & src1 | `And(dst, src0, src1, count)` |
| `Or` | dst = src0 \| src1 | `Or(dst, src0, src1, count)` |

## 融合操作（Fused）

单条指令执行复合运算：

| 操作 | 公式 |
|------|------|
| `MulAddDst` | dst = src0 * src1 + dst |
| `FusedMulAdd` | dst = src0 * dst + src1 |
| `AddRelu` | dst = ReLU(src0 + src1) |
| `MulAddRelu` | dst = ReLU(src0 * dst + src1) |
| `SubRelu` | dst = ReLU(src0 - src1) |
| `Prelu` | PReLU 激活 |
| `AbsSub` | dst = abs(src0 - src1) |
| `ExpSub` | dst = exp(src0 - src1) |

## 一元操作（Unary）

| 操作 | 公式 |
|------|------|
| `Relu` | dst = max(0, src) |
| `Exp` | dst = exp(src) |
| `Ln` | dst = ln(src) |
| `Abs` | dst = abs(src) |
| `Reciprocal` | dst = 1/src |
| `Sqrt` | dst = sqrt(src) |
| `Rsqrt` | dst = 1/sqrt(src) |
| `Not` | dst = ~src |
| `Neg` | dst = -src |

## 标量操作

Tensor 与标量的逐元素操作：

- `Adds`、`Subs`、`Muls`、`Divs`、`Maxs`、`Mins`
- `ShiftLeft`、`ShiftRight`：位位移
- `LeakyRelu`：带标量斜率的 Leaky ReLU
- `Ands`、`Ors`：位操作
- `MulsCast`：乘法 + 精度转换

## 三元标量操作

- `Axpy`：dst = src * scalar + dst（融合乘加）

## 比较与选择

- `Compare(dst, src0, src1, CMPMODE, count)`：逐元素比较
- `Compares(dst, src0, scalar, CMPMODE, count)`：与标量比较
- `Select(dst, selMask, src0, src1, SELMODE, count)`：基于掩码的三元选择

## 归约操作

- `ReduceMax`、`ReduceMin`、`ReduceSum`：整张量归约（需要共享临时缓冲区）
- `ReduceDataBlock`、`ReducePairElem`、`ReduceRepeat`：底层归约原语

## 精度转换

- `Cast`：精度转换（如 float→half, int32→float）
- `CastDequant`：从整数类型的反量化
- `AddReluCast`、`SubReluCast`：融合 加法 + ReLU + 类型转换
- `Truncate`：带舍入模式的截断

## 数据移动（Vector 单元内）

- `Gather` / `Gatherb`：按索引从源间接收集
- `Scatter`：按索引向目标间接分散
- `Duplicate`：用标量填充张量或重复首元素
- `Transpose`：UB 内的矩阵转置
- `Interleave` / `DeInterleave`：奇偶元素交错/反交错
- `MulCast`：两矩阵相乘 + 类型转换
- `TransDataTo5HD`：NCHW → NC1HWC0 格式转换

## 同步屏障

在向量计算之间需要插入同步屏障：

```cpp
Add(dst, src0, src1, count);
PipeBarrier<PIPE_V>();  // 确保 Add 完成后再进行后续操作
Mul(dst, dst, src2, count);
```
