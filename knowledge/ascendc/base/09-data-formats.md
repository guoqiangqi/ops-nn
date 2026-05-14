# 数据排布格式

## 通用格式

| 格式 | 说明 |
|------|------|
| **ND** | 通用 N 维张量（默认） |
| **NCHW** | [Batch, Channels, Height, Width]，通道在空间维度前 |
| **NHWC** | [Batch, Height, Width, Channels]，通道在最后 |
| **ROW_MAJOR** | 行方向元素连续存储（ND 的默认方式） |
| **COLUMN_MAJOR** | 列方向元素连续存储 |

## 矩阵乘专用格式

为保证 Cube 单元高效计算（使用 16x16 分形矩阵）：

| 格式 | 用途 | 分形形状 | 关键属性 |
|------|------|---------|---------|
| **NZ（FRACTAL_NZ）** | L0C 结果、L1 输入 | M0xN0 | 列主序分形，内部行主序 |
| **ZZ（FRACTAL_ZZ）** | L0A 左矩阵 | M0xK0 | 行主序分形，内部行主序 |
| **ZN（FRACTAL_ZN）** | L0B 右矩阵 | K0xN0 | 行主序分形，内部列主序 |

NZ 变换流程：`pad → reshape → transpose`，将数据重新排序以匹配 Cube 的 16x16 乘法模式。

## 卷积专用格式

| 格式 | 说明 |
|------|------|
| **NC1HWC0** | 5D 格式，C0 = Cube 单元大小，C1 = ceil(C/C0) |
| **FRACTAL_Z** | 卷积权重格式（4D: C1HW, N1, N0, C0） |
| **FRACTAL_Z_3D** | 3D 卷积权重格式 |
| **NDC1HWC0** | 3D 卷积 5D 格式 |

## Matmul 高阶 API 格式

| 格式 | 用途 |
|------|------|
| **BSH/SBH** | Batch-Sequence-Head（Attention） |
| **BMNK** | Batch-M-N-K（通用 Matmul） |
| **ND_ALIGN** | ND 格式，N 方向 32 字节对齐 |
| **VECTOR** | GEMV（矩阵向量乘） |
