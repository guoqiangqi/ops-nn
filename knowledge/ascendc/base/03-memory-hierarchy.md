# 内存层级

## 内存层次结构

| 内存 | 作用范围 | 物理位置 | 访问特点 |
|------|---------|---------|---------|
| **Global Memory (GM)** | 所有核（Grid） | Device (HBM) | 大容量、高延迟，通过 DMA 访问 |
| **L2 Cache** | 共享缓存 | Device | 减少 GM 访问延迟 |
| **L1 Buffer** | 每个 Cube Core | AI Core (Cube) | 缓存矩阵输入数据（A1, B1, C1 逻辑位置） |
| **L0A Buffer** | 每个 Cube Core | AI Core (Cube) | Cube 左矩阵操作数（A2 位置） |
| **L0B Buffer** | 每个 Cube Core | AI Core (Cube) | Cube 右矩阵操作数（B2 位置） |
| **L0C Buffer** | 每个 Cube Core | AI Core (Cube) | Cube 矩阵结果（CO1 位置） |
| **Unified Buffer (UB)** | 每个 Vector Core | AI Core (Vector) | 向量计算，共 256KB，划分为 VECIN/VECOUT/VECCALC |
| **Fixpipe Buffer** | 每个 AI Core | AI Core | 结果写出时的量化参数 |
| **Registers** | 每个线程（SIMT）/ 私有 | Vector Core | 最快，编译器管理 |

## 逻辑位置（TPosition）

逻辑位置是对物理内存的抽象：

| TPosition | 用途 |
|-----------|------|
| `VECIN` | 向量计算输入数据 |
| `VECCALC` | 向量计算临时/暂存数据 |
| `VECOUT` | 向量计算输出数据 |
| `A1`, `B1`, `C1` | 矩阵计算在 L1 Buffer 中的输入 |
| `A2`, `B2`, `CO1`, `CO2` | 矩阵计算在 L0A/L0B/L0C Buffer 中 |
| `TSCM` | 用户管理的 L1 Buffer 空间 |

## SIMT 下的 UB 划分

在 SIMT 模式下，UB 被划分为：
- 静态内存（Static memory）
- 动态内存（Dynamic memory）
- 保留区（Reserved，8KB）
- 数据缓存（Data Cache，最小 32KB，最大 128KB）

UB 总大小 = 256KB，因此 DataCache = 256KB - static - dynamic - 8KB。
