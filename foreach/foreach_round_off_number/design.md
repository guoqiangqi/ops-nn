这是一份为您准备的 **ForeachRoundOffNumberV2 算子设计文档**。该文档严格遵循您提供的模板结构，并针对 **DT_INT16** 数据类型的扩展需求进行了详细设计。

---

# ForeachRoundOffNumberV2 算子设计文档

## 1. 需求分析
### 1.1 需求描述
在原有 `aclnnForeachRoundOffNumberV2` 算子基础上进行功能扩展，使其支持 **DT_INT16** 数据类型的输入与输出。算子需要遍历输入的 Tensor 列表（TensorList），对每个 Tensor 的元素执行舍入逻辑（Round Off），并输出到对应的结果 Tensor 列表中。

### 1.2 需求拆解
1.  **类型扩展**：在现有支持的数据类型基础上，新增对 `DT_INT16` 的全流程支持（Host 侧校验、Tiling 策略、Kernel 侧计算）。
2.  **泛化支持**：确保算子能处理不同 Shape、不同数量的 Tensor 列表，支持非连续内存场景（如非对齐的 Tiling 处理）。
3.  **兼容性**：保持原有 `float16`, `float32`, `bfloat16` 等类型的性能与精度不受影响。

---

## 2. 算子分析
### 2.1 数学公式
算子对输入的 Tensor 列表 $X = \{x_1, x_2, ..., x_n\}$ 中的每一个元素执行如下操作：
$$y_i = \text{round\_off}(x_i)$$
其中，$y_i$ 属于输出列表 $Y$。
*注：对于整数类型（如 DT_INT16），舍入操作通常遵循恒等映射或根据 V2 版本的特定量化偏移逻辑进行处理。*

### 2.2 数据类型支持
| 参数 | 数据类型 |
| :--- | :--- |
| **Input TensorList** | float16, float32, bfloat16, **int16 (新增)** |
| **Output TensorList** | float16, float32, bfloat16, **int16 (新增)** |

### 2.3 硬件支持
* Atlas A2 训练系列产品
* Atlas A3 系列产品

---

## 3. 实现方案设计

### 3.1 Host 侧设计

#### 3.1.1 Tiling 策略
由于 `Foreach` 类算子处理的是 Tensor 列表，其核心挑战在于 **多张不连续 Tensor 的任务分发**。
1.  **总任务量计算**：遍历 Tensor 列表，累加所有 Tensor 的元素总数 `totalElementCount`。
2.  **分核策略**：
    * 采用“线性映射”方案：将所有 Tensor 的元素视为一根连续的逻辑长轴。
    * 根据 `coreNum` 对 `totalElementCount` 进行均分。
    * 每个核根据分配到的全局 `offset` 和 `length`，通过偏移量计算定位到具体的 Tensor 索引及 Tensor 内的起始位置。
3.  **DT_INT16 特殊处理**：在 Tiling 计算中，根据 `sizeof(int16_t)` 调整 `BLOCK_SIZE`（32字节对齐），确保 `DataCopy` 指令的对齐要求。

#### 3.1.2 TilingKey 规划
* `TilingKey = 0`：处理常规浮点类型（FP16/FP32/BF16）。
* `TilingKey = 1`：专门针对 **DT_INT16** 分支，可能涉及不同的指令组合（如某些硬件上整数需要 Cast 到浮点处理）。

---

### 3.2 Kernel 侧设计

#### 3.2.1 内存空间分配
使用 **Double Buffer** 机制以掩盖搬运开销。
* `LocalTensor<int16_t> xLocal, yLocal`
* 针对 INT16 这种较窄的数据类型，单次搬入的 Buffer 可适当增大，以提升矢量计算单元（Vector Unit）的利用率。

#### 3.2.2 计算流程（以 DT_INT16 为例）
针对 `DT_INT16` 类型，Kernel 侧遵循 **CopyIn -> Compute -> CopyOut** 流程：
1.  **CopyIn**：使用 `DataCopy` 将数据从 Global Memory 搬入 Local Memory。对于非 32B 对齐的尾部数据，使用 `DataCopyPad` 或 `DataCopy` 的对齐补齐策略。
2.  **Compute**：
    * 如果硬件指令支持直接对 `DT_INT16` 进行 Round 操作，则直接调用。
    * 若不支持，则利用 `Cast` 指令将 `int16` 转换为 `float16` 或 `float32`，执行计算后再 `Cast` 回 `int16`。
    * *注：对于整数，Round 逻辑通常需要关注是否涉及半值舍入（如 Round to nearest, ties to even）。*
3.  **CopyOut**：将结果写回 Global Memory。
为了完善您的算子设计文档，我为您梳理了 **ForeachRoundOffNumberV2** 算子实现的逻辑流程。

该流程涵盖了从 Host 侧的 Tiling 计算到 Kernel 侧的并行计算逻辑，特别针对 `Foreach` 类算子处理 Tensor 列表（TensorList）的特性进行了优化。

---

## 算子实现流程图



### 1. 总体执行流程描述

整个算子的执行分为 **Host 侧** 和 **Kernel 侧** 两个核心阶段：

#### **A. Host 侧：任务拆解与 Tiling (Tiling Side)**
1.  **输入校验**：检查 Tensor 列表长度、Shape 对齐以及是否为支持的 `DT_INT16` 等类型。
2.  **空间计算**：
    * 计算所有 Tensor 的总元素个数 $N_{total}$。
    * 根据硬件的 UB (Unified Buffer) 大小，确定单次处理的 `TILE_SIZE`。
3.  **分核策略 (Multi-core Split)**：
    * 按元素总量均分任务。每个核（Block）负责一段连续的线性偏移量 $[Offset_{start}, Offset_{end}]$。
    * **难点**：由于是 Tensor 列表，一个核处理的数据可能跨越多个 Tensor。Host 侧需生成索引表，告知 Kernel 哪个偏移量对应哪个 Global Memory 地址。
4.  **生成 Tiling 参数**：将 `totalLength`、`tileNum`、`tailLength` 等参数打包传给 Kernel。

#### **B. Kernel 侧：流水线计算 (Kernel Side)**
Kernel 侧采用 **Double Buffer** 机制，利用三级流水线（Stage）实现性能最大化：

1.  **Init() 阶段**：
    * 获取 Host 传来的 Tiling 数据。
    * 初始化 `TQue` 队列，为 `xLocal` 和 `yLocal` 分配 UB 空间。
2.  **Process() 循环**：
    * **Stage 1: CopyIn**：根据当前核的任务区间，从对应的 Tensor 地址中搬运 `DT_INT16` 数据到 Local Memory。
    * **Stage 2: Compute**：
        * 执行核心舍入算法。
        * *针对 INT16*：若硬件 Vector 指令不支持直接处理，则先通过 `Cast` 转为 `float32`，执行 `Round` 后再 `Cast` 回 `int16_t`。
    * **Stage 3: CopyOut**：将计算完的 Local Tensor 搬运回对应的输出 Global 地址。

---

### 2. 逻辑架构简图 (Mermaid)

```mermaid
graph TD
    subgraph Host_Side [Host 侧: Tiling]
    A[获取 TensorList 信息] --> B[计算全量元素 Offset 映射]
    B --> C{是否为 INT16?}
    C -->|Yes| D[按 32B 对齐策略计算 TileSize]
    D --> E[打包 TilingData 并分发]
    end

    subgraph Kernel_Side [Kernel 侧: 运算]
    E --> F[Init: 分配 UB 内存与同步信号]
    F --> G[Loop: 处理分配给本核的任务区间]
    G --> H[CopyIn: 从多 Tensor 地址读取数据]
    H --> I[Compute: Vector 舍入逻辑运算]
    I --> J[CopyOut: 结果写回 Global Memory]
    J --> K{当前核任务是否完成?}
    K -->|No| G
    K -->|Yes| L[End]
    end
```

---

### 3. 实现关键点补录（针对 DT_INT16）

* **对齐处理 (Alignment)**：`int16` 每个元素占 2 字节。在 `DataCopy` 时，必须确保起始地址和搬运长度满足硬件要求的 **32 字节对齐**。对于 Tensor 边界处不满 32B 的部分，需在 Tiling 阶段特殊计算 `leftPadding` 和 `rightPadding`。
* **泛化支持**：在 `CopyIn` 阶段，利用 `GetTensorFromList` (伪代码概念) 定位具体的 Tensor 索引。因为一个 Tile 可能会跨越 Tensor A 的末尾和 Tensor B 的开头，逻辑实现上需要处理这种非连续内存的拼接。

---

## 4. 算子测试计划

### 4.1 功能测试
* **常规场景**：Tensor 数量在 1~10 之间，每个 Tensor 的维度不一。
* **边界场景**：
    * 单个 Tensor 元素极多（超过单核处理能力）。
    * 存在空 Tensor。
    * 输入内存地址非 32 字节对齐。
* **DT_INT16 专项**：测试最大/最小整数值的舍入一致性（防止溢出）。

### 4.2 精度标准
* 使用 `AscendOpTest` 工具。
* 对于 `DT_INT16` 类型，期望输出与标杆参考（如 PyTorch CPU 实现）完全一致（误差为 0）。

---

## 5. 约束限制
* 输入 Tensor 列表与输出 Tensor 列表的长度必须相等。
* 列表中对应位置的输入/输出 Tensor Shape 必须一致。
* 当前暂不支持跨设备（Cross-device）内存输入。

---

> **提示**：在实际代码开发中，请重点检查 `kernel/foreach_round_off_number.cpp` 中的 `Compute` 模板函数，确保其针对 `int16_t` 类型的特化实现能够正确调用物理指令。对于 `Foreach` 类算子，建议复用现有的 `ForeachTiling` 辅助类以减少开发量。