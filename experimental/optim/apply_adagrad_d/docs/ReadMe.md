# **需求背景**

## **需求来源**

基于 ApplyAdagradD 算子历史 TBE 版本，使用 Ascend C 编程语言进行改造与优化，以提升算子在昇腾芯片上的执行效率和泛化能力。

## **TBE 源码分析**

通过对 ApplyAdagradD 算子 TBE 版本的源码（`apply_adagrad_d_compute`、`apply_adagrad_d`）进行逐行分析，当前支持的能力与核心逻辑如下：

### **1. 支持的数据类型**

输入 `var`、`accum`、`lr`、`grad` 等张量均支持 `float16`、`float32`、`bfloat16` 三种数据类型，输入张量的形状（shape）和类型必须保持一致，输出类型与输入相同。

### **2. 算法公式**

根据 Adagrad 算法，参数的更新逻辑如下：
若 `update_slots` 为 True，首先累加梯度的平方：

$$
accum = accum + grad^2
$$
接着计算梯度的更新值，并更新参数：

$$
update = \frac{lr \cdot grad}{\sqrt{accum}}
$$

$$
var = var - update
$$

### **3. 精度保护机制**

TBE 实现中，若输入为 `bfloat16` 或 `float16`，会在计算前通过 `cast_to` 统一提升为 `float32` 精度进行运算。在返回结果前，若是 `float16`，则直接 `cast_to` 回 `float16`；若是 `bfloat16`，则使用 `round` 操作处理回 `bfloat16` 以防止精度丢失。`float32` 全程不进行类型转换。

### **TBE 整体流程图**

```代码段
flowchart TD
Start([输入 var, accum, lr, grad, var_out, accum_out, update_slots])
Start --> N1["num_zero = 0.0"]
N1 --> N2["input_dtype = var.dtype"]
N2 --> Cond1{"input_dtype in [bfloat16, float16] 且支持 fp32 vadd?"}
Cond1 -- True --> C1["var = tbe.cast_to(var, 'float32')"]
C1 --> C2["accum = tbe.cast_to(accum, 'float32')"]
C2 --> C3["lr = tbe.cast_to(lr, 'float32')"]
C3 --> C4["grad = tbe.cast_to(grad, 'float32')"]
C4 --> N3
Cond1 -- False --> N3["beta1_lr = lr[0]"]
N3 --> Cond2{"update_slots is True?"}
Cond2 -- True --> U1["grad_square = tbe.vmul(grad, grad)"]
U1 --> U2["accum = tbe.vadd(accum, grad_square)"]
U2 --> N4
Cond2 -- False --> Cond3{"input_dtype == 'float32'?"}
Cond3 -- True --> U3["accum = tbe.vadds(accum, tvm.const(num_zero, 'float32'))"]
U3 --> N4
Cond3 -- False --> N4["lr_grad = tbe.vmuls(grad, beta1_lr)"]
N4 --> N5["sqrtdata = tbe.vsqrt(accum)"]
N5 --> N6["update = tbe.vdiv(lr_grad, sqrtdata)"]
N6 --> N7["var = tbe.vsub(var, update)"]
N7 --> N8["res1 = tbe.vadds(var, tvm.const(0.0, dtype='float32'))"]
N8 --> N9["res2 = tbe.vadds(accum, tvm.const(0.0, dtype='float32'))"]
N9 --> Cond4{"input_dtype == 'float16'?"}
Cond4 -- True --> R16_1["res1 = tbe.cast_to(res1, 'float16')"]
R16_1 --> R16_2["res2 = tbe.cast_to(res2, 'float16')"]
R16_2 --> End([返回 res1, res2])
Cond4 -- False --> Cond5{"input_dtype == 'bfloat16'?"}
Cond5 -- True --> RBF_1["res1 = tbe.round(res1, 'bfloat16')"]
RBF_1 --> RBF_2["res2 = tbe.round(res2, 'bfloat16')"]
RBF_2 --> End
Cond5 -- False --> End([返回 res1, res2])

```

# **需求分析**

## **外部组件依赖**

不涉及外部组件依赖。

## **内部适配模块**

适配 Aclnn 接口调用。

## **需求模块设计**

### **算子原型**

| 名称  | 类别 | dtype              | format | shape         | 介绍                             |
| ----- | ---- | ------------------ | ------ | ------------- | -------------------------------- |
| var   | 输入 | fp16 / fp32 / bf16 | ND     | any           | 待更新的参数张量                 |
| accum | 输入 | fp16 / fp32 / bf16 | ND     | 与 var 相同   | 累加的平方梯度张量               |
| lr    | 输入 | fp16 / fp32 / bf16 | ND     | [1] 或与var同 | 学习率（实现上作为 scalar 提取） |
| grad  | 输入 | fp16 / fp32 / bf16 | ND     | 与 var 相同   | 梯度张量                         |
| var   | 输出 | fp16 / fp32 / bf16 | ND     | 与输入 var 同 | 更新后的参数张量                 |
| accum | 输出 | fp16 / fp32 / bf16 | ND     | 与输入 var 同 | 更新后的累加平方梯度张量         |

### **属性说明**

| 属性名       | 类型 | 默认值 | 说明                                                        |
| ------------ | ---- | ------ | ----------------------------------------------------------- |
| update_slots | bool | true   | 若为 True，则累加梯度平方更新 accum 张量；否则 accum 不更新 |
| use_locking  | bool | false  | 在并发更新下是否使用锁机制（当前计算实现无需特殊处理）      |

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2 推理产品

# **需求详细设计**

## **使能方式**

| 上层框架          | 涉及的框架勾选 |
| ----------------- | -------------- |
| TF 训练/推理      |                |
| Pytorch 训练/推理 |                |
| ATC 推理          | √              |
| Aclnn 直调        | √              |
| OPAT 调优         |                |
| SGAT 子图切分     |                |

# **需求总体设计**

### **host 侧设计方案**

ApplyAdagradD 属于逐元素（Element-wise）多张量算子，在 host 侧将所有输入张量视作一维连续数组进行计算任务划分。

#### **1) 分核策略**

- 根据 `totalElems` 和数据类型计算字节数 `inputLengthBytes`。
- 按照 32B 对齐（`BLOCK_SIZE`）将总体数据量转换为 Block 数量 `blocksTotal`。
- 根据物理核心数 `coreNum` 计算实际使用的核数（`finalCoreNum = min(coreNum, blocksTotal)`）。
- 求商得 `everyCoreBlocks = blocksTotal / coreNum`，求余得 `tailBlockNum`。
  - **大核（big core）**（前 `tailBlockNum` 个）：处理 `bigCoreDataNum` 元素，对应 `everyCoreBlocks + 1` 个 Block。
  - **小核（small core）**：处理 `smallCoreDataNum` 元素，对应 `everyCoreBlocks` 个 Block。
- 根据核内空间容量将核心处理的数据进一步切分为多个 Tile，核内的循环总数记为 `finalBigTileNum` / `finalSmallTileNum`，最后一块 Tile 大小记为 `bigTailDataNum` / `smallTailDataNum`。

#### **2) 数据分块和内存优化策略**

- **UB 内存大小获取**：通过 `ascendcPlatform.GetCoreMemSize(UB)` 获取平台 UB 总大小。
- **UB 布局规划（worst-case float16/bfloat16, sizeof(T)=2）**：
  - VECIN：var、accum、grad 各双缓冲：`3 × 2 × N × 2B = 12N`。
  - VECOUT：var_out、accum_out 各双缓冲：`2 × 2 × N × 2B = 8N`。
  - VECCALC：4 块 float32 临时计算缓存（varF、accumF、gradF、tmpF）：`4 × N × 4B = 16N`。
  - 另分配 32B fixed length 的 `lrBuf` 用以读取 scalar。
  - 总字节数约 36N，因此对 sizeof(T)=2，`UB_FACTOR = 18`。
  - 根据 `tileBlockNum = ubSize / (BLOCK_SIZE * BUFFER_NUM * UB_FACTOR)` 反推可得 `tileDataNum`。
- **标量输入读取**：`lr` 会被作为 scalar 提取，为满足 32B 硬件 DMA 拷贝对齐要求，Host 端无需额外操作，Kernel 端通过 `DataCopy` 一次性拉取至多 32B 的数组再提取首元素转换为 float32 类型的 `lrScalar`，供全计算过程重复使用。

### **kernel 侧设计方案**

Kernel 侧包含 Init 和 Process 阶段，Process 由 CopyIn、Compute、CopyOut 子模块构成。

1. **初始化阶段（Init）**：

  - 获取 Tiling 传递的参数和 `updateSlots` 属性标志。
  - 依据当前运行的 `GetBlockIdx()` 进行逻辑分支，划分大核和小核并设定本核的 `coreDataNum`、`tileNum` 及对应的 GM 全局偏移 `globalOffset`。
  - 初始化队列（inQueueVar, inQueueAccum, inQueueGrad, outQueueVar, outQueueAccum）。
  - `lr` 读取：将 GM 的 `lr` 内存映射，用 `DataCopy` 将 32B block 的数据读入 `lrBuf`。若是半精度，用 `Cast` 转换单个元素至 float，并赋值给标量 `lrScalar`。

2. **精度保护机制**：

  - **float16 / bfloat16**：使用 Ascend C 指令 `Cast`（带 `RoundMode::CAST_NONE` 模式），将半精度提升到 `float32` 在 tmpBuf 计算。计算完毕后，`float16` 再次以 `CAST_NONE` 降级，`bfloat16` 采用 `CAST_RINT` 降级（保持 TBE 中的 round 效果，避免截断导致的精度崩塌）。
  - **float32**：无需 Cast，直接基于原始精度 `tmpBuf0` 作为临时变量原地操作，减少缓存占用。

3. **Compute 阶段**：

  - （在 `float16/bf16` 路径中）：输入 cast 至 `varF`、`accumF`、`gradF`。
  - 若 `updateSlots == 1`：执行 `Mul(tmpF, gradF, gradF)` 计算梯度平方，然后 `Add(accumF, accumF, tmpF)` 累加进 `accumF`。
  - `Sqrt(tmpF, accumF)`：计算累计变量的根号。
  - `Muls(gradF, gradF, lrScalar)`：提取 lr 的分子。
  - `Div(gradF, gradF, tmpF)`：得到本轮 update 的差量。
  - `Sub(varF, varF, gradF)`：执行参数更新。
  - Cast 结果回 `varOutLocal` 与 `accumOutLocal`。

4. **输出阶段（CopyOut）**：

  - 数据通过 `DataCopy` 回写至全局内存，注意处理尾块 `processDataNum`，只写入实际有效内存块。

### **Ascend C Kernel 流程图**

```mermaid
flowchart TD
Start([输入 var, accum, lr, grad, var_out, accum_out, update_slots])
Start --> N1["num_zero = 0.0"]
N1 --> N2["input_dtype = var.dtype"]
N2 --> Cond1{"input_dtype in [bfloat16, float16] 且支持 fp32 vadd?"}
Cond1 -- True --> C1["var = tbe.cast_to(var, 'float32')"]
C1 --> C2["accum = tbe.cast_to(accum, 'float32')"]
C2 --> C3["lr = tbe.cast_to(lr, 'float32')"]
C3 --> C4["grad = tbe.cast_to(grad, 'float32')"]
C4 --> N3
Cond1 -- False --> N3["beta1_lr = lr[0]"]
N3 --> Cond2{"update_slots is True?"}
Cond2 -- True --> U1["grad_square = tbe.vmul(grad, grad)"]
U1 --> U2["accum = tbe.vadd(accum, grad_square)"]
U2 --> N4
Cond2 -- False --> Cond3{"input_dtype == 'float32'?"}
Cond3 -- True --> U3["accum = tbe.vadds(accum, tvm.const(num_zero, 'float32'))"]
U3 --> N4
Cond3 -- False --> N4["lr_grad = tbe.vmuls(grad, beta1_lr)"]
N4 --> N5["sqrtdata = tbe.vsqrt(accum)"]
N5 --> N6["update = tbe.vdiv(lr_grad, sqrtdata)"]
N6 --> N7["var = tbe.vsub(var, update)"]
N7 --> N8["res1 = tbe.vadds(var, tvm.const(0.0, dtype='float32'))"]
N8 --> N9["res2 = tbe.vadds(accum, tvm.const(0.0, dtype='float32'))"]
N9 --> Cond4{"input_dtype == 'float16'?"}
Cond4 -- True --> R16_1["res1 = tbe.cast_to(res1, 'float16')"]
R16_1 --> R16_2["res2 = tbe.cast_to(res2, 'float16')"]
R16_2 --> End([返回 res1, res2])
Cond4 -- False --> Cond5{"input_dtype == 'bfloat16'?"}
Cond5 -- True --> RBF_1["res1 = tbe.round(res1, 'bfloat16')"]
RBF_1 --> RBF_2["res2 = tbe.round(res2, 'bfloat16')"]
RBF_2 --> End
Cond5 -- False --> End([返回 res1, res2])
```

# **特性交叉分析可维可测分析**

## **精度标准/性能标准**

| 验收标准 | 描述                                             | 标准来源      |
| -------- | ------------------------------------------------ | ------------- |
| 精度标准 | float32 atol/rtol≤0.001；fp16/bf16≤0.01          | 历史 TBE 对标 |
| 性能标准 | 对于中大规模 shape 不低于 TBE 历史 built-in 版本 | 历史 TBE 对标 |

## **兼容性分析**

新算子 Ascend C 化改造，在 `apply_adagrad_d_def.cpp` 中完全承接原有 TBE 输入输出规范与属性参数，不涉及对外接口的不兼容性分析。

## **关联的 Issue**

暂无

## **文档更新**

- `docs/DevNotes.md`：开发全流程、踩坑记录、性能优化结论记录。

## **类型标签**

- [ ] Bug 修复
- [ ] 新特性
- [ ] 性能优化
- [ ] 文档更新
- [x] 其他，请描述：社区任务算子设计文档