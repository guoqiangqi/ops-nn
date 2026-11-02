# WeightQuantBatchMatmulV2 ASW VC（A16W4 PerGroup）设计

## 1. 背景

现有 ASW（Adaptive Sliding Window）模板的数据流为：

```text
GM -> L1(Nd2Nz) -> L0 -> Mmad -> L0C -> Fixpipe（随路反量化）-> GM
```

Host 侧实现位于：

- `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`
- `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h`

Kernel 侧实现位于：

- `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`
- `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`

本文设计一种新的 ASW VC 模板。该模板保留 ASW 的滑窗调度、尾块重切、多 batch、L0/L0C 流水和输出流程，将 B 侧改为：

```text
INT4 weight + FP32 PerGroup scale
              |
              v
       Vector 核反量化
              |
              v
     A16 类型的 B（共享 L1）
              |
              v
        Cube 核执行 Matmul
```

对于 `transB=false`，反量化语义为：

```text
G = CeilDiv(K, groupSize)
Wdeq(k, n) = Cast<xType>(Cast<float>(Wint4(k, n)) * scale(k / groupSize, n))
Y = A * Wdeq + bias
```

对于 `transB=true`，数学语义相同，仅 weight 和 scale 的物理布局不同。

## 2. 目标与范围

### 2.1 功能目标

1. 新增独立 VC 模板，不改变现有 ASW 模板的数值结果和调度行为。
2. 支持 A16W4 PerGroup：
   - A 为 `xType`，反量化后的 B 与 A 使用相同的 A16 类型；
   - weight 为 INT4；
   - antiquantScale 为 FP32；
   - `groupSize > 0`，沿 K 方向分组；
   - 支持 K 不能整除 groupSize 的尾 group。
3. Vector 核完成反量化，Cube 核不再读取 antiquantScale，也不再执行 Fixpipe 随路反量化。
4. 保留 ASW 的以下能力：
   - `baseM/baseN/baseK` 自适应选解；
   - M/N 尾块及尾轮重切；
   - 多 batch 和 batch broadcast；
   - A/B L1 多 buffer、L0 双缓冲、可选 L0C 乒乓；
   - bias、输出量化及 L2 cache hint 的既有处理；
   - 首个 tile 的 K 向流水预热。
5. 不申请 GM workspace，Vector 与 Cube 通过共享 L1 和跨核事件交换数据。

### 2.2 首版边界

1. weight 使用 ND 格式，与当前 ASW Kernel 的实际分发范围一致；NZ 不在本次新增范围内。
2. 不支持 antiquantOffset，与现有 ASW 的输入约束一致。
3. PerTensor、PerChannel 继续走原模板，不由 VC 模板接管。
4. A16 的具体模板实例仍需满足算子公共 dtype、Cube 和 Fixpipe 约束；本文的反量化计算统一以 FP32 scale 和 FP32 中间乘法为设计基准。
5. groupSize 沿用算子公共约束：大于 0、小于 K 且为 32 的倍数。若后续需要放宽，必须同步修改 Vector 对齐和尾块处理。

## 3. 现有实现的复用边界

### 3.1 可直接复用的部分

| 模块 | 复用内容 |
| --- | --- |
| ASW Host | baseM/baseN 候选解搜索、负载均衡、尾块重切、多 batch 参数、L2 cache 策略、PostTiling |
| ASW Block | `WeightQuantBmmAswBlock` 的 round、m/n index、singleCoreM/N、A/B/C/bias 基础偏移 |
| ASW Cube | A 的 GM→L1→L0 流程、L0 双缓冲、K 累加、bias、L0C 乒乓和输出调度 |
| BasicBlock VC | AIC/AIV 配比、两个 AIV 分 work、共享 L1、AIV→AIC 和 AIC→AIV 跨核同步思想 |

BasicBlock VC 的参考文件为：

- `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`
- `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`
- `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`

### 3.2 不能直接照搬的部分

1. 现有 ASW 在 `Init()` 和 `Process()` 中对 AIV 直接返回，VC 模板必须实现 AIV 路径。
2. 现有 ASW 的 `UpdateGlobalAddrHelper()` 将 antiquantScale 解释为 `uint64_t`，VC 模板必须使用独立的 `GlobalTensor<float>`。
3. 现有 ASW 由 Cube 侧执行 `CopyInB1()`，将压缩 weight 搬到 L1；VC 中改为 AIV 将 weight 搬到 UB，反量化后的 A16 B 才能写入共享 L1。
4. VC 的 `bL1_`、`bL0_` 必须是 `xType`，不能继续使用压缩 `wType`；B 的 C0 对齐也按 `xType` 计算。
5. 原 ASW 的 L0C 和 Mmad/Fixpipe 参数面向低精度输入及随路反量化。VC 已完成反量化，Cube 按 A16×A16 路径计算，L0C 使用该路径要求的 FP32 累加类型，Fixpipe 不再设置 antiquant scalar/vector。
6. 现有 ND Vector 反量化代码的 scale 地址参数是 `xType*`。因此不能仅把模板实参改成 `float` 就视为支持 FP32 scale，必须新增 FP32 scale 的搬运、寄存器类型和乘法路径。
7. PerGroup scale 只在 Vector/UB 侧消费，不再占用 ASW 的 scale L1 空间，也不再需要 `CopyScaleL1()` 及其 Fixpipe 事件。

## 4. 总体架构

### 4.1 核间数据流

```text
                        一个 AIC 对应一个 AIV（1:1）
+----------------------------+          +-----------------------------+
| AIC                        |          | AIV                         |
|                            |          |                             |
| A GM -> A L1 -> L0A        |          | INT4 W GM -> UB             |
|                         \  |          | FP32 scale GM -> UB         |
|                          \ |          | PerGroup 反量化（FP32 Mul） |
| 反量化 B L1 -> L0B --------|--- BReady | Cast<xType>                |
|                            |          | 反量化 B UB -> 共享 L1       |
| A16 Mmad，沿 K 累加         |          |                             |
|                            | --- BFree|                             |
| L0C -> Fixpipe -> Y GM     |          |                             |
+----------------------------+          +-----------------------------+
```

- `BReady[i]`：AIV 完成第 i 个 B L1 buffer 的 MTE3 写入，AIC 可以执行 L1→L0。
- `BFree[i]`：AIC 已将第 i 个 B L1 buffer 的数据读入 L0，AIV 可以覆盖该 buffer。
- A 的 L1/L0 同步、L0C 同步继续使用 ASW 原有硬事件。
- UB 内使用 MTE2↔V、V↔MTE3 事件保护 weight、scale 和反量化临时 buffer。

### 4.2 建议新增实现文件

```text
matmul/weight_quant_batch_matmul_v2/
├── op_host/op_tiling/arch35/
│   ├── weight_quant_batch_matmul_v2_adaptive_sliding_window_vc_tiling.h
│   └── weight_quant_batch_matmul_v2_adaptive_sliding_window_vc_tiling.cpp
└── op_kernel/arch35/
    ├── weight_quant_batch_matmul_v2_adaptive_sliding_window_vc.h
    └── weight_quant_batch_matmul_v2_adaptive_sliding_window_vc_vec.h
```

其中：

- Host 新类建议命名为 `WeightQuantBatchMatmulV2TilingASWVC`。
- Kernel 新类建议命名为 `WeightQuantBatchMatmulV2ASWVCKernel`。
- Vector 文件单独承载 FP32 scale 的 PerGroup 反量化和 UB 布局，避免继续扩大 ASW 主文件。
- 原 ASW 文件不做行为性修改；公共结构或小函数确有复用需要时，只做无副作用的抽取。

## 5. 模板注册与 tiling key

### 5.1 IsCapable

VC 模板仅对以下条件返回 true：

```text
weight dtype       == INT4
weight format      == ND
antiQuantType      == PER_GROUP
antiquantScaleType == FLOAT
groupSize          > 0
A/输出/bias/trans  == 本模板已验证的合法组合
硬件                == 支持 MIX_AIC_1_1、共享 L1 和所需 A16 Cube 指令
```

其他场景必须返回 false，使原有 ASW 或其他模板继续参与选择。

### 5.2 注册顺序

VC 模板使用独立优先级，并放在原 ASW 之前尝试。由于其 `IsCapable()` 只精确匹配 A16W4 PerGroup FP32 scale，不影响原有场景。

当前 `supportMmadS8S4` 分支只注册 IterBatch 和 ASW，且专用 checker 会提前拒绝 INT4、FP32 scale 和非零 groupSize。因此接入时需要：

1. 将 VC 模板加入该平台的模板列表；
2. 扩展 `WeightQuantBatchMatmulV2Checker4MmadS8S4`，按“原 ASW 场景”和“ASW VC 场景”分别检查 dtype、groupSize 和 scale shape；
3. 若实现选择复用公共 `CheckPara` 路径，还须在 `CheckAntiQuantDtype` 中仅对该精确场景放行 FP32 antiquantScale，不能全局放宽其他模板的限制。

### 5.3 tiling key 与 Kernel 类型

建议使用现有字段组合区分模板，而不新增算法枚举：

```text
SOC_VERSION_TYPE = 与目标 ASW 平台一致
ALGORITHM        = WQBMMV2_ALGO_VECTOR_ANTIQUANT
SUB_ALGORITHM    = WQBMMV2_SUB_ALGO_ASW
ANTIQUANT_TYPE   = WQBMMV2_ANTIQUANT_TYPE_PER_GROUP
IS_WEIGHT_NZ     = false
```

`ALGORITHM=VECTOR_ANTIQUANT` 与原 ASW 的 `FIXPIPE_ANTIQUANT` 已能区分两类 Kernel。新增对应的 `ASCENDC_TPL_ARGS_SEL`，并声明：

```text
ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1)
ASCENDC_TPL_TILING_STRUCT_SEL(ASW VC tiling struct)
```

Kernel 入口同步设置 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1)`，并只在 A16、INT4、ND、PerGroup、FP32 scale 的编译实例中包含和调用 VC 模板。

## 6. Tiling Data 设计

### 6.1 字段复用

优先复用 `WeightQuantBatchMatmulV2ASWCustomTilingDataParams` 的现有字段：

- 形状与核数：`m/n/k/usedCoreNum/batchDimAll`；
- 基本块：`baseM/baseN/baseK/stepKa/stepKb`；
- 尾块：`mTailCnt/nTailCnt`；
- buffer：`l1BufferNum/l0cDB`；
- bias、batch 和 L2：保持原义。

VC 新增字段追加在结构尾部，并保持 8 字节对齐：

```cpp
uint64_t groupSize;
uint32_t nUb;              // 单个 AIV 的 UB N 向基准块
uint32_t kUb;              // 单个 AIV 的 UB K 向基准块
uint32_t ubMte2BufferNum;  // weight/scale 输入 buffer 数
uint32_t ubOutBufferNum;   // 反量化输出 UB buffer 数
uint32_t vcReserved0;
uint32_t vcReserved1;
```

追加字段不改变已有字段偏移。原 ASW 实例将新增字段置零且不读取；VC 的 tiling key 和 Kernel 类型不同，不会误用原 ASW Kernel。

`kL1` 不重复存储，仍按现有规则计算：

```text
kL1 = Min(stepKa, stepKb) * baseK
```

### 6.2 Block 与 scale 偏移

`WeightQuantBmmAswBlock` 继续提供 tile 的 `mOffset/nOffset`、`offsetA/offsetB/offsetC` 和 batch offset。PerGroup scale 不再使用原 `offsetScale`，由 VC Kernel 根据以下参数重新计算：

```text
N = tiling->n
K = tiling->k
G = CeilDiv(K, groupSize)
batchB = block.offset.batchBOffset
scaleBatchOffset = batchB * N * G
```

`transB=false`，scale 逻辑形状为 `[G, N]`：

```text
scaleOffset(n, k) = scaleBatchOffset + (k / groupSize) * N + n
```

`transB=true`，scale 逻辑形状为 `[N, G]`：

```text
scaleOffset(n, k) = scaleBatchOffset + n * G + k / groupSize
```

scale 跟随 B 的 batch，bias 仍跟随原 ASW 的 C/bias batch 规则。

## 7. Host Tiling 详细设计

### 7.1 总体流程

```text
InstantiateTilingData
    -> ResetBaseTiling
    -> CalRebalanceBlockVC
    -> CalBaseKVC
    -> CalTailBasicBlock
    -> CalL1TilingVC
    -> CalL1BufferNumVC
    -> CalVectorUbTiling
    -> MapRunInfoToTiling
    -> SetTilingData
    -> SetBatchParams
```

baseM/baseN 的候选解搜索、负载均衡率和尾块重切沿用 ASW。VC 新增三类约束：

1. B 进入 Cube 前已是 `xType`，L1/L0B 按 `sizeof(xType)` 计算；
2. baseK、kL1 和 AIV 的 K 切分需要满足 group 边界规则；
3. 每个 AIV 的 UB 切分必须能容纳 INT4 weight、FP32 scale 和反量化输出。

### 7.2 usedCoreNum

`usedCoreNum` 表示参与计算的 AIC 数量：

```text
usedCoreNum = Min(batchNum * mBlockCnt * nBlockCnt,
                  aicNum,
                  aivNum)
```

`context_->SetBlockDim(usedCoreNum)` 保持 ASW 语义。AIV 数量由 `MIX_AIC_1_1` 启动方式派生，不重复计入 blockDim。

### 7.3 baseM/baseN 与 L0C

baseM/baseN 的搜索区间和 ASW 相同，L0C 仍按 4 字节累加元素预算：

```text
baseM * baseN * sizeof(float) * dbL0c <= L0C_SIZE
dbL0c ∈ {1, 2}
```

`l0cDB=2` 时，单个半区必须容纳完整 `baseM×baseN`。VC 不再使用原 ASW 的 PerChannel scale 限制来决定 dbL0c，只保留 L0C 容量和 A16 Cube 的合法 shape 约束。

### 7.4 baseK 与 group 对齐

反量化后的 B 按 `xType` 对齐，因此：

```text
kC0B = 32B / sizeof(xType)
```

baseK 首先满足 L0A/L0B 容量和 C0 对齐，再满足 group 兼容关系。定义：

```text
GroupCompatible(t, g) =
    (t <= g && g % t == 0) ||
    (t >= g && t % g == 0)
```

主块要求：

```text
GroupCompatible(baseK, groupSize) == true
GroupCompatible(kL1, groupSize) == true
```

含义如下：

- `baseK <= groupSize`：一个 group 包含整数个 baseK；
- `baseK > groupSize`：一个 baseK 包含整数个 group；
- kL1 同理，避免一个 L1 chunk 以非预期方式跨 group；
- 仅最后一个 K chunk 和最后一个 group 可以是不完整尾块。

如果 `stepKa/stepKb` 增大后破坏 kL1 的 group 兼容关系，则降低 stepK，而不是在 Kernel 中引入隐式 scale 越界读取。

首个 tile 的“前两轮 kL1 减半”优化也必须检查拆分后的偏移和长度；不满足 group 兼容关系时关闭该优化，正确性优先于预热收益。

### 7.5 L1 容量

设：

```text
xBytes = sizeof(xType)
kL1 = Min(stepKa, stepKb) * baseK
A1Elems = baseM * kL1
```

反量化 B 在 L1 中使用 Cube 所需的 NZ 布局：

```text
B1Elems = transB
        ? baseN * CeilAlign(kL1, C0_SIZE_X)
        : CeilAlign(baseN, C0_SIZE_X) * kL1
```

单个 A/B buffer 组的大小：

```text
AB1Bytes = (A1Elems + B1Elems) * xBytes
```

总预算：

```text
l1BufferNum * AB1Bytes + biasReserve <= L1_SIZE
l1BufferNum ∈ {2, 4}
```

biasReserve 延续 ASW 的保守预算：

```text
biasReserve = hasBias ? 2 * baseN * sizeof(biasType) : 0
```

与原 ASW 的区别：

- B1 必须使用反量化后的 `xType`，不能使用 INT4 的 0.5B；
- 压缩 INT4 不再经过 B L1，因此不单独占用 L1；
- PerGroup scale 不进入 L1，`scaleReserve=0`；
- L2/带宽模型读取压缩 weight 时仍按 INT4 实际 GM 字节数估算，不能用反量化后的 L1 大小替代。

### 7.6 L0 容量

A/B 进入 L0 后均为 `xType`：

```text
2 * baseM * baseK * sizeof(xType) <= L0A_SIZE  // 双缓冲，含必要对齐
2 * baseN * baseK * sizeof(xType) <= L0B_SIZE
```

实现时使用与 `CopyInA2/CopyInB2` 一致的对齐后元素数做最终校验。不能在 Kernel 中继续用 `sizeof(wType)` 计算 `HALF_L0B_ELEMS`。

### 7.7 Vector UB tiling

AIV 的分 work 方式与 weight 布局及 AIC:AIV 配比关联（1:2 时两个 AIV 按下表方向二分，1:1 时单 AIV 处理整条带）：

| weight 布局 | AIV 分 work 方向 | 原因 |
| --- | --- | --- |
| `transB=true`，逻辑 `[N,K]` | 沿 N 拆分 | 每个 AIV 处理独立 N 行区间，scale 为 `[N,G]`，地址简单 |
| `transB=false`，逻辑 `[K,N]` | 沿 K 拆分 | 保持 N 内轴连续搬运，K 拆分点按 group 对齐 |

对单个 AIV 的 `nUb×kUb` 块，定义：

```text
kStart = 当前 UB 块在全局 K 方向的起始位置
nV     = 当前实际 N 长度
kV     = 当前实际 K 长度
```

主块和尾块统一按全局 K 起止位置计算覆盖的 scale 数：

```text
groupBegin = kStart / groupSize
groupEnd   = CeilDiv(kStart + kV, groupSize)
gV         = groupEnd - groupBegin
```

当块位于一个 group 内部或 `kV<groupSize` 时，`gV=1`；当块包含多个完整 group 时，`gV` 为实际 group 数。不能使用 `kV/groupSize` 代替该计算。UB 预算至少包含：

```text
W4Bytes   = INT4 二维布局及 32B 对齐后的压缩 weight 大小
ScaleBytes= FP32 scale 二维布局及 32B对齐后的大小
DeqBytes  = CeilAlign 后的 nV * kV * sizeof(xType)
TmpBytes  = 反量化所需的额外临时空间；优先通过寄存器分块避免完整 FP32 临时矩阵
```

逻辑元素量分别为：

```text
W4 logical bytes   = CeilDiv(nV * kV, 2)
Scale logical bytes= gV * nV * sizeof(float)
Deq logical bytes  = nV * kV * sizeof(xType)
```

实际分配必须取二维行对齐后的尺寸，不能仅用上述逻辑字节数。总约束为：

```text
ubMte2BufferNum * (W4Bytes + ScaleBytes)
    + ubOutBufferNum * DeqBytes
    + TmpBytes
    <= usableUbSize
```

`nUb/kUb` 从 `baseN/kL1` 和 AIV 实际分块开始向下搜索，依次满足：

1. INT4 内轴打包和 32B 对齐；
2. group 兼容关系；
3. UB 容量；
4. Vector 指令的 N/K 对齐与尾块 mask 能力；
5. 反量化 B 写入 L1 的 NZ 地址不越界。

FP32 scale 的空间是同形状 FP16 scale 的两倍，不能复用现有固定 4KB scale UB 配置而不重新计算。

### 7.8 选解目标

正确性阶段先沿用 ASW 的负载均衡与 Cube/访存评分，并以上述 L0/L1/UB/group 约束过滤候选解。

稳态下每个 K chunk 的近似耗时为：

```text
Tchunk ≈ Max(T_AIC_A_Copy,
             T_AIV_WeightScale_Copy_And_Dequant,
             T_Cube_Mmad)
```

L1 多 buffer 用于掩盖 AIV 反量化与 Cube 计算。若性能分析表明 Vector 成为瓶颈，再在候选解评分中加入 Vector 成本，优先调整 baseN、baseK、stepK 和 AIV 分 work，而不是牺牲 group 对齐或数值精度。

## 8. Kernel 详细设计

### 8.1 类与模板参数

`WeightQuantBatchMatmulV2ASWVCKernel` 保留 ASW 的 `xType/wType/biasType/yType/aTrans/bTrans/quantType` 等模板信息，并满足：

```text
wType           = INT4
antiQuantType   = PER_GROUP（编译期常量）
antiquantScale  = GlobalTensor<float>
```

主要接口分为三组：

```text
公共调度：Init / UpdateGlobalAddr / Process
          ComputeBasicOptiLoop / ComputeBmmOptiLoop / SetSingleShape

AIV：    IterateVector / CopyWeightScaleToUb
         AntiQuantPerGroupFp32 / CopyDequantBToL1

AIC：    IterateCube / CopyInA1 / CopyInA2 / CopyInB2
         MmadCompute / FixpipeOut / GetTensorC
```

AIC 与 AIV 使用同一个纯函数计算每个 `kIter` 的 `kGmOffset/curK`，避免两侧在首 tile 预热和 K 尾块时产生不同的 chunk 序列。

### 8.2 blockIdx 与公共遍历

- AIC：`blockIdx_=GetBlockIdx()`。
- AIV：`blockIdx_=GetBlockIdx()/GetTaskRation()`。
- 1:2 配比时 AIV 内使用 `GetSubBlockIdx()` 区分 0/1 两个 Vector 核并按 n1 块二分；1:1 时只有一个 AIV，处理整条带（实现按 `GetTaskRation()` 自适应）。

AIC 和 AIV 必须执行完全一致的 batch、round 和 tile 遍历。特别是：

1. `singleCoreM==0` 或 `singleCoreN==0` 时，三类核必须在同一轮同时跳过；
2. batch broadcast 只改变地址，不改变各核的 chunk 数和同步次数；
3. 尾轮重切后的 `singleM/singleN` 必须一致；
4. 即使某个 AIV 分到的 K/N 工作为空，也要按协议参与本轮跨核同步，不能让对端永久等待。

### 8.3 AIV：weight 与 scale 搬运

AIV 不再使用 ASW 的 `CopyInB1()`，而是按 UB tiling 执行：

```text
WaitBFree(l1BufId)             // 首轮或对应 buffer 已空闲时可跳过
Wait UB input buffer free
Copy INT4 weight GM -> UB
Copy FP32 scale GM -> UB
MTE2 -> V 同步
PerGroup 反量化
V -> MTE3 同步
Copy 反量化 B UB -> 共享 L1
SetBReady(l1BufId)
```

weight GM 地址继续使用 ASW Block 的逻辑元素偏移：

```text
transB=false：weight tile 基址对应 [K,N] 的 (k0,n0)
transB=true ：weight tile 基址对应 [N,K] 的 (n0,k0)
```

INT4 的奇偶打包只在具体搬运/寄存器地址计算时转换为字节或 `int4x2_t` 偏移，公共调度始终使用逻辑元素单位，避免重复除 2。

scale 地址使用第 6.2 节公式。当前元素的 scale index 为 `globalK/groupSize`，尾 group 的 index 为 `G-1`，且只处理该 group 内的实际 K 长度。

### 8.4 AIV：FP32 PerGroup 反量化

推荐的数值路径为：

```text
INT4 -> FP16（整数值精确表示）-> FP32
FP32 weight * FP32 scale
FP32 result -> xType
```

这样可以直接使用输入的 FP32 scale，且不会先把 scale 降为 FP16/BF16。最终转换为 `xType` 是因为 Cube 的 A/B 输入均为 A16。

每个 Vector 子块按 group 分段：

```text
globalK = kGmOffset + localK
groupIdx = globalK / groupSize
groupEnd = Min((groupIdx + 1) * groupSize, K)
segmentEnd = Min(groupEnd, 当前 chunk 末端)
```

同一 segment 使用同一个 scale，跨 segment 更新 scale。Host 已保证主 chunk 的 group 兼容性，因此该分段主要用于尾 group 和防御性处理，不应成为主流水的大量标量分支。

反量化输出在 UB 中按 Vector 指令要求对齐，再通过 MTE3 以 Cube 所需的 NZ 布局写入共享 L1：

- `transB=true`：B 的逻辑布局为 `[N,K]`；
- `transB=false`：B 的逻辑布局为 `[K,N]`；
- C0 和 16 元素分型均按 `xType`，不再按 INT4。

### 8.5 AIC：A/B 加载与 Mmad

AIC 的 A 路径保持 ASW：

```text
A GM -> A L1（Nd2Nz）-> L0A（LoadData2D）
```

B 路径调整为：

```text
WaitBReady(l1BufId)
反量化 B L1 -> L0B（LoadData2D）
完成本 kL1 chunk 的最后一次 L0B 读取
SetBFree(l1BufId)
```

`CopyInB2()` 的 shape、stride 和转置规则可以沿用 ASW，但需要做以下类型替换：

```text
bL1_: wType -> xType
bL0_: wType -> xType
C0_SIZE_W -> 按反量化 B 计算的 C0_SIZE_X
HALF_L0B_ELEMS -> 按 sizeof(xType) 计算
```

AIC 可在 AIV 反量化期间独立完成 A 的 GM→L1 搬运；只有在读取对应 B L1 buffer 前等待 `BReady`，以扩大重叠窗口。

Mmad 按 A16×A16 路径执行：

- `singleM/singleN/curK0` 和 `needCInit` 沿用 ASW；
- 首个 baseK 初始化 L0C，其余 baseK 累加；
- bias 仍在首个 Mmad 按原 ASW 语义加入；
- L0C 使用 FP32 累加类型；
- 原低精度路径专用的 shift/mmad antiquant 参数不再使用。

### 8.6 Fixpipe 与输出

VC 已在 Mmad 前完成 weight 反量化，因此 Fixpipe 阶段：

1. 不读取 antiquantScale；
2. 不设置 `deqScalar`；
3. 不传递 PerChannel/PerGroup antiquant vector；
4. 删除 `scaleL1_`、`quantScalar_` 中属于 antiquant 的部分及相关事件；
5. 仅保留输出 y 所需的类型转换、bias 既有语义和输出量化逻辑。

需要区分两类 scale：

- `antiquantScale`：FP32，AIV 在 Mmad 前消费；
- `quantScale/quantOffset`：输出量化参数，若原 ASW 对应 y 场景需要，仍由 AIC 按原路径处理。

L0C 乒乓、首个 tile 后的搬出、`isFirstTile_` 和 round 调度保持 ASW 语义。

## 9. 流水与同步设计

### 9.1 B L1 跨核事件

每个 B L1 buffer 配一组 ready/free 事件：

| 事件 | Set 端 | Wait 端 | 保护内容 |
| --- | --- | --- | --- |
| `BReady[i]` | AIV，MTE3 写 L1 完成后 | AIC，L1→L0 前 | 防止 Cube 读取未写完的 B |
| `BFree[i]` | AIC，最后一次 L1→L0 完成后 | AIV，覆盖 L1 前 | 防止 Vector 覆盖 Cube 尚未读取的 B |

1:2 配比时同一个 B L1 buffer 由两个 AIV 分片共同产生，采用与 BasicBlock 一致的 `SYNC_MODE4` 集合同步（第二个 AIV 的 flag 按 `FLAG_ID_MAX` 偏移）：两个 AIV 都完成各自分片的 MTE3 写入后，AIC 才能观察到完整的 `BReady[i]`；AIC 发出的 `BFree[i]` 对两个 AIV 同时生效，分到空工作的 AIV 也必须参加集合同步。1:1 配比时只有一个 AIV，跨核 flag 只操作未偏移的那一个（实现按 `GetTaskRation()` 自适应），协议其余部分不变。

`l1BufId` 与 ASW 一样按 `l1LoopCnt & (l1BufferNum-1)` 轮转。前 `l1BufferNum` 轮 B buffer 初始为空闲，可通过预置 free flag 或按 loop count 跳过 wait 实现；实现只能选择一种协议并保持首尾一致。

### 9.2 UB 内事件

- MTE2→V：weight/scale 搬运完成后才能反量化；
- V→MTE2：输入 UB 被 Vector 读完后才能复用；
- V→MTE3：反量化输出完成后才能搬往 L1；
- MTE3→V：输出 UB 搬完后才能复用。

这些事件与跨核 `BFree` 不可合并：前者保护 UB，后者保护共享 L1。

### 9.3 一个 tile 的稳态时序

```text
AIV：Dequant B[i+1]  --------------------------------> SetBReady[i+1]
AIC：Mmad B[i] / A Copy[i+1] -> WaitBReady[i+1] -> Mmad B[i+1]
AIC：完成 B[i] 的 L0 读取后 SetBFree[i]，允许 AIV 继续写 B[i+2]
```

`l1BufferNum=4` 时增加在途 chunk 数；为 2 时退化为标准乒乓。首 tile 的 K 减半预热由 AIC/AIV 共同使用同一 chunk 序列，且必须满足第 7.4 节的 group 约束。

### 9.4 收尾与异常形状

所有遍历结束后必须：

1. AIC 对已消费的 B buffer 完成必要的 `BFree`；
2. AIV/AIC 等待各自未完成的跨核 flag，防止下一轮或 Kernel 退出时遗留事件；
3. 配平 UB 的 MTE2/V/MTE3 事件；
4. 配平 ASW 原有 A L1、L0、bias 和 L0C 事件；
5. 对空 tile、空 AIV 分块、单 chunk、单 buffer 和最后一个 K 尾块使用相同计数规则。

禁止只在正常主块路径做 drain，否则尾块或多 batch 场景容易发生跨核死锁。

## 10. 正确性风险与检查点

1. **scale 类型混淆**：antiquantScale 必须始终按 FP32 读取，禁止复用 ASW 的 `uint64_t` scale 指针。
2. **scale 布局混淆**：`transB=false` 为 `[G,N]`，`transB=true` 为 `[N,G]`；两者使用不同 stride。
3. **scale batch 偏移**：PerGroup scale 的 batch stride 是 `N*G`，不是 `N`，也不是 weight 的 `N*K`。
4. **B 类型生命周期**：GM 中是 INT4，UB 反量化后是 `xType`，L1/L0B 中也是 `xType`；容量和 C0 必须按所在阶段分别计算。
5. **INT4 打包**：逻辑元素偏移和实际字节/nibble 偏移必须分离，尾 N/K 由 DataCopyPad 或 mask 处理。
6. **尾 group**：最后一段 K 使用最后一份 scale，不能按完整 groupSize 越界搬运或计算。
7. **首 tile 预热**：两侧必须使用完全一致的 K chunk；不能为了减半搬运而切开未处理的 group 边界。
8. **FP32 精度**：scale 不应提前降为 A16；数值 golden 先以 FP32 反量化，再按 xType 转换和 Cube 累加规则比对。
9. **输出量化参数**：不能把 FP32 antiquantScale 误传给 Fixpipe 的 quantScale 接口。
10. **跨核同步**：BReady 必须由 MTE3 完成后设置，BFree 必须由最后一次 L1→L0 完成后设置。

## 11. 验证设计

### 11.1 Host UT

在现有 ASW tiling 测试基础上新增 VC 用例，检查：

1. 精确场景能选中 VC，原 ASW PerTensor/PerChannel 的 tiling key 和 blockDim 不变；
2. `groupSize` 覆盖 32、64、96、128、256，以及非法 0、非 32 倍数和不小于 K 的值；
3. `K%groupSize!=0`、`K%baseK!=0`、`K%kL1!=0` 时 tiling 和尾块合法；
4. baseK/kL1 的 group 兼容关系，stepK 增大后的回退正确；
5. L0A/L0B/L0C/L1/UB 的临界值，FP32 scale 导致的 UB 收缩正确；
6. `l1BufferNum=2/4`、`l0cDB=1/2`、M/N 尾块及尾轮重切；
7. 多 batch、broadcast、bias 和四种 transA/transB 组合；
8. tiling data 8 字节对齐、新增字段值、workspace 为 0、`usedCoreNum` 的 AIC/AIV 配比约束。

### 11.2 Kernel 数值测试

Golden 计算顺序：

```text
INT4 weight -> FP32
按 group 乘 FP32 scale
转换为 xType
执行 A16 matmul、 bias 和输出量化
```

至少覆盖：

- 小 shape 单 tile、大 shape 多 round、多 batch；
- M/N/K 尾块和 K 尾 group；
- 四种 transA/transB；
- 有无 bias、输出类型及输出量化的合法组合；
- groupSize 小于、等于、大于 baseK 和 kL1 的场景；
- 一个 AIV 分到空 K/N 分块的尾形状；
- 首个 tile 可预热与因 group 约束禁止预热两类场景；
- 长 K、多 buffer 循环和多 tile L0C 乒乓，用于发现跨核同步和 buffer 覆写问题。

### 11.3 回归与验收

1. 原 ASW Host UT、Kernel/ST 全部通过，tiling key 不发生变化。
2. 新 VC 的 Host UT、编译、Kernel 数值测试和压力测试通过。
3. 任意合法输入下无 GM/L1/UB/L0 越界，无 scale 错组、错 batch 或错布局。
4. 连续多轮运行无跨核死锁、事件未配平或 L1 buffer 提前覆写。
5. 性能以“Vector 反量化、Cube Mmad、A 搬运”三者尽量重叠为目标，分别记录 Vector-only、Cube-only 和端到端耗时，确认瓶颈后再调整选解模型。

## 12. 实施文件清单

后续按本文实现时，预计涉及：

1. 新增 ASW VC Host tiling `.h/.cpp`；
2. 新增 ASW VC Kernel 及 FP32 Vector 反量化头文件；
3. 在 `weight_quant_batch_matmul_v2_arch35_tiling_data.h` 尾部追加 VC 字段；
4. 在 `weight_quant_batch_matmul_v2_arch35_tiling_key.h` 增加 VC 的 mix Kernel 选择；
5. 在 `weight_quant_batch_matmul_v2.cpp` 增加 VC 模板调用；
6. 在 tiling registry 和对应 checker 中接入精确场景；
7. 新增/扩展 Host UT、Kernel/ST 和 golden 用例；
8. 如构建系统未自动扫描新增 Host 源文件，再同步更新对应 CMake 列表。

以上修改均属于后续实现工作，本文档本身不改变现有 ASW 模板。
