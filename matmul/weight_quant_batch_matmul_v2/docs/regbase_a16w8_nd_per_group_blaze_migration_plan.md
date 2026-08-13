# RegBase A16W8 ND Per-Group Blaze 迁移计划

## 1. 目标与范围

本迁移仅替换 Ascend 950 上 `weight_quant_batch_matmul_v2` 的 RegBase `subalg=5`、A16W8、ND、per-group 分支。Host tiling key、tiling 数据结构和对外接口保持不变。

支持域如下：

- `x`: FP16 或 BF16，ND，`transA=false`。
- `weight`: INT8，ND。
- `transB`: `false` 和 `true`。
- `antiquantScale`: 与 `x` 同类型，per-group。
- `antiquantOffset`: 可选，与 `x` 同类型。
- `bias`: 可选；FP16 激活支持 FP16 bias，BF16 激活支持 BF16 或 FP32 bias。
- `y`: 与 `x` 同类型。
- `groupSize`: 沿逻辑 K 轴分组；满足 `groupSize < K` 且为 32 的倍数，支持整组与尾组。

明确不在本分支支持：`transA=true`、weight NZ、INT4/FP4、per-channel/per-tensor、量化输出、A8 输入或非 A16 输出。这些组合继续走原分支或由 host capability 拒绝。

计算语义不变：

```text
B16[k, n] = (INT8(weight[k, n]) + offset[k / groupSize, n]) * scale[k / groupSize, n]
Y = X @ B16 + bias
```

BF16 路径保持旧实现的数值顺序：INT8 先转 FP16，再以 `CAST_RINT` 转 BF16，然后执行 BF16 offset 加法和乘法。

## 2. 迁移原则

1. Cube 计算不得使用 `matmul::MatmulImpl` 或其他 Matmul 高阶 API。
2. AIC 使用 Tensor API 显式完成 `GM->L1`、`L1->L0A/L0B/BT`、`Te::Mmad` 和 `L0C->GM`。
3. AIV 使用 Tensor API 完成 GM/UB/L1 搬运，使用独立 VF 完成 INT8 per-group 反量化。
4. Blaze 公共能力放在 ops-tensor；ops-nn 只保留 tiling 到 Blaze 参数的薄适配。
5. AIV 和 AIC 共享同一 scheduler 事件序列，不分别维护 K 循环。
6. 不改变 host tiling key 和 tiling 数据结构，以便与旧 kernel 使用同一测试输入和 tiling 结果对比。
7. Blaze 分支不构造、不传递 `TPipe`，不使用 `BufferManager`、`BufferSlot`、`asc_lock` 或任何 LOCK
   同步封装。
8. 核内和核间均保持旧 RegBase 的 Set/Wait flag 模式；固定 event ID 由组件初始化、使用并在析构时回收。

## 3. 组件划分

### 3.1 ops-tensor 公共组件

| 组件 | 职责 |
| --- | --- |
| `MatmulWithWeightQuantPerGroup` | 独立 dispatch policy，隔离 MX 等其他 weight prologue。 |
| `BlockSchedulerWeightQuantPerGroup` | 生成 M/N/K tile、AL1/BL1 装载与释放、首尾累加和输出事件。 |
| `DequantizeWeightPerGroup` | 计算 group window，执行 FP16/BF16 INT8 per-group VF。 |
| B16 UB layout | 描述 Vector 产出的 NZ/ZN 物理布局及 bank-conflict gap。 |
| `CopyUB2L1Weight16Bit` | 移除 UB gap，将 B16 tile 搬到标准 L1 NZ/ZN。 |
| `BlockMmad<MatmulWithWeightQuantPerGroup>` | 显式 Tensor API Cube 主体、bias 和输出。 |
| `GemmUniversal` specialization | MIX kernel 编排，AIV/AIC 消费同一 scheduler 事件。 |

### 3.2 ops-nn 适配组件

`weight_quant_batch_matmul_v2_reg_base_blaze.h` 只完成以下映射：

- GM 地址映射到 BlockMmad 和 prologue Params。
- `baseM/baseN/baseK`、`stepKa/stepKb` 映射到 L0/L1 tile。
- `cubeNumBlocksM/N` 和 `iterateOrder` 映射到 scheduler。
- `AL1Pingpong/BL1Pingpong` 映射到一至双缓冲。
- `kBubSize/nBubSize/groupSize` 映射到 AIV prologue。
- `matmulTiling.isBias` 映射到 bias 开关。

入口仅在 `A16 + WQBMMV2_S8 + WEIGHT_ND + subalg=5 + PER_GROUP + transA=false` 条件下选择 Blaze adapter；其他 RegBase 分支继续包含并调用旧 kernel。

## 4. Scheduler 事件模型

每个事件描述一个输出 tile 的一次 K 贡献：

```text
(mOffset, nOffset, mLength, nLength)
  -> AL1 window (aKGlobalOffset, aKLength, aKLocalOffset)
  -> BL1 window (bKGlobalOffset, bKLength, bKLocalOffset)
  -> current contribution kLength
```

关键事件字段：

- `loadA/loadB`: 当前 K 贡献是否需要装载新的 AL1/BL1。
- `releaseA/releaseB`: 当前贡献后对应 L1 window 是否结束。
- `firstContribution/finalContribution`: 控制 C 矩阵初始化、bias 和 unit flag。
- `outputEnd`: 仅最后一次 K 贡献执行 `L0C->GM`。

当 `kAL1Size != kBL1Size` 时，小窗口按大窗口的整除因子滚动。AIV 与 AIC 都调用 `Next()`，因此 BL1 buffer id、装载次数和释放次数必须逐事件一致。

## 5. AIV 反量化方案

### 5.1 双 AIV 切分

- `transB=true`: 两个 AIV 沿 N 切分，每个 AIV处理完整 BL1 K window 的一段 N。
- `transB=false`: 两个 AIV 沿 K 切分，每个 AIV处理完整 N 的一段 K。
- 空 slice 仍参与 cross-core token 交接，确保 AIC 固定等待两个 ready token，不产生分支死锁。

### 5.2 GroupWindow

对于 `[globalKOffset, globalKOffset + kLength)`，计算：

- 首个 group 索引。
- 首段长度，即从 group 中部开始时的剩余长度。
- 完整 group 数量。
- 尾段长度。

K 起点按 group 对齐时，一次搬入全部 scale/offset 后批量计算。K 起点不对齐时，按首段、完整组、尾段逐组复用同一个 scale/offset UB buffer，避免为跨 group window 额外扩大 UB。

每个 UB 输入槽和输出槽保持旧实现的核内事件闭环：

```text
MTE2 input:  Wait(V_MTE2) -> GM->UB -> Set/Wait(MTE2_V) -> VF -> Set(V_MTE2)
MTE3 output: Wait(MTE3_V) -> VF -> Set/Wait(V_MTE3) -> UB->L1 -> Set(MTE3_V)
```

跨 group 的非对齐窗口每段分别执行一次输入闭环；raw weight 仅首段搬入，后续段只更新 scale/offset，
但必须在前一段 VF 发出 `V_MTE2` 后才能覆盖 scale/offset。输出槽在整个 window 的 VF 完成后统一交给 MTE3。

### 5.3 UB 物理布局

`transB=false` 产出 NZ：

```text
shape  = ((16, ceil(N/16)), (1, K))
stride = ((1, (align16(K)+1)*16), (16, 16))
```

`transB=true` 产出 ZN：

```text
shape  = ((16, ceil(K/16)), (1, N))
stride = ((1, (align16(N)+1)*16), (16, 16))
```

额外的一个 32-byte block 用于规避 Vector 连续写 bank conflict；`CopyUB2L1Weight16Bit` 搬入 L1 时去掉该 gap。

## 6. AIC Cube 方案

每个 scheduler 事件按以下次序执行：

1. `loadA=true` 时以 `CopyGM2L1` 装载 A tile。
2. `loadBias=true` 时装载当前 N tile 的 bias；单 bias 槽串行复用，避免扩大旧 tiling 的 L1 上界。
3. `loadB=true` 时等待两个 AIV 的 B16 ready token。
4. 按 `baseK` 循环：
   - `CopyL12L0A`。
   - `CopyL12L0B`。
   - 首次贡献且有 bias 时执行 `CopyL12BT`。
   - 调用 `Te::Mmad`，首个无 bias 贡献初始化 C，最后贡献设置 final accumulation。
5. `releaseB=true` 时向两个 AIV 发送 free token。
6. `outputEnd=true` 时通过 `CopyL0C2GM` 写回输出。

Kernel 构造时开启 `SetMMLayoutTransform(true)`，析构时恢复为 `false`。

AIC 核内同步使用固定 event ID，不依赖动态事件分配：

- AL1：初始化 `MTE1_MTE2` 0/1；装载前 wait，`GM->L1` 后 set/wait `MTE2_MTE1`，最后一次
  `L1->L0A` 后 set `MTE1_MTE2`。
- Bias L1：使用 `MTE1_MTE2/MTE2_MTE1` event 4，生命周期与 AL1 相同。
- L0A/L0B：MTE1 使用 event 0/1，M 完成通知使用 `M_MTE1` event 4/5；每次复用前等待 M 释放，
  L1 搬入后 set/wait `MTE1_M`，MMAD 后 set `M_MTE1`。
- L0C：使用 event 0；新输出 tile 前 wait `FIX_M`，最终 MMAD 后 set/wait `M_FIX`，Fixpipe 完成后
  set `FIX_M`。
- 构造时预置上述可复用 token，析构时逐个 wait，确保没有事件遗留到下一个算子。

## 7. Cross-Core 协议

协议沿用 RegBase MIX 语义：

- AIV 等待 `AIC_FREE_FLAG=2`，完成 UB->L1 后发送 `AIV_READY_FLAG=1`。
- AIC 各等待两个 ready token，完成当前 BL1 window 的最后一次消费后发送两个 free token。
- 第二个 AIV 使用 `flag + 16` 对应的 cross-core flag 空间。
- AIC 启动时按 BL1 buffer 数投放初始 free token；AIV 析构前回收末尾 free token，保证生命周期闭合。

必须验证单/双 BL1 buffer、空 AIV slice、K 尾块和多个输出 tile 下 token 数完全配对。

## 8. 开发步骤与完成标准

1. 新增 policy、布局、UB->L1 copy 和 group VF，并完成正向模板实例化。
2. 新增 scheduler，覆盖相等和不相等的 AL1/BL1 K window。
3. 新增 Tensor API BlockMmad，静态检查目标文件中不存在 Matmul 高阶 API、`TPipe` 和 LOCK API。
4. 新增 MIX kernel specialization，AIV/AIC 使用同一事件循环。
5. 新增 ops-nn adapter 和条件分派，不改变 host tiling key/data。
6. Ascend 950 编译 FP16/BF16、两种 `transB`、offset 开关和三类 bias 实例。
7. 在设备上执行精度矩阵；所有用例与 CPU golden 比较，并保留最大绝对误差、最大相对误差和失败位置。
8. 执行原 RegBase 相邻分支回归，确认 INT4/FP4、per-channel 和 n-first 分支未受影响。

## 9. 精度验证矩阵

最小验收矩阵落在
`tests/st/arch35/ttk_kernel_weight_quant_batch_matmul_v2_blaze_st.csv`，组合如下：

| 类型 | transB | offset | bias | M/K/N | groupSize | 目的 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 | false | 无 | 无 | 17/256/80 | 64 | M/N 尾块和常用 group。 |
| FP16 | false | 有 | FP16 | 31/320/65 | 96 | 非 2 次幂 group、K 尾组和 bias。 |
| FP16 | true | 无 | FP16 | 19/288/73 | 128 | DN weight/scale 和 N 尾块。 |
| FP16 | true | 有 | 无 | 7/160/47 | 32 | 最小合法 group 和 offset。 |
| BF16 | false | 无 | BF16 | 21/224/79 | 64 | BF16 转换顺序和同类型 bias。 |
| BF16 | true | 有 | FP32 | 23/1024/81 | 96 | 多 K window、跨 group 起点和 FP32 bias。 |
| FP16 | false | 有 | 无 | 9/544/33 | 256 | 大 group 与 K 尾组。 |

执行后必须从日志确认所有用例的 tiling key 均为 RegBase `subalg=5`。其中 BF16/transB/K=1024/group=96
用例用于促成 BL1 K 起点落在 group 中部；若实际 tiling 未形成该窗口，需依据导出的 `kBL1Size` 增补一条定向 shape，
直到 GroupWindow 的首段、完整组和尾段三者同时被覆盖。

精度门限沿用算子现有标准；FP16/BF16 至少满足当前 ST 的 `atol=1e-3, rtol=1e-3`，若大 K 累加用例采用仓内动态门限，则以同一 golden 和同一门限对比旧、新 kernel。

## 10. 风险与回退

- 自定义 B16 UB 布局错误会表现为每 16 个 K/N 元素周期性错位，必须用小尺寸递增数据单独验证 UB->L1。
- cross-core token 不配对会表现为仅单缓冲、空 slice 或尾 tile 卡死，必须为这些组合设置超时。
- GroupWindow 错误会只影响跨 group 的 K window，应使用每组明显不同的 scale/offset 定位。
- BF16 转换顺序变化会产生稳定的 1 ULP 差异，必须与旧 VF 的 INT8->FP16->BF16 顺序一致。
- 若 Blaze 分支验证失败，可在入口条件分派处临时回退旧 `WeightQuantBatchMatmulV2RegBaseKernel`；host tiling 无需回退。

## 11. 当前验证状态

- 专用 ST CSV 已通过 TTK 静态校验：7 total，7 valid，0 invalid。
- Set/Wait 重构后，FP16/BF16、ND/DN、offset 和合法 bias 模板的 Blaze adapter device-only codegen 已重新通过。
- Set/Wait 重构前，ops-nn adapter、Blaze 分支和旧分支 fallback 的联合 codegen，以及两轮 MIX cross-core
  握手探针曾通过；由于入口签名和 flag ID 已调整，这两项必须在正式构建/TTK 中重新取证，旧证据不作为最终门禁结论。
- 真机精度仍为 unknown：当前环境的 TTK 多进程通信端点被执行沙箱拒绝，尚未产生结果 CSV；不得据此宣称精度通过或失败。
- `ops_st_test.sh` 默认 `-b=release`。运行 G3 前必须先安装当前源码构建的本地 OPP，或改用绑定当前源码的 custom OPP 动态编译，否则会误测系统旧发布 kernel。
