# QuantBatchMatMulV3 X2 Per-Group A8W4 量化算子设计

## 1. 设计依据与范围

本文同时依据两份设计：

1. 原《1952 per-group 量化总体设计》决定 A8W4 的功能语义、接口约束、batch、bias、图模式边界和性能目标。
2. 《QBMMV3_PERGROUP_A8W8_SRS》只作为 Host Tiling 约束和推导方法的参考。

两者冲突时，不能直接把 A8W8 的接口语义覆盖到 A8W4。A8W4 的 Host 和 Kernel 均可独立实现，不要求复用 A8W8 类、模板或主循环；只把 A8W8 已明确的 tiling 设计原则转换成适用于 INT4 的约束。

本期范围：

- 仅实现 A8W4：x1 为 INT8，x2 为 INT4。
- x1 仅支持 ND，且 `transpose_x1=false`。
- x2 仅支持 FRACTAL_NZ，`transpose_x2=false/true` 均支持。
- scale 为 UINT64，形状为 `[x2Batch..., ceilDiv(K,G), N]`。
- y 仅支持 FP16，不支持 INT8 输出。
- 不支持 offset 和 pertokenScale。
- 支持 x1/x2 batch 广播；scale 的 batch 前缀与 x2 相同。
- 支持可选 INT32 bias，shape 为 `[N]`；输出为 3D 时还支持 `[B,1,N]`。
- bias 按总体方案在第 0 个 group 的第一次 MMAD 中注入一次，而不是采用 A8W8 的 AIV FP32 后加方式。
- 1952 上 AIC:AIV 固定为 1:1。
- Kernel 全程使用 CMCT/AscendC 低阶 API，禁止使用 Matmul 高阶 API。

> 与旧方案相比，只替换 AIC→AIV 的接力后端：共享 UB 改为 A8W8 已落地的 GM 双槽环窗。INT32 bias 及其“第 0 组、第一次 MMAD 注入”语义保持不变。

## 2. 接口和数值语义

### 2.1 输入输出

| 角色 | dtype | 逻辑形状 | GM format | 说明 |
|---|---|---|---|---|
| x1 | INT8 | `[x1Batch..., M, K]` | ND | 激活 |
| x2 | INT4 | transB=false：`[x2Batch..., K, N]`；transB=true：`[x2Batch..., N, K]` | FRACTAL_NZ | packed INT4 weight |
| scale | UINT64 | `[x2Batch..., ceilDiv(K,G), N]` | ND | FixPipe 完整反量化参数 |
| bias（可选） | INT32 | `[N]` 或 3D 输出场景的 `[B,1,N]` | ND | 第 0 组第一次 MMAD 注入 |
| y | FLOAT16 | `[outBatch..., M, N]` | ND | 输出 |

`group_size` 解码为 `[groupSizeM, groupSizeN, groupSizeK]`，要求前两项为 1，记 `G=groupSizeK`。

约束：

- `64 <= G <= 65472`，且 `G % 64 == 0`。
- `groupCount = ceilDiv(K,G)`。
- scale 的倒数第二维为 `groupCount`，最后一维为 N。
- scale batch 前缀必须与 x2 batch 前缀相同。
- INT4 的逻辑元素数和物理字节数必须分开计算，`packedBytes = ceilDiv(logicalElements, 2)`。

### 2.2 计算公式

对第 g 个 K group：

```text
kBegin = g * G
kEnd   = min(K, kBegin + G)
C_g[m,n] = Σ(k=kBegin..kEnd-1) int32(x1[m,k]) * int32(x2[k,n])
C_0[m,n] = C_0[m,n] + bias[mappedBatch,n]       // bias 可选，只执行一次
P_g[m,n] = FixPipeDequant(C_g[m,n], scale[g,n])   // FP16
Acc[m,n] = Σ_g FP32(P_g[m,n])
Y[m,n] = FP16(Acc[m,n])
```

不同 group 使用不同 scale，因此：

- group 内的多个 baseK chunk 在同一块 INT32 L0C 中累加。
- group 结束只执行一次 FixPipe。
- group 之间禁止在整数域合并。
- bias 只在 `g=0` 的第一次 MMAD 中通过 BT 注入；后续 chunk 和后续 group 不再注入。

这里不能直接复用 A8W8 的 FP32 post-bias 逻辑：两者的 bias dtype 和数值位置不同。A8W4 独立实现 bias prologue 和 MMAD 参数。

scale 采用与 A8W8 一致的 19 位有效口径，低 13 位截位清零；golden 必须使用相同处理。

## 3. TilingKey 和调度

`GET_TPL_TILING_KEY(0, transB, TPL_WITH_BATCH, TPL_VEC_EPILOGUE_X2_PERGROUP, TPL_API_LEVEL_BASIC)`。

- `ATRANS=0`。
- `BTRANS∈{0,1}`。
- `BATCHMODE=TPL_WITH_BATCH`，无 batch 作为 batch=1 的退化情况统一处理。
- `KERNELTYPE=TPL_VEC_EPILOGUE_X2_PERGROUP=12`。
- `APILEVEL=TPL_API_LEVEL_BASIC`。
- Mix 类型为 `ASCENDC_TPL_MIX_AIC_1_1`。

Host 固定：

- `SetBlockDim(usedCoreNum)`，`usedCoreNum=aicNum=16`。
- 不使用 `min(totalTileCount,aicNum)`，避免破坏 AIC/AIV 配对。
- 设置 `SetScheduleMode(1)`，满足跨核同步调度要求。

业务核号：

```text
businessId = GetBlockIdx() / GetSubBlockNum()
```

输出 tile 空间为 `batchC × ceilDiv(M,baseM) × ceilDiv(N,baseN)`，每个业务核按 grid-stride 处理一个或多个 tile，K 轴由同一核按固定顺序完整遍历。

## 4. Host Tiling

### 4.1 TilingData

复用 `QuantBatchMatmulV3BasicAPITilingData`，不增加 A8W4 私有 tiling 结构。

| 语义 | 字段 | 规则 |
|---|---|---|
| G | `params.groupSizeK` | 64 对齐，范围 [64,65472] |
| 量化模式 | `params.x2QuantMode` | `PERGROUP_MODE` |
| 基本块 | `baseM/baseN/baseK` | baseM 为 32 倍数，baseN≤256，baseK 为 64 倍数且整除 G |
| L1 K tile | `kAL1/kBL1` | 与 group 边界对齐 |
| scale 行数 | `scaleKL1` | 固定为 4，表示每个 L1 scale 缓冲预留 4 行 |
| bias 在场标记 | `params.biasDtype` | `DT_INT32` 表示存在 |
| Cube bias | `matmulTiling.isBias` | bias 存在时为 1 |
| L0C 缓冲 | `dbL0C` | A8W8 可行域方案下恒 2，Kernel 保留防御性分支 |
| L1 缓冲 | `nBufferNum` | 2 |

字段语义已经确认与 A8W8 tiling 定义一致。A8W4 Host 按 INT4 字节数独立计算并写入相同语义的字段；A8W4 Kernel 直接消费这些下发值，不依赖 A8W8 Kernel 的内部实现。

### 4.2 Tiling 计算流程

A8W4 的 tiling 按以下顺序独立计算：

1. Checker 完成 A8W4 dtype、format、transpose、group、scale、bias 和 batch 校验。
2. 先按照通用策略得到 baseM/baseN 的候选值。
3. 根据 A8W4 UB 预算收缩 baseM，并保证 baseM 为 32 的倍数。
4. 从候选 baseK 向下搜索，同时检查 G 整除、64 对齐、L0A 和 packed INT4 L0B 容量。
5. 根据 A8W4 的字节数计算 kAL1/kBL1、stepKa/stepKb 和双缓冲深度。
6. 重新检查完整 L1 预算，包括 A、packed B、scale 和可选 INT32 bias。
7. 计算 dbL0C、tile 数、usedCoreNum、workspace 和 tiling key。
8. 将所有结果写入共享 BasicAPI tilingData。

不能先跑完 A8W8 tiling 再只把 B dtype 改成 INT4，因为 baseK、kBL1、L1 空间和 NZ 搬运粒度都会随 packed 字节数变化。

### 4.3 baseM/baseN/baseK

定义 `M0=baseM/2`：

- L1 tile 使用完整 `baseM`。
- L0A/L0C、FixPipe 和 GM 环槽一次处理一个 `M0×baseN` 半块。
- baseM 在 [32,256] 内且为 32 的倍数，可以大于实际 M；实际访问由 `mTileActual` 和每个半块的 `m0Actual` 截断。
- baseN 不大于 256，并满足 FRACTAL_NZ 和 FixPipeParameter 约束。

A8W4 的 baseK 必须同时满足：

```text
baseK % 64 == 0
G % baseK == 0
M0 * baseK <= L0A_SIZE / 2
ceilDiv(baseN * baseK, 2) <= L0B_SIZE / 2
```

最后一条是 A8W4 与 A8W8 的核心差异：INT4 L0B 单缓冲占用为 `baseN*baseK/2` 字节。baseK 搜索必须把 group 整除约束和 L0A/L0B 容量约束放在同一个候选循环中，不能先做一次折半再单独判断整除关系。

### 4.4 L1 K tile

- A/B 使用双缓冲，非全载、流式搬运。
- L1 A 单缓冲占用：`baseM*kAL1` 字节。
- L1 B 单缓冲占用：`ceilDiv(baseN*kBL1,2)` 字节，并按 DMA/NZ 要求对齐。
- `kAL1/kBL1` 优先取整数个 group；容量不足时允许取 G 的因子，但任何实际计算 chunk 不得跨 group。
- scale 使用与 A8W8 相同的固定 4 行预算和重载节奏，即 `scaleKL1=4`。
- bias 进入 L1/BT，并只服务第 0 组第一次 MMAD。其 L1 空间按实际缓冲数计入。

最终 L1 预算必须按字节重新检查：

```text
aL1Bytes     = baseM * kAL1
bL1Bytes     = ceilDiv(baseN * kBL1, 2)
scaleL1Bytes = 4 * baseN * sizeof(uint64_t)
biasL1Bytes  = hasBias ? baseN * sizeof(int32_t) * biasBufferNum : 0
totalL1Bytes = aL1Bytes * aBufferNum
             + bL1Bytes * bBufferNum
             + scaleL1Bytes * scaleBufferNum
             + biasL1Bytes
```

`scaleKL1` 固定为 4；各 bufferNum 与 `kAL1/kBL1` 的关系以最终 tiling 字段定义为准，但所有项必须显式纳入预算，不能因 A8W4 的 B 占用较小而漏算 scale/bias。

### 4.5 UB 预算

AIV 侧沿用 A8W8 GM-ring 档的固定布局：

| buffer | 字节 |
|---|---:|
| blockG（FP16） | `2*M0*baseN` |
| castTmp（FP32） | `4*M0*baseN` |
| accUB0 + accUB1（FP32） | `8*M0*baseN` |
| 合计 | `14*M0*baseN` |

A8W4 Host 初版使用保守预算 `14*M0*baseN+4*baseN`，目的是沿用已经验证过的可行域推导，不代表复用 A8W8 实现。A8W4 Kernel 实际不分配 biasU；后续只有在 Host 与 Kernel 同步修改并补齐 UT 后，才可回收这部分预算。UB 超预算时缩小 baseM，并继续保持 baseM 为 32 的倍数；不得修改用户输入的 G。

两个 accUB 分别对应一个 baseM tile 的上下两个 M0 半块。它们不是 group ping-pong buffer。

### 4.6 L0 预算

| Buffer | 单缓冲字节 | 缓冲数 | 约束 |
|---|---:|---:|---|
| L0A | `M0*baseK` | 2 | ≤32KB |
| L0B | `ceilDiv(baseN*baseK,2)` | 2 | ≤32KB |
| L0C | `M0*baseN*4` | 2 | `2*M0*baseN*4 < l0cSize` |

L0B 的 tensor 下标使用逻辑 INT4 元素，容量检查和物理地址使用字节。代码中的变量必须区分 `logicalElements`、`packedBytes` 和 `storageOffsetElements`。

### 4.7 Workspace

AIC 和 AIV 不共享片上 UB。FixPipe 输出通过每业务核私有的 GM 双槽环窗接力：

```text
ringBytesPerSlot = M0 * baseN * sizeof(half)
workspaceBytes =
    libApiWorkSpaceSize +
    usedCoreNum * 2 * ringBytesPerSlot

ringBase(businessId) =
    user1 + businessId * 2 * ringBytesPerSlot
slot(g) = g & 1
```

环窗位于框架基本 workspace 之后的 user workspace。AIC/AIV 必须使用完全相同的 businessId、slot 大小和基址公式。

## 5. Device Kernel

### 5.1 代码组织

A8W4 使用独立 Kernel 类型和独立 AIC/AIV 实现，例如：

```cpp
QbmmX2PerGroupA8W4<AicKernel, AivKernel>
```

A8W4 Kernel 自行实现：

- INT4 FRACTAL_NZ GM→L1 搬运。
- INT4 L1→L0B LoadData。
- S8S4 Mmad。
- A8W4 的 L0B/L1B 容量与偏移计算。
- tile/group/chunk 循环。
- AIC/AIV 接力和事件管理。
- INT32 bias 的 Cube 注入。
- AIV FP32 跨组累加及尾块写回。

A8W8 SRS 可以用于核对 tiling 消费顺序和硬件约束，但 A8W4 不包含、继承或实例化 A8W8 Kernel 类型。

### 5.2 AIC 循环

固定产生顺序：

```text
tile -> t(M0 half) -> group -> kChunk
```

每个 M0 半块、每个 group：

1. 根据 batch 广播结果计算 x1/x2/scale 地址。
2. 将完整 L1 tile 的 A 和 packed INT4 B 搬入 L1 ping/pong；若 `g=0` 且存在 bias，同时准备当前 N tile 的 INT32 bias。
3. 对 group 内每个 baseK chunk：
   - L1→L0A/L0B ping-pong；
   - 执行 S8S4 Mmad；
   - 第一个 chunk 初始化 L0C，其余 chunk 累加；
   - 仅 `g=0 && firstChunk` 时装载 bias BT，并设置 `cmatrixSource=true`。
4. group 完成后只等待一次 `FIX_M`。
5. 等待当前 GM ring slot 的 AIV credit。
6. 使用当前 `scale[g,nTile]` 执行 `VDEQF16` FixPipe，FP16 结果直写 ring slot。
7. 通知配对 AIV slot 数据就绪。

除 `g=0 && firstChunk` 外，`cmatrixSource=false`。若在每个 group 或每个 chunk 重复注入 bias，会造成重复累加，属于精度错误。

### 5.3 INT4 FRACTAL_NZ

禁止使用 ND 行主序公式 `kStart*N+nStart`。

地址生成必须：

1. 根据 `transpose_x2` 确定逻辑矩阵是 [K,N] 还是 [N,K]。
2. 使用 origin shape、storage shape、NZ 的 C0/N1/K1 规则计算 storage element offset。
3. 最后把逻辑 INT4 element offset 换算为 packed byte offset。

`transpose_x2=false/true` 的差异只存在于 x2 的 NZ 地址和 L0B 装载参数，不改变计算输出的 M/N/K 语义。

INT4 尾块要求：

- 不从 GM 越界读取。
- DMA 长度按 packed bytes 计算。
- K/N padding 的逻辑 INT4 值必须为 0。
- 对无法以整字节表达的边缘元素，使用安全的半字节 mask/补零。
- `LoadData` 的 step、stride 和目标 offset 均按 S8S4 硬件分形要求设置。

### 5.4 事件协议

沿用 A8W8 的 8+2 协议：

| 事件 | 作用 |
|---|---|
| `MTE1_MTE2 ↔ MTE2_MTE1` 0/1 | L1 A/B ping-pong |
| `M_MTE1 ↔ MTE1_M` 0/1 | L0A/L0B ping-pong |
| `FIX_MTE2 ↔ MTE2_FIX` 0/1 | FixPipe 与搬运互锁 |
| `FIX_M ↔ M_FIX` 0/1 | L0C 与 FixPipe；每 group 一次 |
| `VEC2CUBE={8,9}` | AIV 归还 ring slot credit |
| `CUBE2VEC={10,11}` | AIC 通知 ring slot ready |

- CrossCore mode 为 4。
- Set/Wait 必须带正确的 pipe 模板。
- 所有 event id 通过 `FetchEventID` 获取。
- AIV 在 Process 开始时预发两个 slot credit，不设“首轮免等”分支。
- AIV 归还 slot 前必须保证对该 slot 的读取完成。
- AIV 的本地 UB 流水使用显式 `MTE2_V`、`V_MTE2`、`V_MTE3`、`MTE3_V` 事件，分别保护 ring 搬入、blockG 复用、输出发布和输出缓冲回收。
- prologue/epilogue 必须成对初始化并排空所有事件。

### 5.5 AIV 流程

AIV 按与 AIC 相同的 `tile -> t -> group` 顺序消费：

1. 等待 `CUBE2VEC+slot`。
2. 将 GM ring slot 的 FP16 `P_g` 搬到 blockG。
3. Cast 为 FP32。
4. 首 group 覆盖对应 accUB，后续 group 执行 FP32 Add。
5. 确保 ring 读取结束后归还 `VEC2CUBE+slot`。
6. 两个 M0 半块的全部 group 完成后，FP32→FP16，按真实 `mActual/nActual` 写 y。

AIV 不读取 bias；bias 已包含在第 0 个 group 的 FixPipe 输出中。

## 6. Batch 和地址

x1/x2 batch 按矩阵乘广播规则映射；scale 跟随 x2 batch：

```text
x1BatchId = BroadcastMap(batchC, x1BatchShape)
x2BatchId = BroadcastMap(batchC, x2BatchShape)
scaleOffset = (x2BatchId * groupCount + g) * N + nStart
```

x1：

```text
x1Offset = x1BatchId * M * K + mStart * K + kStart
```

y：

```text
yOffset = batchC * M * N + mStart * N + nStart
```

bias 为 [N] 时所有 batch 共享：

```text
biasOffset = nStart
```

bias 为 `[B,1,N]` 时，按输出 batch 映射：

```text
biasOffset = biasBatchId * N + nStart
```

## 7. 尾块和异常处理

必须覆盖：

- M 尾块：baseM 可大于 M；上下 M0 半块分别计算 `m0Actual`，实际为 0 的半块不产生 ring 消息。
- N 尾块：scale/bias/ring/y 只处理 `nActual`；x2 NZ 搬运按 storage block 补零。
- K 尾 group：`groupK=min(G,K-g*G)`；最后 chunk 不足 baseK 时补零。
- batch 广播：左右矩阵均可有 batch，且维度可以广播。
- transB：false/true 分别验证 NZ 地址和 L0B LoadData。

Host 必须明确拒绝：

- x1 非 INT8、x2 非 INT4、scale 非 UINT64、y 非 FP16。
- x1 非 ND、x2 非 FRACTAL_NZ。
- `transpose_x1=true`。
- offset 或 pertokenScale 非空。
- G 非法、scale shape/batch 非法。
- bias 非空但不是 INT32 `[N]`，或不满足 3D 输出场景的 `[B,1,N]` 约束。
- 平台不支持 S8S4。

## 8. 精度、确定性与测试

### 8.1 精度

Golden：

1. 使用 INT32 计算每个 group 的整数 MatMul。
2. 使用与 FixPipe 一致的 UINT64 19 位 scale 口径把每组结果转为 FP16。
3. 每组 FP16 转 FP32，严格按 group 顺序累加。
4. INT32 bias 只加到第 0 个 group 的整数结果。
5. 严格按 group 顺序执行 FP32 累加，最后 Cast 为 FP16。

重点 shape：

- `G=K`、多个 group、最后一个不足 G 的 group。
- `G=64/128/256/4096`。
- `M<baseM`、仅上半块有效、上下半块均有效、M 尾块。
- N 尾块和 INT4 packed 边界。
- transB=false/true。
- x1/x2 无 batch、同 batch、单边广播和多维 batch 广播。
- bias 有/无。

### 8.2 确定性

单核按固定 tile、M0、group、chunk 顺序遍历；AIV 按相同顺序消费；同一输出元素的 FP32 group 累加顺序固定，因此相同输入应得到确定性结果。

### 8.3 性能目标

以同 shape、同环境的 per-channel A8W4 为基线：

- `G>=256`：`P_pg >= P_pc * 0.9 * (D_pc/D_pg)`。
- `G<256`：`P_pg >= P_pc * 0.7 * (D_pc/D_pg)`。

报告必须包含 `P_pc/P_pg/D_pc/D_pg/G`。Bring-up 先采用 GM 双槽环窗；共享 UB 直写只能作为后续经过真机验证的优化，不能作为当前功能方案的默认拓扑。

## 9. 图模式与总体方案保留项

图模式继续保留原总体方案的功能边界：

- Proto/IR 需要表达 x1=INT8/ND、x2=INT4/FRACTAL_NZ、scale=UINT64/ND、可选 bias=INT32/ND、y=FP16/ND。
- `transpose_x1=false`；`transpose_x2=false/true` 均需要进入格式选择和 shape 推导。
- 输出 shape 为广播 batch 前缀加 `[M,N]`。
- 静态 shape 下校验 `groupCount=ceilDiv(K,G)`、scale 的 group/N 维以及 scale 与 x2 的 batch 前缀。
- 动态 shape 下不得把未知维直接判错，完整校验在运行时 Tiling 再执行。
- `group_size` 必须显式传入，不能仅根据 scale shape 反推 G。
- offset、pertokenScale 必须未连接。

图模式的 IR/Proto 发布方式、OpSelectFormat 生效链路、图编译测试框架和 1952 端到端环境仍属于待确认项；A8W8 SRS 的“图模式暂未设计”不能解释为删除 A8W4 总体方案中的图模式需求。

两份方案的取舍汇总：

| 项目 | A8W4 最终口径 |
|---|---|
| dtype/format/transpose/batch | 保留原总体方案 |
| INT32 bias 和首组首个 MMAD 注入 | 保留原总体方案 |
| baseM 与 M0=baseM/2 的层级关系 | 参考 A8W8 tiling，A8W4 独立实现 |
| L1/L0 双缓冲和事件 | 根据 A8W4 tiling 独立实现 |
| AIC→AIV 接力 | 当前方案使用 GM 双槽环窗，但不复用 A8W8 Kernel |
| AIV FP32 跨组累加 | 两份方案一致 |
| INT4 packed/NZ/S8S4 | A8W4 专有实现 |
| 图模式边界与性能验收 | 保留原总体方案 |

## 10. 落地顺序

1. 按已经确认的 A8W8 tiling 字段语义，核对 A8W4 的 Host 下发值。
2. 按 INT4 字节数完成 A8W4 baseK、L1、L0、UB 和 workspace 容量核对。
3. 增加 A8W4 tiling UT，固定 Host→Kernel 契约。
4. 独立实现 INT4 NZ GM→L1、L1→L0B 和 S8S4 MMAD。
5. 独立实现 AIC/AIV 循环、GM 双槽事件和跨组 FP32 累加。
6. 修改 checker，把 A8W4 从 deferred 硬门改为合法组合。
7. 修改 APT/入口分发，添加 INT4 实例。
8. 增加 Kernel 编译用例和 1952 真机精度/性能用例。

当前 tiling 契约已经足够支持 Kernel 开发，不再等待 A8W8 Kernel 代码。

## 11. 当前实现状态（2026-09-28）

已完成：

- Host checker 已放开 A8W4 X2 Per-Group，并校验 FP16 输出、UINT64 scale、无 offset/pertokenScale、WeightNZ、双向 `transpose_x2`、batch 广播和 INT32 bias。
- Host tiling 已按 INT4 packed 字节数计算 baseK/L0B/L1B，固定 `scaleKL1=4`，计入 A/B/scale/bias 双缓冲预算，并分配每核 GM 双槽 workspace。
- AIC 已实现 x1 ND→NZ、x2 INT4 FRACTAL_NZ 两种转置方向搬运、L1/L0 ping-pong、K/N 尾块、首组首个 MMAD bias 注入以及 VDEQF16 FixPipe。
- AIV 已实现 GM 双槽消费、首组 FP16→FP32 直接初始化、后续 group FP32 顺序累加和 FP16 尾块写回。
- 顶层入口已增加仅限 5102、A8W4、UINT64 scale、FP16 输出、ND/NZ 的独立分发，不限制 A8W8 后续实现。
- Host UT 已覆盖两种 `transpose_x2`、K 尾组、3D bias、双向 batch 广播、6D batch 广播、baseK group 因子回退、UB 收缩及主要非法输入；INT4 WeightNZ 存储形状按 C0=64 构造，并校验 Host→Kernel 的 group/base/L1/bias/workspace 契约。

待验证/待补齐：

- 使用 1952 工具链完成 A8W4 kernel 两个 `transpose_x2` 实例的设备编译，依据编译器诊断校正低阶 API 的平台版本差异。
- 运行 Host UT；当前工作区没有可复用的构建产物，本轮只完成静态检查。
- 在真机上用 CPU golden 覆盖第 8.1 节 shape 矩阵，重点核对 INT4 NZ 地址、K 尾组补齐、3D bias 和多维 batch 广播。
- 真机验证 8+2 事件与 GM 双槽协议无死锁，并完成第 8.3 节性能验收。
- 图模式 IR/Proto 发布方式及图编译测试仍按第 9 节待确认。
