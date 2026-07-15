# 代码概要

算子: DynamicQuantUpdateScatter | 功能: 对更新行执行可选 smooth、逐行动态 INT8 量化，并按 indices 将量化值及 scale 散写回变量 | 侧别: 混合（Tiling + Kernel）

## 文件范围与侧别识别

为缩短后续表格，本文使用以下路径别名：

| 别名 | 文件 | 侧别证据 |
|------|------|----------|
| `HOST` | `quant/dynamic_quant_update_scatter/op_host/dynamic_quant_update_scatter_tiling_arch35.cpp` | 使用 `gert::TilingContext`、`PlatformAscendC`、`GetTilingData`，属于 Tiling 侧 |
| `HOST_H` | `quant/dynamic_quant_update_scatter/op_host/dynamic_quant_update_scatter_tiling_arch35.h` | 声明 Tiling 入口并包含共享 TilingData，属于 Tiling 侧接口 |
| `KENTRY` | `quant/dynamic_quant_update_scatter/op_kernel/arch35/dynamic_quant_update_scatter.cpp` | `__global__ __aicore__` Kernel 入口、`KERNEL_TYPE_AIV_ONLY`，属于 Kernel 侧 |
| `KERNEL` | `quant/dynamic_quant_update_scatter/op_kernel/arch35/dynamic_quant_update_scatter_regbase.h` | 使用 `AscendC::`、`MicroAPI`、`TPipe::InitBuffer`，属于 Kernel 侧 |
| `TDATA` | `quant/dynamic_quant_update_scatter/op_kernel/arch35/dynamic_quant_update_scatter_tiling_data.h` | Host 到 Kernel 的 POD TilingData 契约，属于跨侧桥接文件 |
| `KCMAKE` | `quant/dynamic_quant_update_scatter/op_kernel/CMakeLists.txt` | 构建路由；将 arch35 Kernel 仅编入 `ascend950`，不属于计算侧 |

结论为“混合侧”：目标文件集同时包含 Host Tiling 与 AI Core Kernel；不能仅按其中一个文件判为单侧。

## 代码脉络

**入口**:

- Host 总入口为共享文件 `dynamic_quant_update_scatter_tiling.cpp:751` 的 `TilingForDynamicQuantUpdateScatter`。`TilingPrepareForDynamicQuantUpdateScatter` 在 `dynamic_quant_update_scatter_tiling.cpp:788` 通过 `IsRegbaseSocVersion` 设置 `compileInfo.isRegbase`；当其为真时，`dynamic_quant_update_scatter_tiling.cpp:757-759` 调用 `Tiling4DynamicQuantUpdateScatterRegbase`。
- arch35 Tiling 入口为 `HOST:364` 的 `Tiling4DynamicQuantUpdateScatterRegbase`，依次执行平台信息读取、输入/属性校验、shape 关系校验和 TilingData 填充。
- Kernel 入口为 `KENTRY:23` 导出的 `dynamic_quant_update_scatter`。`KCMAKE:16-20` 仅对 `ascend950` 编译该入口，并关闭自动同步；入口在 `KENTRY:34` 解包 TilingData，再按 `smoothScales` 是否为空实例化模板 Kernel。

**数据流**:

`var(int8)/var_scale(float)/indices(int32|int64)/updates(fp16|bf16)/smooth_scales(可选)`
→ Host 将任意 rank 的 inner-axis 布局合并为 `[B,H,U,tail]`
→ 将完整 `(B,H,U)` group 分配给 AIV core，并计算长度为 `D=updates.shape[-1]` 的 UB tile
→ Kernel 用 `DataCopyPad` 将一段 updates（及可选 smooth）搬入 UB
→ 第一遍转 FP32、可选相乘、取绝对值并归约 `amax`
→ 生成 `scale=amax/127` 和 `multiplier=127/max(amax,1e-12)`
→ 第二遍重新搬入、可选 smooth、量化到 INT8
→ 根据 indices 计算目标 GM offset
→ INT8 行写入 `var` 对应位置，FP32 scale 写入 `var_scale` 对应行。

**计算核心**: `KERNEL:72` 的 `ProcessSegment`。外层 `Process` 按 core 遍历完整 scatter group，每个 group 包含 `quantReptNum=Q` 个量化行；每行先遍历全部 UB tile 求 `amax`，再遍历全部 UB tile 做量化和写回。

**分支覆盖**:

| 分支条件 | 位置(文件:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-------------|---------|---------|----------|
| `compileInfo->isRegbase` | `dynamic_quant_update_scatter_tiling.cpp:757` | RegBase SoC（本路径为 Ascend950/DAV_3510） | 从共享 Tiling 回调路由到 arch35 Tiling | `IsRegbaseSocVersion`、Tiling 回调 |
| `context == nullptr` | `HOST:366` | Host 上下文非法 | 直接返回失败 | 无 |
| optional smooth shape/desc 存在 | `HOST:202-208,227-233` | 提供 `smooth_scales` | 记录 shape、校验 dtype/长度，并将 UB 每元素预算增加一个 B16 输入 | `GetOptionalInputShape/Desc` |
| `tileElements == 0` | `HOST:312-314` | 扣除 16 KiB 预留后不足一个完整 64-lane tile | 回退到 `min(D,64)`，随后向 64 对齐 | `CeilAlign` |
| Kernel 必需指针为空 | `KENTRY:30` | `var/varScale/indices/updates/tiling` 任一为空 | Kernel 提前返回 | 无 |
| `smoothScales == nullptr` | `KENTRY:35-42` | 可选 smooth 未提供/已提供 | 编译时实例化 `HasSmoothScales=false/true` 两条路径 | 模板分发 |
| `blockIdx_ >= coreNum` | `KERNEL:57` | 启动 block 数超过 Tiling 使用核数 | 当前 block 不处理数据 | `GetBlockIdx` |
| 最后一个 core | `KERNEL:61-62` | `blockIdx_ == coreNum-1` | 使用 `lastCoreBsNum`，其余使用 `eachCoreBsNum` | 无 |
| `indicesShapeRank == 2` | `KERNEL:108-113` | indices 为 `[B,2]` | 同时读取目标 batch 和 scatter-axis 起点；rank 1 只读取 axis，batch 保持原 batch | `GlobalTensor::GetValue` |
| `if constexpr (HasSmoothScales)` | `KERNEL:41-49,129-133,156-164,188-193,204-206,258-267,292-297,309-311` | smooth 模板参数为真 | 初始化/搬运 smooth，并在归约和量化两遍中执行 `updates*smooth` | `InitBuffer`、`DataCopyPad`、`Mul`、队列 API |
| 每个 tile 的尾部 | `KERNEL:80-83,89-93,123-127` | `D` 不能整除 `innerLoopEle` 或 DMA block 元素数 | `count=min(tile,D-offset)`，精确字节搬运并用零补齐输入 UB，寄存器计算用 mask | `DataCopyPad`、`UpdateMask` |

**关键变量流转**:

| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|----------|
| `axis` | 属性 `axis` | 确定散写维和 4D 合并边界 | `GetAndCheckAttributes` 归一化 → `MergeTo4D` → `updateAxisShape/dataAxisShape` |
| `D` / `originalLastDim` | `updates.shape[-1]` | 单个动态量化行长度 | Host 校验 → `varOrigLastDimSize` → Kernel `rowLength` |
| `Q` / `quantReptNum` | `updates4d.tail / D` | 每个 `(B,H,U)` group 内的量化行数 | `HOST:297` → TilingData → `Process:64-66` |
| `G` / `totalGroups` | `(updatesElements/D)/Q = B*H*U` | 多核分配的不可拆分工作单元数 | `HOST:298-306` → `eachCoreBsNum/lastCoreBsNum` → Kernel group 循环 |
| `tileElements` | UB 容量、dtype、是否 smooth、D | 一次 GM↔UB 与寄存器循环处理的元素数 | `HOST:308-318` → `innerLoopEle` → `InitBuffer/ProcessSegment` |
| `amax` | 第一遍 FP32 归约 | 量化 scale 与乘数 | `InitMaxValue` → 各 tile `AccumulateMax` → `FinalizeScale` |
| `outputOffset` | segment 坐标、indices、var 合并 shape | INT8 行目标地址 | `GetOutputOffset` → `CopyOut`，同时 `/D` 得到 scale 行地址 |

**核心 API**: `PlatformAscendC::GetCoreNumAiv/GetCoreMemSize`、`GetTilingData`、`SetBlockDim`、`SetTilingKey`、`TPipe::InitBuffer`、`DataCopyPad`、`AllocTensor/EnQue/DeQue/FreeTensor`、MicroAPI `DataCopy/Cast/Mul/Abs/Max/ReduceMax/Div`、`SetFlag/WaitFlag`。

**输出**: `KERNEL:318` 将量化 INT8 写到由输入 `var` 地址绑定的 `varGm_`；`KERNEL:248` 将 scale 写到由输入 `varScale` 地址绑定的 `varScaleGm_`。入口形式参数 `varOut`、`varScaleOut`、`workSpace` 在 `KENTRY:23-44` 内没有被引用；本实现的可见写回行为是原地更新前两个输入 GM 地址。队列数据交接使用 `EnQue/DeQue`，scale 的 Vector↔MTE3 交接使用 `SetFlag/WaitFlag`。

## 算子业务语义（Kernel 侧）

**数学运算**:

对每个由 `(batch, head, update-axis, quant-row)` 确定、长度为 `D` 的 updates 行，令：

```text
v[j] = float(updates[j])                                  # 无 smooth
v[j] = float(updates[j]) * float(smooth_scales[j])        # 有 smooth
amax = max_j(abs(v[j]))
scale = amax / 127
multiplier = 127 / max(amax, 1e-12)
q[j] = int8_cast(rint(v[j] * multiplier))
```

`q` 散写到 `var`，`scale` 写到对应的 `var_scale` 行。`amax=0` 时 scale 为 0，分母由 epsilon 防止除零；零输入乘以有限 multiplier 后仍量化为 0。

**输入输出**: 4 个必选输入 + 1 个可选输入 → 2 个逻辑输出。`var`/`var_scale` 是被更新的 INT8 数据与 FP32 scale，`indices` 指定目标 batch/axis，`updates` 是 B16 待量化数据，`smooth_scales` 是按原始最后一维广播的可选 B16 平滑系数。Kernel 源码实际原地写入输入 `var`/`varScale` 地址。

**计算模式**: Multi-Step Vector Decomposition。证据为 `TBuf<VECCALC>` (`KERNEL:342`) 配合多步 MicroAPI 链：B16→FP32、可选 Mul、Abs/Max/ReduceMax、Div，再执行 Mul 和多级 Cast。代码还使用 `if constexpr` 对 smooth 路径做编译期特化，但按指南的模式优先级，主要模式先命中 Multi-Step Vector Decomposition。

**同步契约**:

- `EnQue/DeQue` (`KERNEL:128/132/154/157/256/259/307/316`)：MTE2 搬入、Vector 计算和 MTE3 搬出的队列阶段交接。
- `LocalMemBar<VEC_STORE,VEC_LOAD>` (`KERNEL:148/200/237`)：同核 Vector 对 scale TBuf 先写后读的可见性屏障。
- `SetFlag/WaitFlag<V_MTE3>` 与 `<MTE3_V>` (`KERNEL:244-251`)：scale TBuf 在 Vector 与 MTE3 间的手动事件同步；`AUTO_SYNC false` 由 `KCMAKE:19` 和 `scripts/kernel/binary_config/ascendc_config.json:490` 共同确认。
- 无 `CrossCoreSetFlag/WaitFlag`、`SyncAll`：每个完整 group 只归属一个 core，源码中没有跨核归约或跨核同步。

### 分支业务含义

| 分支条件 | 位置(文件:行) | 业务含义 | 处理逻辑 |
|---------|-------------|---------|---------|
| `HasSmoothScales` | `KENTRY:35-42`、`KERNEL:41` 等 | 是否先对 updates 做逐元素平滑缩放 | 编译出无 smooth 与有 smooth 两个 Kernel 模板实例，避免运行时内层判断 |
| `indicesShapeRank == 2` | `KERNEL:108` | rank 1 只重定位 axis；rank 2 同时重定位 batch 和 axis | rank 2 读取 `[target_batch,target_axis]`，rank 1 使用当前 update batch 和 `indices[b]` |
| `blockIdx_ == coreNum-1` | `KERNEL:62` | 尾核承担不足一个均匀分块的剩余 group | 使用 `lastCoreBsNum` |
| `count < tileElements` | `KERNEL:80-93` | 最后一个不完整 UB tile | 精确字节 DMA、右侧补零、寄存器 mask 限定有效元素 |

### 模板参数语义

| 参数 | 取值 | 业务含义 |
|------|------|---------|
| `IndicesType` | 构建系统提供的 `DTYPE_INDICES`：`int32_t` 或 `int64_t` | indices 元素精度；Host 在 `HOST:220-224` 限定为 INT32/INT64 |
| `UpdatesType` | 构建系统提供的 `DTYPE_UPDATES`：`half` 或 `bfloat16_t` | updates 和 smooth 的 B16 精度；内部统一转 FP32 计算 |
| `HasSmoothScales` | `false` / `true` | 是否分配 smooth 队列并在两遍中执行逐元素 smooth 乘法 |

## Tiling 业务语义（Tiling 侧）

**切分策略**: 按完整 scatter group 均分到 AIV。一个 group 是固定 `(B,H,U)`、包含全部 `Q` 个量化行的工作单元；不会把同一 group 的 Q 行拆给不同 core。此粒度由 `HOST:302-306` 和 `KERNEL:63-67` 共同证明。

**Buffer 策略**: 单缓冲。`BUFFER_NUM=1` (`KERNEL:20`)；Host 为每元素预算 `2B updates + 1B output + 可选 2B smooth`，预留 16 KiB 后按 64 个 FP32 lane 对齐确定 `innerLoopEle`。scale 使用独立 32B TBuf。

**TilingKey 轴**: 只有固定值 `100` (`HOST:47,354`)，表示 Ascend950 RegBase 算法路径；dtype 由构建时 `DTYPE_INDICES/DTYPE_UPDATES` 模板宏路由，smooth 由 Kernel 入参是否为空路由，均不是 TilingKey 轴。

### 校验策略

| 校验条件 | 位置(文件:行) | 数学不变量/防护语义 |
|---------|-------------|--------------------|
| `lhs<0 || rhs<0` | `HOST:79` | shape 乘法只接受非负因子 |
| `rhs > INT64_MAX/lhs` | `HOST:82` | shape 元素数乘法不得溢出 INT64 |
| `dim<=0 || SafeMul失败` | `HOST:94` | 所有输入维度必须为正，元素总数可表示 |
| `rank<3 || axis<=0 || axis>=rank-1` | `HOST:104` | scatter axis 必须是至少 3D tensor 的内部维，不能是 batch 或最后一维 |
| 合并维度乘法失败/结果非正 | `HOST:112-126` | 合并后的 `[B,H,U,tail]` 每一维为正且不溢出 |
| `coreNum<=0 || ubSize<=16KiB` | `HOST:138` | 至少有一个 AIV，且 UB 大于固定预留空间 |
| `reduce` 不属于 `update/none/空串` | `HOST:152` | 仅支持覆盖式更新语义 |
| 归一化后 `axis<=0 || axis>=rank-1` | `HOST:159` | axis 必须位于内部维 |
| `rank(var) != rank(updates)` | `HOST:181` | var 与 updates 必须能在同一 axis 规则下合并 |
| 属性校验失败 | `HOST:184` | reduce/axis 契约成立后才继续 shape 计算 |
| indices rank 不是 1 或 2 | `HOST:188` | 仅支持 axis-only 或 `[batch,axis]` 两种索引拓扑 |
| rank-2 indices 的末维不为 2 | `HOST:190` | 每个 rank-2 索引必须恰含 batch 和 axis 两个坐标 |
| 任一必选 shape 非正或元素数溢出 | `HOST:194-199` | GM 长度与后续乘除公式有效 |
| smooth shape 非正或溢出 | `HOST:205` | optional smooth GM 长度有效 |
| dtype 组合不支持 | `HOST:220-224` | `var=int8,var_scale=float,indices=int32|int64,updates=fp16|bf16` |
| smooth dtype 与 updates 不同 | `HOST:230` | 两者共用同一 `UpdatesType` 模板和搬运/转换路径 |
| `rank(var_scale) != rank(var)` | `HOST:240` | scale tensor 与 var 的行布局同 rank |
| var_scale 除末维外与 var 不同 | `HOST:244` | 每个量化行精确对应一个 scale |
| `var_scale.shape[-1] != 1` | `HOST:248` | scale 最后维为单值 |
| updates 的非 batch、非 scatter 维与 var 不同 | `HOST:256` | head/tail 坐标可直接映射到 var |
| 任一 shape 无法合并到 4D | `HOST:261` | 4D offset 公式有效且不溢出 |
| updates batch 不等于 indices 第一维或大于 var batch | `HOST:265-268` | 每个 update batch 有一个索引，且默认 batch 范围不超过 var |
| updates 与 var 的 merged head/tail 不同 | `HOST:269` | 非 scatter 区域布局一致 |
| `updates4d.axis > var4d.axis` | `HOST:272` | 连续 U 个更新位置不超过 scatter 轴的静态长度上限 |
| `D<=0 || updates4d.tail % D != 0` | `HOST:275` | merged tail 可分成整数个长度 D 的量化行 |
| `var4d.tail % 32 != 0` | `HOST:278` | INT8 merged tail 满足 32B block 对齐 |
| `varElements%D != 0` 或 scale 行数不等于 `varElements/D` | `HOST:281-284` | 每个 var 量化行有且只有一个 scale |
| smooth 不是 rank 1 或元素数不等于 D | `HOST:286-290` | smooth 对每个原始最后维元素一一对应并在所有行广播 |
| `Q<=0`、segment 非正或不能被 Q 整除 | `HOST:299` | segment 可组成完整 `(B,H,U)` group |
| `tileElements<=0` | `HOST:317` | UB 至少可承载一个向量 tile |
| TilingData 清零失败 | `HOST:322` | 未赋值兼容字段保持确定的零值 |
| 三阶段子过程失败 | `HOST:371-377` | 平台、输入及 shape 关系均成功后才生成 TilingData |

此外，`OP_CHECK_NULL_WITH_CONTEXT` 在 `HOST:132,148,150,157,171-174,214-217,229,321,351` 检查平台、属性、shape、desc、TilingData 与 workspace 指针。Kernel 入口在 `KENTRY:30` 检查必需 GM/tiling 指针。indices 的具体数值仅在 Kernel 运行时读取；目标 Host 文件中未出现对 index 值范围的校验。

### 切分变量语义

| 变量 | 公式 | 业务含义 |
|------|------|---------|
| `D` | `updatesShape[-1]` | 一次动态量化归约的行长度 |
| `Q` / `quantReptNum` | `updates4d.tail / D` | merged tail 中包含的原始最后维行数 |
| `totalSegments` | `updatesElements / D` | 全部待量化行数，即 `B*H*U*Q` |
| `totalGroups` | `totalSegments / Q` | 完整 scatter group 数，即 `B*H*U` |
| `eachCoreGroups` | `ceil(totalGroups / platformAivNum)` | 普通 core 分到的完整 group 数 |
| `usedCoreNum` | `ceil(totalGroups / eachCoreGroups)` | 实际启用 AIV 数，并同时设置为 blockDim |
| `lastCoreGroups` | `totalGroups - eachCoreGroups*(usedCoreNum-1)` | 尾核 group 数 |
| `ubBytesPerElement` | `2 + 1 + (hasSmooth ? 2 : 0)` | updates、INT8 output 和 optional smooth 的 UB 每元素预算；updates dtype 已限定为 B16 |
| `tileElements` | `align64(min(D, floor64((UB-16KiB)/ubBytesPerElement)))` | 单次 UB tile 长度；不足 64 时先回退再向 64 对齐 |
| `innerLoopTimes` | `ceil(D/tileElements)` | 单行每一遍的 UB tile 次数；Kernel 直接按 offset 循环，未读取该兼容字段 |
| `innerLoopTail` | `D % tileElements` | 单行尾 tile 元素数；Kernel 直接计算 `min`，未读取该兼容字段 |

### Buffer 规划与 Workspace

| 项目 | 公式/值 | 语义 |
|------|---------|------|
| UB 预留 | 16 KiB | 从平台返回的 UB 中扣除，给运行时/对齐开销留余量 |
| updates queue | `1 * tileElements * 2B` | 单缓冲 B16 updates |
| smooth queue | `1 * tileElements * 2B`（仅 smooth） | 单缓冲 B16 smooth |
| output queue | `1 * tileElements * 1B` | 单缓冲 INT8 量化结果 |
| scale TBuf | 32B | 保存 `amax/scale` 与 multiplier，满足 block 对齐 |
| workspace | 32 MiB (`HOST:46,352`) | Host 固定申报；`KENTRY` 的 `workSpace` 参数未被 Kernel 使用，源码中没有可追溯的中间结果公式 |

### TilingKey 语义

| 轴 | 取值 | 业务含义 |
|----|------|---------|
| 算法/架构路径 | `100` | Ascend950 native RegBase 两遍动态量化散写实现；当前 arch35 Tiling 不再细分其他 key |

## 变量溯源

| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| `TilingInputs::{varShape,varScaleShape,indicesShape,updatesShape}` | `HOST:57-60` | `HOST:176-179` 取 OriginShape 并去 scalar 化 | `HOST:171-174,181,188-199,237-284` | 外部输入 shape |
| `TilingInputs::smoothScalesShape/hasSmoothScales` | `HOST:61,74` | 默认 false；`HOST:202-208` optional 存在时赋 shape/true | `HOST:205,227-233,285-290` | 可选外部输入 |
| `TilingInputs::{var4d,updates4d}` | `HOST:62-63` | `HOST:261-263` 由 `MergeTo4D` 计算 | `HOST:265-280` | 外部 shape 派生 |
| `TilingInputs::*Elements` | `HOST:64-68` | `HOST:194-197`，smooth 在 `HOST:205` | `ShapeSize` 的正维/溢出校验 `HOST:89-99` | 外部 shape 派生 |
| `originalLastDim` | `HOST:69` | `HOST:201` | `HOST:275,281-290` | 外部 shape 派生 |
| `indicesRank` | `HOST:70` | `HOST:187` | `HOST:188-192` | 外部 shape 派生 |
| `coreNum` | `HOST:71` | `HOST:134` 调用 `GetCoreNumAiv` | `HOST:138-141` | 硬件配置 |
| `ubSize` | `HOST:72` | `HOST:135-137` 调用 `GetCoreMemSize(UB)` | `HOST:138-141` | 硬件配置 |
| `updateDtypeSize` | `HOST:73` | `HOST:225` 调用 `GetSizeByDataType` | dtype 组合 `HOST:220-224` | 外部 dtype 派生 |
| `tiling_` | `KERNEL:348`，默认 `nullptr` | `KERNEL:35` | 入口 tiling 指针 `KENTRY:30`；各字段由 Host 校验后写入 | TilingData 传递 |
| `blockIdx_` | `KERNEL:349`，默认 0 | `KERNEL:36` 调用 `GetBlockIdx` | `KERNEL:57` 与 `tiling_->coreNum` 比较 | 硬件运行时 |
| `pipe_` | `KERNEL:338` | `KERNEL:47-52` 初始化 3 个 queue + 1 个 TBuf | tile 由 Host `HOST:308-318` 约束 | Kernel 本地资源 |
| `updatesQueue_` | `KERNEL:339` | `KERNEL:47`，单缓冲、`tile*2B` | 使用点成对 `Alloc/EnQue/DeQue/Free`：`KERNEL:122-128,154,203,256,308` | UB Buffer |
| `smoothScalesQueue_` | `KERNEL:340` | `KERNEL:49`，仅模板 true 初始化 | 所有使用均受 `if constexpr(HasSmoothScales)` 防护 | UB Buffer |
| `outputQueue_` | `KERNEL:341` | `KERNEL:51`，单缓冲、`tile*1B` | `KERNEL:261,307,316,319` 成对管理 | UB Buffer |
| `scaleBuffer_` | `KERNEL:342` | `KERNEL:52` 固定 32B | `LocalMemBar` 与 HardEvent：`KERNEL:148,200,237,244-251` | UB TBuf |
| `varGm_` | `KERNEL:343` | `KERNEL:37` 绑定输入 `var`，长度 `varElements` | Host shape/dtype `HOST:194,220,261-284` | 外部输入 GM / 原地输出 |
| `varScaleGm_` | `KERNEL:344` | `KERNEL:38` 绑定输入 `varScale` | Host shape/dtype `HOST:194-196,220,237-250,281-284` | 外部输入 GM / 原地输出 |
| `indicesGm_` | `KERNEL:345` | `KERNEL:39` 绑定输入 indices | rank/dtype/shape `HOST:187-199,218-224,265-268`；具体 index 值未在 Host 校验 | 外部输入 GM |
| `updatesGm_` | `KERNEL:346` | `KERNEL:40` 绑定输入 updates | shape/dtype/关系 `HOST:181,194-225,252-280` | 外部输入 GM |
| `smoothScalesGm_` | `KERNEL:347` | `KERNEL:42-43`，仅模板 true | `HOST:205,227-233,285-290` | 可选外部输入 GM |

> 来源类型判定：Kernel 读取的 `tiling_->*` 均由 Host Tiling 传递；平台核数/UB 来自硬件接口；`constexpr/static constexpr` 为编译期常量；shape、dtype、attributes 和 GM tensor 为外部输入。

## 函数清单

| 函数 | 完整签名 | 行范围 | 角色 |
|------|----------|--------|------|
| `SafeMul` | `bool SafeMul(int64_t lhs, int64_t rhs, int64_t& result)` | `HOST:77-87` | 辅助：正整数安全乘法 |
| `ShapeSize` | `bool ShapeSize(const gert::Shape& shape, int64_t& size)` | `HOST:89-99` | 辅助：校验并计算元素数 |
| `MergeTo4D` | `bool MergeTo4D(const gert::Shape& shape, int64_t axis, Shape4D& merged)` | `HOST:101-127` | 辅助：将任意 rank 合并为 `[B,H,U,tail]` |
| `GetPlatformInfo` | `ge::graphStatus GetPlatformInfo(const gert::TilingContext* context, TilingInputs& inputs)` | `HOST:129-143` | Tiling：读取 AIV/UB |
| `GetAndCheckAttributes` | `ge::graphStatus GetAndCheckAttributes(const gert::TilingContext* context, int64_t rank, int64_t& axis)` | `HOST:145-163` | Tiling：校验 reduce/axis |
| `GetShapesAndDtypes` | `ge::graphStatus GetShapesAndDtypes(const gert::TilingContext* context, TilingInputs& inputs, int64_t& axis)` | `HOST:165-235` | Tiling：读取并校验基础 shape/dtype |
| `CheckShapeRelations` | `ge::graphStatus CheckShapeRelations(const gert::TilingContext* context, TilingInputs& inputs, int64_t axis)` | `HOST:237-293` | Tiling：校验 tensor 间数学关系 |
| `FillTilingData` | `ge::graphStatus FillTilingData(gert::TilingContext* context, const TilingInputs& inputs)` | `HOST:295-361` | Tiling：多核/UB 规划、TilingData 写入 |
| `Tiling4DynamicQuantUpdateScatterRegbase` | `ge::graphStatus Tiling4DynamicQuantUpdateScatterRegbase(gert::TilingContext* context)` | `HOST:364-379`；声明 `HOST_H:24` | arch35 Tiling 入口 |
| `dynamic_quant_update_scatter` | `extern "C" __global__ __aicore__ void dynamic_quant_update_scatter(GM_ADDR var, GM_ADDR varScale, GM_ADDR indices, GM_ADDR updates, GM_ADDR smoothScales, GM_ADDR varOut, GM_ADDR varScaleOut, GM_ADDR workSpace, GM_ADDR tiling)` | `KENTRY:23-44` | Ascend950 AIV Kernel 入口 |
| 构造函数 | `DynamicQuantUpdateScatterRegbase<...>()` | `KERNEL:30` | 默认构造 |
| `Init` | `__aicore__ inline void Init(GM_ADDR var, GM_ADDR varScale, GM_ADDR indices, GM_ADDR updates, GM_ADDR smoothScales, const DynamicQuantUpdateScatterRegbaseTilingData* tiling)` | `KERNEL:32-53` | Kernel 初始化 GM/UB |
| `Process` | `__aicore__ inline void Process()` | `KERNEL:55-69` | 计算核心：按 core/group/Q 调度 |
| `ProcessSegment` | `__aicore__ inline void ProcessSegment(int64_t segmentIndex)` | `KERNEL:72-95` | 计算核心：单量化行两遍处理 |
| `GetOutputOffset` | `__aicore__ inline int64_t GetOutputOffset(int64_t segmentIndex) const` | `KERNEL:97-118` | 辅助：segment/indices 到输出 offset |
| `CopyIn` | `__aicore__ inline void CopyIn(int64_t updateOffset, int64_t smoothOffset, int64_t count)` | `KERNEL:120-134` | 搬入：GM→UB，尾部补零 |
| `InitMaxValue` | `__aicore__ inline void InitMaxValue()` | `KERNEL:136-150` | 计算辅助：amax 初值清零 |
| `AccumulateMax` | `__aicore__ inline void AccumulateMax(uint32_t count)` | `KERNEL:152-207` | 第一遍：可选 smooth + FP32 amax 归约 |
| `FinalizeScale` | `__aicore__ inline void FinalizeScale()` | `KERNEL:209-239` | 生成输出 scale 与量化 multiplier |
| `CopyScaleOut` | `__aicore__ inline void CopyScaleOut(int64_t scaleOffset)` | `KERNEL:241-252` | 搬出：scale UB→GM，手动事件同步 |
| `Quantize` | `__aicore__ inline void Quantize(uint32_t count)` | `KERNEL:254-312` | 第二遍：可选 smooth + INT8 量化 |
| `CopyOut` | `__aicore__ inline void CopyOut(int64_t outputOffset, int64_t count)` | `KERNEL:314-320` | 搬出：INT8 UB→GM |
| `Min` | `__aicore__ inline int64_t Min(int64_t lhs, int64_t rhs) const` | `KERNEL:322` | 辅助：尾 tile 元素数 |

## API 调用索引

| API | 行号 | 上下文 |
|-----|------|--------|
| `PlatformAscendC::GetCoreNumAiv` | `HOST:134` | 获取运行时 AIV 数 |
| `PlatformAscendC::GetCoreMemSize(UB)` | `HOST:136` | 获取运行时可用 UB 字节数 |
| `Ops::Base::CeilDiv` | `HOST:304-306,347` | group 均分、使用核数、行 tile 次数 |
| `Ops::Base::CeilAlign` | `HOST:316` | tile 向 64 元素对齐 |
| `TilingContext::GetTilingData` | `HOST:320` | 获取 POD TilingData 写入地址 |
| `TilingContext::GetWorkspaceSizes` | `HOST:350` | 申报一个 32 MiB workspace |
| `TilingContext::SetBlockDim` | `HOST:353` | blockDim=`usedCoreNum` |
| `TilingContext::SetTilingKey` | `HOST:354` | key=100 |
| `KERNEL_TASK_TYPE_DEFAULT` | `KENTRY:28` | 声明 AIV-only Kernel |
| `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` | `KENTRY:29,34` | 注册并解包 arch35 POD TilingData |
| `GetBlockIdx` | `KERNEL:36` | 当前 AIV block 索引 |
| `GlobalTensor::SetGlobalBuffer` | `KERNEL:37-43` | 绑定 var、scale、indices、updates、optional smooth GM |
| `TPipe::InitBuffer` | `KERNEL:47,49,51,52` | 初始化 updates/smooth/output queue 和 scale TBuf |
| `GlobalTensor::GetValue` | `KERNEL:109-112` | 标量读取 rank-1/rank-2 indices |
| `AllocTensor` | `KERNEL:122,130,261` | 分配 updates/smooth/output LocalTensor |
| `DataCopyPad` | `KERNEL:127,131,248,318` | updates/smooth GM→UB；scale/output UB→GM，均按精确字节数 |
| `EnQue` | `KERNEL:128,132,307` | 搬入到 Vector、Vector 到搬出的阶段交接 |
| `DeQue` | `KERNEL:154,157,256,259,316` | 获取待计算/待搬出的 LocalTensor |
| `FreeTensor` | `KERNEL:203,205,308,310,319` | 释放各 queue tensor |
| `MicroAPI::CreateMask` | `KERNEL:143,177,222` | 创建全 mask |
| `MicroAPI::UpdateMask` | `KERNEL:184,288` | 按 tile 剩余有效元素更新 mask |
| `MicroAPI::Duplicate` | `KERNEL:145,226,229` | 生成 0、epsilon、127 常量寄存器 |
| `MicroAPI::DataCopy` | `KERNEL:180,185,189,225,284,289,293,302` | scale 广播、B16 unpack load、INT8 pack store |
| `MicroAPI::DataCopyUnAlign` / `DataCopyUnAlignPost` | `KERNEL:146-147,198-199,231-236` | 标量 scale/max/multiplier 写入 TBuf |
| `MicroAPI::Cast` | `KERNEL:187,191,291,295,299-301` | B16→FP32 和 FP32→INT16→FP16→INT8 |
| `MicroAPI::Mul` | `KERNEL:192,296,298` | optional smooth 与量化乘数 |
| `MicroAPI::Abs` | `KERNEL:194` | 绝对值 |
| `MicroAPI::Max` | `KERNEL:195,227` | tile amax 累积、epsilon clamp |
| `MicroAPI::ReduceMax` | `KERNEL:197` | 向量最大值归约为标量 |
| `MicroAPI::Muls` | `KERNEL:228` | `scale=amax/127` |
| `MicroAPI::Div` | `KERNEL:230` | `multiplier=127/max(amax,epsilon)` |
| `MicroAPI::LocalMemBar` | `KERNEL:148,200,237` | scale TBuf 的 Vector store→load 屏障 |
| `FetchEventID` / `SetFlag` / `WaitFlag` | `KERNEL:244-251` | Vector↔MTE3 手动同步 scale 搬出 |

## 常量清单

| 常量 | 值/表达式 | 位置(行) | 用途 |
|------|-----------|----------|------|
| `INDEX_VAR` | `0` | `HOST:33` | var 输入下标 |
| `INDEX_VAR_SCALE` | `1` | `HOST:34` | var_scale 输入下标 |
| `INDEX_INDICES` | `2` | `HOST:35` | indices 输入下标 |
| `INDEX_UPDATES` | `3` | `HOST:36` | updates 输入下标 |
| `INDEX_SMOOTH_SCALES` | `4` | `HOST:37` | optional smooth 输入下标 |
| `ATTR_REDUCE` | `0` | `HOST:38` | reduce 属性下标 |
| `ATTR_AXIS` | `1` | `HOST:39` | axis 属性下标 |
| `INDICES_RANK_ONE` | `1` | `HOST:41` | axis-only indices rank |
| `INDICES_RANK_TWO` | `2` | `HOST:42` | `[batch,axis]` indices rank/末维长度 |
| `BYTES_PER_BLOCK` | `32` | `HOST:43` | INT8 merged tail 对齐、Tiling 兼容字段 |
| `VECTOR_LENGTH_FP32` (Host) | `64` | `HOST:44` | tile 对齐粒度 |
| `UB_RESERVED_BYTES` | `16*1024` | `HOST:45` | UB 规划预留 |
| `WORKSPACE_BYTES` | `32*1024*1024` | `HOST:46` | 固定 workspace 申报 |
| `TILING_KEY_REGBASE` | `100` | `HOST:47` | arch35 RegBase TilingKey |
| `BUFFER_NUM` | `1` | `KERNEL:20` | 所有 TQue 单缓冲 |
| `BLOCK_BYTES` | `32` | `KERNEL:21` | DMA block 与 scale TBuf 大小 |
| `VECTOR_LENGTH_FP32` (Kernel) | `AscendC::VECTOR_REG_WIDTH/sizeof(float)` | `KERNEL:22` | 寄存器每轮 FP32 元素数；Host 对应写死 64 |
| `QUANT_MAX` | `127.0f` | `KERNEL:23` | 对称 INT8 正向量化上限 |
| `QUANT_SCALE` | `1/127` | `KERNEL:24` | 输出 scale 系数 |
| `QUANT_EPSILON` | `1e-12` | `KERNEL:25` | 除零保护 |
| `DIV_MODE` | `{ZEROING,true}` | `KERNEL:325` | RegBase Div mask/精度模式 |
| `CAST_B16_TO_FP32` | `ZERO, UNKNOWN sat, ZEROING, UNKNOWN round` | `KERNEL:326-327` | B16 解包转 FP32 |
| `CAST_FP32_TO_INT16` | `ZERO, NO_SAT, ZEROING, CAST_RINT` | `KERNEL:328-330` | 量化取整 |
| `CAST_INT16_TO_FP16` | `ZERO, UNKNOWN sat, ZEROING, CAST_ROUND` | `KERNEL:331-333` | INT16 中间值转 FP16 |
| `CAST_FP16_TO_INT8` | `ZERO, NO_SAT, ZEROING, CAST_TRUNC` | `KERNEL:334-336` | 最终打包前转 INT8 |

## 跨文件防御摘要

| 关联文件 | 关键发现 | 位置(文件:行) | 影响范围 |
|---------|---------|-------------|---------|
| `dynamic_quant_update_scatter_tiling.cpp` | `isRegbase` 由 SoC 判断设置；为真时调用 arch35 Tiling | `:788-791,751-760` | 决定 Host 路由，防止 A2/arch35 TilingData 混用 |
| `dynamic_quant_update_scatter_tiling.h` | `DynamicQuantUpdateScatterCompileInfo` 含 `isRegbase`；旧 Tiling schema 字段顺序与 arch35 POD 保持一致 | `:32-68` | 共享注册和编译信息 |
| `HOST` | 完整校验 shape/dtype/axis/reduce，按 group 切核并填充 POD | `:129-359` | 所有 Kernel TilingData 值域 |
| `TDATA` | 28 个 `int64_t` 字段按固定顺序、默认 0；注释明确 arch35 的 group 与两遍 tile 语义 | `:18-20,28-57` | Host→Kernel 二进制契约 |
| `KENTRY` | 必需指针检查；smooth 空指针选择模板；未使用 `varOut/varScaleOut/workSpace` | `:23-43` | Kernel 入口和原地写回行为 |
| `KERNEL` | 所有 Kernel 输入长度、切核、offset、UB 大小均来自 TilingData | `:32-118` | GM 边界、core 归属、scatter 地址 |
| `KCMAKE` | arch35 源仅为 `ascend950` 构建且 `AUTO_SYNC false` | `:15-20` | 架构路由与同步责任 |
| `dynamic_quant_update_scatter_def.cpp` | 4 个 dtype 组合；Ascend950 配置使用同名 opFile/opInterface | `:22-56,74-86` | `DTYPE_INDICES/DTYPE_UPDATES` 编译实例与入口符号 |
| `dynamic_quant_update_scatter_proto.h` | 算子契约为 5 输入（smooth optional）、2 输出，reduce required、axis optional | `:25-59` | 业务拓扑与属性来源 |
| `dynamic_quant_update_scatter_infershape.cpp` | 两个输出 shape 分别复制 var 和 var_scale；输出 dtype 为输入 var dtype/FP32 | `:23-67` | 输出逻辑 shape/dtype |
| `scripts/kernel/binary_config/ascendc_config.json` | Ascend950 在全局配置中 `auto_sync=false` | `:490` | 与 Kernel 手动同步契约一致 |

## TilingData 值域溯源

以下仅列 Kernel 实际读取的全部字段；其余兼容字段随后单列。

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 |
|---------------|---------------------|------|---------|------|
| `coreNum` | `HOST:304-306,324` | `used=ceil(G/ceil(G/AIV))` | `G=B*H*U`、平台 AIV 数 | `1<=used<=AIV`，同时 `SetBlockDim(used)` |
| `eachCoreBsNum` | `HOST:304,325` | `ceil(G/AIV)` | group 总数、平台 AIV | 正数，单位为完整 group |
| `lastCoreBsNum` | `HOST:306,326` | `G-each*(used-1)` | G、each、used | `1..each` |
| `updateAxisShape` | `HOST:327` | `updates4d.axis=U` | updates shape/axis | `0<U<=var4d.axis` |
| `indexElements` | `HOST:194-197,330` | `product(indices.shape)` | indices shape | rank 1 或 rank 2；rank 2 末维为 2 |
| `numHead` | `HOST:331` | `product(var.shape[1:axis])=H` | var shape/axis | 正数，且等于 updates4d.head |
| `sizePerHead` | `HOST:332` | `product(var.shape[axis+1:])` | var shape/axis | 正数且 `%32==0` |
| `dataAxisShape` | `HOST:333` | `var.shape[axis]` | var shape/axis | 正数且不小于 U |
| `innerLoopEle` | `HOST:308-318,335` | `align64(min(D,floor64((UB-16KiB)/(3或5))))` | UB、B16 dtype、smooth flag、D | 正数；queue 容量按该值初始化 |
| `indicesShapeRank` | `HOST:187-192,336` | `indices.shape.rank` | indices shape | 仅 1 或 2 |
| `varElements` | `HOST:194,341` | `product(var.shape)` | var shape | 正数、不溢出，且 `%D==0` |
| `varScalesElements` | `HOST:195,342` | `product(var_scale.shape)=varElements/D` | var/var_scale shape | 每量化行一个 scale |
| `updatesElements` | `HOST:197,343` | `product(updates.shape)` | updates shape | 正数、不溢出 |
| `quantReptNum` | `HOST:297,299,344` | `Q=updates4d.tail/D` | merged tail、D | `Q>0` 且 totalSegments 可整除 Q |
| `varOrigLastDimSize` | `HOST:201,345` | `D=updates.shape[-1]` | updates shape | `D>0`；smooth 长度也必须为 D |

Host 还写入但当前 Kernel 未读取：`srcBsStride` (`HOST:328`)、`dstBsStride` (`329`)、`numOneBlock` (`334`)、`srcFirBsStride` (`337`)、`dstFirSecBsStride` (`338`)、`updateDim0/1` (`339-340`)、`sizeSrcPerHead` (`346`)、`innerLoopTimes` (`347`)、`innerLoopTail` (`348`)。`innerLoopFullRpt`、`innerLoopTimesLastCore`、`innerLoopTailLastCore` 未显式赋值，依赖 `memset_s` (`HOST:322`) 保持 0；当前 Kernel 同样未读取。

## 芯片架构参数

架构资料来自 `/root/.cannbot/repo/ops/npu-arch/references/npu-hardware-params.md`；该资料同时强调运行时应以 `PlatformAscendC` 返回值为准。

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| SoC / NpuArch | ASCEND950 / DAV_3510 / `__NPU_ARCH__=3510` | npu-arch 产品映射表；`KCMAKE:18` | arch35 构建路由 |
| 核心类型 | CubeCore + VectorCore，比例 1:2 | npu-arch DAV_3510 表 | 本 Kernel 在 `KENTRY:28` 仅使用 AIV/VectorCore |
| AIV 数 | 运行时 `GetCoreNumAiv`；典型 950PR PCIE/Server 为 56/64 VectorCore，不能硬编码 | `HOST:134`；npu-arch 典型 SKU 表 | `eachCoreBsNum`、`coreNum`、blockDim |
| UB | 架构典型 248 KiB = 253952B，运行时实际值由 `GetCoreMemSize(UB)` 获取 | `HOST:135-137`；npu-arch DAV_3510 表 | `innerLoopEle` 与 queue 大小 |
| L1 | 512 KiB = 524288B | npu-arch DAV_3510 表 | 当前纯 Vector Kernel 未分配 L1 |
| L0C | 256 KiB = 262144B | npu-arch DAV_3510 表 | 当前 Kernel 未使用 Cube/L0C |
| BT | 4 KiB = 4096B | npu-arch DAV_3510 表 | 当前 Kernel 未使用 |
| Vector FP32 粒度 | Host 固定 64 元素；Kernel 为 `VECTOR_REG_WIDTH/4` | `HOST:44`、`KERNEL:22` | tile 对齐和寄存器循环 |
| DMA/block 对齐 | 32B | `HOST:43,278`、`KERNEL:21,123-127` | merged INT8 tail、输入 padding、scale TBuf |
| UB 固定预留 | 16 KiB | `HOST:45,138,310` | tile 预算 |

按 248 KiB UB 量化：可用于按元素 queue 预算的空间为 `253952-16384=237568B`。无 smooth 时最大完整 64 对齐 tile 为 `floor64(237568/3)=79168` 元素；有 smooth 时为 `floor64(237568/5)=47488` 元素。实际值还会取 `min(D,上限)` 并向 64 对齐。

## 代码关联

**上游文件**:

| 文件路径 | 关联方式 | 依据 |
|----------|----------|------|
| `dynamic_quant_update_scatter_tiling.cpp` | 函数调用/注册 | `:759` 调用 `Tiling4DynamicQuantUpdateScatterRegbase`；`:807-809` 注册 Tiling 回调 |
| `dynamic_quant_update_scatter_tiling.h` | include/CompileInfo | 共享 Tiling 文件包含 arch35 header，并通过 `isRegbase` 路由 |
| `HOST_H` | include | `HOST:16` 包含入口声明与 TilingData |
| `TDATA` | include/二进制契约 | `HOST_H:21`、`KENTRY:18`、`KERNEL:15` 均包含 |
| `dynamic_quant_update_scatter_def.cpp` | op 配置 | Ascend950 的 opFile/opInterface 指向 `dynamic_quant_update_scatter` |
| `KCMAKE` | 构建选择 | `:17-18` 将 `arch35/dynamic_quant_update_scatter.cpp` 路由到 ascend950 |

**下游文件/API**:

| 文件路径/API | 关联方式 | 依据 |
|--------------|----------|------|
| `KENTRY` | Kernel 入口 | 解包 `TDATA` 并实例化 `KERNEL` 类 |
| `KERNEL` | 计算实现 | `KENTRY:17` include；`:36-42` 调用 `Init/Process` |
| AscendC TPipe/TQue/TBuf | UB 管理 | `KERNEL:338-342` |
| AscendC MicroAPI | RegBase 向量计算 | `KERNEL:140-200,214-237,272-305` |
| AscendC DataCopyPad | GM↔UB | `KERNEL:127,131,248,318` |

## 高性能设计（仅 Kernel 侧）

**流水线模式**: AIV-only 纯 Vector RegBase；单缓冲队列；单行两遍（amax pass + quantize pass）；Multi-Step Vector Decomposition。

**流水线设计**:

| 机制 | 状态 | 设计意图 |
|------|------|----------|
| EnQue/DeQue 同步 | 有 | 在 GM→UB、Vector、UB→GM 阶段间交接 LocalTensor |
| Buffer 管理模式 | 单缓冲 (`BUFFER_NUM=1`) | 控制 UB 占用；代码按 tile 串行完成搬入/计算/释放 |
| 手动 HardEvent | 有，scale 路径 | `AUTO_SYNC=false` 下保证 Vector 写 scale 后 MTE3 可读，并在复用前等待 MTE3 |
| 跨核同步 | 无 | group 级静态分区使各 core 独立写回；无全局归约 |

**切分策略**:

| 维度 | 切分方式 | 每核处理量 | 切分粒度 |
|------|----------|-----------|---------|
| 多核切分 | 按 `G=B*H*U` 个完整 group 均分 | 普通核 `ceil(G/AIV)*Q` 行；尾核 `[G-each*(used-1)]*Q` 行 | 1 group=`Q` 个长度 D 的行，不跨 core |
| UB 切分（无 smooth） | `min(D,79168)` 后按 64 对齐（248KiB UB 典型值） | 每 tile 最多 79168 个 B16 输入 + INT8 输出元素 | 64 个 FP32 lane；尾 tile 用 mask |
| UB 切分（有 smooth） | `min(D,47488)` 后按 64 对齐（248KiB UB 典型值） | 每 tile 最多 47488 个 updates/smooth/output 元素 | 64 个 FP32 lane；尾 tile 用 mask |
| 寄存器切分 | 每 tile 内 `ceil(count/64)` 轮 | 每轮最多 64 个有效 FP32 元素 | `UpdateMask` 处理最后一轮 |

每个量化行会把 updates（以及 optional smooth）从 GM 搬入两次：第一遍只求全行 amax，第二遍使用已生成 multiplier 量化；这是避免为整行 FP32 中间结果占用 UB/GM 的空间换带宽设计。

**Buffer 规划**:

| Buffer | 类型 | 大小(B) | 用途 |
|--------|------|---------|------|
| `updatesQueue_` | `TQue<VECIN,1>` | `2*tileElements` | B16 updates 搬入 |
| `smoothScalesQueue_` | `TQue<VECIN,1>` | `2*tileElements`，仅模板 true 初始化 | B16 smooth 搬入 |
| `outputQueue_` | `TQue<VECOUT,1>` | `1*tileElements` | INT8 量化结果搬出 |
| `scaleBuffer_` | `TBuf<VECCALC>` | `32` | 暂存 amax/scale 与 multiplier |

## 跨文件关系（多文件）

| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| include | `HOST` | `HOST_H` | arch35 Tiling 入口声明 | `HOST:16` |
| include | `HOST_H` | `TDATA` | Host 写入 POD 定义 | `HOST_H:21` |
| include | `KENTRY` | `KERNEL` | Kernel 类实现 | `KENTRY:17` |
| include | `KENTRY` / `KERNEL` | `TDATA` | Kernel 解包/读取同一 POD | `KENTRY:18`、`KERNEL:15` |
| 函数调用 | `dynamic_quant_update_scatter_tiling.cpp` | `HOST` | RegBase SoC 路由到 arch35 Tiling | `dynamic_quant_update_scatter_tiling.cpp:757-759` → `HOST:364` |
| 数据流 | `HOST` | `TDATA` | 校验、计算并填充 28 字段 POD | `HOST:320-348` → `TDATA:28-57` |
| 数据流 | `TDATA` | `KENTRY` | `GET_TILING_DATA_WITH_STRUCT` 解包 | `TDATA:28` → `KENTRY:34` |
| 数据流 | `KENTRY` | `KERNEL` | 将 TilingData 指针传入 `Init` | `KENTRY:37/41` → `KERNEL:32-35` |
| 构建路由 | `KCMAKE` | `KENTRY` | arch35 源仅编入 ascend950 | `KCMAKE:16-20` → `KENTRY:23` |
| 模板实例 | op dtype 配置 | `KENTRY/KERNEL` | INT32/INT64 indices × FP16/BF16 updates 四种编译组合 | `dynamic_quant_update_scatter_def.cpp:22-56` → `KENTRY:36/40` |
| 数据流 | `KERNEL::GetOutputOffset` | `KERNEL::CopyScaleOut/CopyOut` | indices 与 segment 坐标生成 GM offset | `KERNEL:97-118` → `KERNEL:87/93` |
