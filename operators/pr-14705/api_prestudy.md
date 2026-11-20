# API 预研报告

> PR #14705 / `loss/chunk_loss` Kernel 侧；文档源 `$ASC_DEVKIT_DIR=/home/lfz/code/asc-devkit`。
> 源码根：`operators/.pr_repo/14705/loss/chunk_loss/op_kernel/`。

## 芯片代际

- 分析代际: **双代际并行**：`DAV_2201`（arch22）+ `DAV_3510`（arch35）
- 判定依据:
  - 目录：`op_kernel/arch22/`、`op_kernel/arch35/`（archXX = DAV 编号前两位）
  - `CMakeLists.txt`：`SUPPORT_COMPUTE_UNIT = ascend910b / ascend910_93 / ascend950`，TILING_DIR 映射 `arch22 / arch22 / arch35`
  - 注释明确：arch22 手写 AscendC（910B/910_93）；arch35 手写 Cube + Reg VF（ascend950）
  - npu-arch 映射：Ascend910B / Ascend910_93 → `DAV_2201`；Ascend950PR/DT → `DAV_3510`
- 代际特有能力:
  - **DAV_2201**：UB 192KB；同步模式 0/1/2；`FixpipeParamsV220`；`LoadData2dParams`；无 RegBase/SIMT、无 L0C→UB Fixpipe
  - **DAV_3510**：UB 248KB/AIV、L0C 256KB；支持 RegBase（`__simd_vf__` / `RegTensor` / `MaskReg`）、L0C→UB、CrossCore **mode 4**、`FixpipeParamsC310`(=`FixpipeParamsArch3510`)、`LoadData2DParamsV2`、DataCopyPad Compact/`PaddingMode`、FP8 等扩展 dtype

---

## 数据搬运

### DataCopy（GM→L1，Nd2NzParams）

- 代际差异: 两代际均支持 GM→L1 ND2NZ；**DAV_3510** 额外有 `enableSmallC0` 模板参数及更广 dtype（含 FP8/HiF8 等）。本算子两代均用 `Nd2NzParams` + `DataCopy(dstL1, srcGm, nd)`。
- 对齐要求：dst（L1 A1/B1）**32 字节对齐**；src（GM）1 字节对齐；`dValue*sizeof(T)` 非 32B 时目的侧补 0。
- 同步机制：本算子未用 EnQue/DeQue，改用 `SetFlag`/`WaitFlag`（MTE1↔MTE2）显式流水同步。
- 参数限制：`ndNum∈[0,4095]`、`nValue∈[0,16384]`、`dValue∈[0,65535]`；任一为 0 视为 NOP；`dstNzC0Stride`/`dstNzNStride` 单位为 C0_SIZE（32B）。
- 代码中的使用位置：
  - `arch22/chunk_loss_hand_mmad.h:338,347,428,461,482,507`
  - `arch35/chunk_loss_cube_helper.h:48`（`LoadGm2L1`）

### DataCopyPad（GM↔UB）

- 代际差异:
  - **DAV_2201 / A2**：无 `PaddingMode` 模板的原型；blockLen 单位 **1B**；dstStride 单位 **32B dataBlock**。
  - **DAV_3510**：支持带 `PaddingMode`（Normal/Compact）的原型；Compact 允许块内非 32B 对齐、末尾统一补齐；GM→VECCALC 仅 950 支持。
- 对齐要求：UB 侧地址 **32B 对齐**；GM 侧 1B 对齐；非对齐 blockLen 需按模式 pad 至 32B。
- 同步机制：搬运前后配合 `SetFlag`/`WaitFlag`（MTE2/MTE3↔V/S）。
- 参数限制：`DataCopyExtParams.blockLen` 单位字节且为 `sizeof(T)` 整数倍；`blockCount/blockLen=0` → NOP；`leftPadding/rightPadding` 字节占用均 ≤32B。
- 代码中的使用位置：
  - `arch22/chunk_loss_vec_op.h:167,295,297,338,340,377,379,579,603,607,642,645` 等
  - `arch35/chunk_loss_kernel_arch35.h:440,500,502,550,552` 等
  - `arch35/vector_api/copy_z_dz.h`（Z/dZ pad copy）

### DataCopy（Reg 命名空间，VF 内 UB↔Reg）

- 代际差异: **仅 DAV_3510 RegBase**；与 Memory 版 DataCopy 不同，属 `AscendC::Reg::DataCopy` + `LoadDist`/`StoreDist`。
- 对齐/分布：本算子用 `DIST_NORM`、`DIST_BRC_B32`；每行按 64 float（256B=VL）×4 路展开（tileN=256）。
- 代码中的使用位置：`arch35/vector_api/vf_online_lse.h:30-46`、`vf_build_dz.h:30-46`

---

## 内存管理

### InitBuffer

- 代际差异: 接口形态代际无关；**容量**随代际：DAV_2201 UB=192KB，DAV_3510 UB=248KB/AIV（两 AIV 独立不可共享）。Cube 侧 L0C：2201=128KB，3510=256KB。
- 对齐要求：`len` 按 Buffer 字节分配；代码对 L1/L0A/L0B/L0C/UB 均走 `TBuf` + `InitBuffer`。
- 配对/同步要求：本算子**未使用** `AllocTensor`/`FreeTensor`/`EnQue`/`DeQue`；生命周期由 `TPipe`/`TBuf` + `Get`/`GetWithOffset` 管理。arch22 Cube 通过 `GetTPipePtr()->InitBuffer` 模拟 Catlass Resource。
- 参数限制：不得超过对应物理 Buffer；UB 预算按单 AIV 计。
- 代码中的使用位置：
  - `arch22/chunk_loss_hand_mmad.h:55-58`
  - `arch22/chunk_loss_vec_op.h:75`
  - `arch35/cube_op.h:46-49`
  - `arch35/chunk_loss_kernel_arch35.h:86,248`

### AllocTensor / FreeTensor / EnQue / DeQue

- 本 PR Kernel **未使用**（核心清单项，记为未出现）。

---

## 向量计算

### Add / Sub / Mul / Div / Adds / Muls

- 代际差异: count 形态与高维切分均支持；DAV_3510 dtype 更广（含 int8/int64/complex 等）。高维 `repeatTime≤255`（256B/次迭代）。
- 对齐要求：LocalTensor 地址遵循通用 32B 对齐约束。
- 参数限制：优先 count 形态；高维形态 `repeatTime∈[0,255]`；mask 控制迭代内元素。
- 精度约束：本算子 LSE/softmax 路径中间量多为 **FP32**（`LocalTensor<float>`）。
- 代码中的使用位置（代表）：
  - Add：`arch22/.../chunk_loss_vec_op.h:365,387,524,1194`；`arch35/.../chunk_loss_kernel_arch35.h:672,715`
  - Sub：`arch22/.../chunk_loss_vec_op.h:356-357,399,1070+`；`arch35/.../vf_online_lse.h:80`
  - Mul：`arch22/.../chunk_loss_vec_op.h:362-363,1010+,1185`；`arch35/.../vf_online_lse.h:83`
  - Div：`arch22/.../chunk_loss_vec_op.h:1046`
  - Adds：`arch22/.../chunk_loss_vec_op.h:264+`；`arch35/.../chunk_loss_kernel_arch35.h:468+`
  - Muls：`arch35/.../chunk_loss_kernel_arch35.h:723`；`vf_build_dz.h:72`

### Cast

- 代际差异: RoundMode 集合基本一致；950 额外支持 FP8/HiF8 及 `CAST_HYBRID`（本算子未用）。
- RoundMode 选项及默认值：`CAST_NONE/RINT/FLOOR/CEIL/ROUND/TRUNC/ODD/HYBRID`；`CAST_NONE` 有精度损失时等价 RINT。
- 本算子用法：
  - arch22：`CAST_RINT`（FP32→Element）、`CAST_NONE`（Element→FP32）
  - arch35：`CAST_ROUND`（dZ）、`CAST_NONE`（W→FP32 in `vf_accum_dh.h`）
- 代码中的使用位置：`arch22/chunk_loss_vec_op.h:541,627,652,844,849,870,1035,1110`；`arch35/chunk_loss_kernel_arch35.h:725`；`vf_build_dz.h:108`；`vf_accum_dh.h:54,105`

### Duplicate / Brcb / Max / Exp / Ln / Axpy

见「未匹配 API」与下列摘要；均在两代或 arch35 向量路径中使用，约束见各 API 文档（`repeatTime≤255`、32B 对齐等）。

---

## 归约操作

### WholeReduceMax / WholeReduceSum（遗留名 → ReduceRepeat）

- 代际差异: 附录标明 `WholeReduce*` 已统一为 `ReduceRepeat`；旧名仍可编译。950 上部分实现经 VF 兼容，`mask/repeatTime=0` 不保证 NOP。
- 对齐要求：UB LocalTensor；每 repeat 对连续 256B 归约。
- 参数限制：`repeatTime∈[0,255]`（代码用 `kMaxReduceRepeat=255`，超限拆半）；srcRepStride 等按 DataBlock。
- 精度约束：本算子归约源/目的均为 **FP32**，保护 online LSE 精度。
- 代码中的使用位置：
  - WholeReduceMax：`arch22/chunk_loss_vec_op.h:1146-1150`；`arch35/vector_api/vf_online_lse.h:57-61`
  - WholeReduceSum：`arch22/chunk_loss_vec_op.h:410,1188-1192`；`vf_online_lse.h:94-98`

### BlockReduceMax（遗留名 → ReduceDataBlock）

- 代际差异: 同上，统一接口为 `ReduceDataBlock`；每迭代 8 个 32B DataBlock。
- 参数限制：`repeatTime∈[0,255]`。
- 代码中的使用位置：`arch22/chunk_loss_vec_op.h:1157`；`arch35/vector_api/vf_online_lse.h:68`

### ReduceSum / ReduceMax（高阶 count 形态）

- 本 PR Kernel **未直接调用**（核心清单项，记为未出现）；online reduce 走 Whole/Block 路径。

---

## Cube / 同步 / 原子（核心路径强相关）

### LoadData + Mmad + Fixpipe

- **LoadData**
  - arch22：`LoadData2dParams`（`LoadData_2D`，A2/A3 支持）
  - arch35：`LoadData2DParamsV2`（**仅 950**）；分形 512B；L1→L0A/L0B
  - 位置：`arch22/chunk_loss_hand_mmad.h:211,233,238,532,551`；`arch35/chunk_loss_cube_helper.h:64,84`
- **Mmad**
  - 代际无关接口形态；配合 `MmadParams`（m/n/k、cmatrixInit）
  - 位置：`arch22/chunk_loss_hand_mmad.h:261,573`；`arch35/chunk_loss_cube_helper.h:101`
- **Fixpipe**
  - 代际差异：**关键**
    - arch22：`FixpipeParamsV220` + `CFG_ROW_MAJOR` → L0C→GM
    - arch35：`FixpipeParamsC310`（=Arch3510）→ L0C→GM；另有 `isToUB=true` 的 L0C→UB（**仅 3510**）；Arch3510 的 `dstStride` 单位为 **element**（V220 为 32B datablock）
  - 位置：`arch22/chunk_loss_hand_mmad.h:313,608`；`arch35/chunk_loss_cube_helper.h:127,143`

### SetFlag / WaitFlag / PipeBarrier

- 代际差异: HardEvent 集合基本共用；3510 额外在 L0C↔UB / mode4 路径更频繁使用。
- 配对要求：同 `HardEvent` 的 Set/Wait 成对；`PipeBarrier<PIPE_V/M>` 保证同 pipe 乱序可见性。
- 代码：两代 kernel/vec/cube 广泛使用。

### CrossCoreSetFlag / CrossCoreWaitFlag

- 代际差异:
  - **DAV_2201**：mode 0/1/2；flagId 0–15
  - **DAV_3510**：额外 **mode 4**（AIC↔单 AIV）；mode4 flagId 映射需 +`kFlagIdMax(16)` 区分 AIV0/AIV1；代码 `kSyncModeL0cUb` 用于 L0C→UB 通路
- 配对要求：Set/Wait 同 flagId、模式匹配；Set 模板 `modeId/pipe` **无默认值必须显式传**。
- 代码：`arch22/chunk_loss_common_arch22.h:89-91`；`arch22/chunk_loss_*`；`arch35/chunk_loss_kernel_arch35.h` / `chunk_loss_common_arch35.h`

### SyncAll / SetSyncBaseAddr

- 代际差异: 软/硬同步约束略异；均要求逻辑核数 ≤ 物理核数。
- 配对：arch22 入口 `SetSyncBaseAddr(hardwareSyncAddr)`（`chunk_loss_kernel_arch22.h:61`）；两代 AIV 在 Pass1/Pass2 边界多次 `SyncAll()`。

### SetAtomicAdd / SetAtomicNone

- 代际差异: dtype 支持面相近（含 float）；通路上 950 文档写 UB/L0C→GM，A2 还可 L1→GM。
- 配对要求：开启后需关闭（代码用 `SetAtomicNone`；文档亦提 `DisableDmaAtomic`）；不清零 GM，调用前需自行保证初值。
- 代码：`arch22/chunk_loss_cube_op.h:148,165,192,223`；`arch35/chunk_loss_kernel_arch35.h:205,228`

---

## 代际专属 API（DAV_3510 RegBase）

### `__simd_vf__` + RegTensor / MaskReg / CreateMask / Reg::DataCopy / Reg::Sub / Reg::Exp

- 代际差异: **仅 Ascend 950 / DAV_3510**（A2/A3 不支持）。
- 约束:
  - `RegTensor` 位宽 VL=256B，寄存器上限 32；生命周期限单个 VF
  - 官方推荐用 `asc_vf_call` 启动 `__simd_vf__` 入口；入参须为内置类型/`__ubuf__*` 指向 UB
  - **本算子**：在普通 DEVICE 函数内**直接调用** `__simd_vf__`（`VfSubBrcbExp` / `VfSubMaxExp`），未显式 `asc_vf_call`——检视时需确认当前编译器是否允许该调用形态
- 代码中的使用位置：
  - `arch35/vector_api/vf_online_lse.h:24-48,88`
  - `arch35/vector_api/vf_build_dz.h:24-48,64`

### Fixpipe L0C→UB / CrossCore mode4

- 仅 arch35；见上文 Fixpipe / CrossCore 条目。

### LoadData2DParamsV2

- 仅 arch35 Cube helper。

---

## 未匹配 API（代码中使用但不在核心清单中的）

- `WholeReduceMax` / `WholeReduceSum`: 每-repeat 归约（遗留名，对应 ReduceRepeat）；FP32 online LSE
- `BlockReduceMax`: DataBlock 归约（遗留名，对应 ReduceDataBlock）
- `Duplicate`: UB 填充常量/位型 -inf；需注意长度与 32B 友好
- `Brcb`: 每 iter 广播 8 标量→8×32B；`repeatTime≤255`；src≥8*repeat
- `Exp` / `Ln`: 基础算术；高维 `repeatTime≤255`
- `Max`: 元素级最大值
- `Axpy`: `y += a*x`；arch35 dH 累加（`vf_accum_dh.h`）
- `LoadData` / `Mmad` / `Fixpipe` / `Nd2NzParams`: Cube 主路径
- `SetFlag` / `WaitFlag` / `PipeBarrier`: 核内流水同步
- `CrossCoreSetFlag` / `CrossCoreWaitFlag`: AIC↔AIV
- `SyncAll` / `SetSyncBaseAddr`: 多核屏障
- `SetAtomicAdd` / `SetAtomicNone`: GM 原子累加 dH
- `GetBlockIdx` / `GetSubBlockIdx` / `GetSubBlockNum` / `GetUserWorkspace`: 运行时索引与 workspace
- `Copy`（若出现）: UB↔UB 连续拷贝辅助
- Reg 路线：`RegTensor`、`MaskReg`、`CreateMask`、`LoadDist`/`StoreDist`、`__simd_vf__`

---

## 日落 API

- 日落清单获取失败，clause-review 需 fallback

（`clause.get_sunset_api.py` 拉取返回 HTTP 403；Kernel 侧未见 `aclrt*`/`aclnn*` 调用与 `op_proto/inc`/`libopapi.so` include/链接，但正式比对未完成。）
