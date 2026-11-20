# API 预研报告

> 源码：`/home/lfz/code/final/ops-nn/loss/chunk_loss/op_kernel`  
> 文档源：`$ASC_DEVKIT_DIR=/home/lfz/code/asc-devkit`（`docs/zh/api/`）+ `/npu-arch` 代际核对  
> 说明：代码未使用 `EnQue`/`DeQue`/`AllocTensor`/`FreeTensor`/`ReduceSum`/`ReduceMax`（高阶 count 形态）；同步采用 `TBuf`+`InitBuffer`+`SetFlag`/`WaitFlag`/`PipeBarrier`/`CrossCore*`。

## 芯片代际

- 分析代际: **双代际并存** — **arch22 → DAV_2201**（Ascend910B / Ascend910_93，Atlas A2/A3）；**arch35 → DAV_3510**（Ascend950PR/950DT）
- 判定依据:
  - 目录：`op_kernel/arch22/`、`op_kernel/arch35/`（`archXX` = DAV 前两位）
  - 入口：默认 `chunk_loss.cpp` → `arch22/chunk_loss_kernel_arch22.h`；`KERNEL_SRC arch35/chunk_loss_arch35.cpp` 单独编译 arch35
  - CMake/README：明确 arch22=910B/910_93，arch35=ascend950；arch35 使用 `__simd_vf__` / `RegTensor` / `FixpipeParamsC310` / `LoadData2DParamsV2`
  - `/npu-arch`：arch22↔DAV_2201，arch35↔DAV_3510；DAV_3510 相对 DAV_2201：UB 192KB→248KB、L0C 128KB→256KB、新增 L0C→UB、SIMD-RegBase/SIMT、FP8 等
- 代际特有能力:
  - **DAV_2201 (arch22)**：经典 SIMD + Hand MMAD；`FixpipeParamsV220`、`LoadData2dParams`；无 RegBase VF
  - **DAV_3510 (arch35)**：SIMD-RegBase（`__simd_vf__`/`RegTensor`/`MaskReg`/`CreateMask`）、`Fixpipe` L0C→UB（`FixpipeParamsC310`）、`LoadData2DParamsV2`、L0C↔UB 核间通路与 mode=4 类 CrossCore 同步

---

## 数据搬运

### DataCopy

- 代际差异: **通路/形态因代际分叉**。GM↔UB 连续搬运两边均支持；GM→L1 `Nd2NzParams` 两边均用；arch35 另有 L0C→UB 走 `Fixpipe` 而非 GM 中转。UB 地址均需 32B 对齐；L0A/L0B 512B、L0C 64B（通用对齐表）。
- 对齐要求：UB/L1 起始地址 32B；连续搬运 `count*sizeof(T)` 需 32B 对齐，否则向下取整；GM 按元素字节对齐。
- 同步机制：本算子**未**用 EnQue/DeQue；DataCopy 后依赖 `SetFlag`/`WaitFlag`（如 MTE2_V / V_MTE3）或 `PipeBarrier`。目的地址重叠的多次 DataCopy 需 `PipeBarrier<PIPE_MTE2/MTE3>`。
- 参数限制：连续形态 `DataCopy(dst, src, count)`；高维/Cube 形态使用 `DataCopyParams` / `Nd2NzParams` / `DataCopyExtParams`。
- 代码中的使用位置：`arch22/chunk_loss_hand_mmad.h:349+`（L1 ND2NZ）；`arch35/cube_helper.h:57`（GM→L1）；`arch35/vector_api/copy_z_dz.h:31+`（GM↔UB 对齐路径）；`arch35/chunk_loss_kernel_arch35.h:656+`（Pass2 等）

### DataCopyPad

- 代际差异: **显著**。
  - **不含 `PaddingMode` 模板**：Atlas A2/A3（DAV_2201）支持；**Ascend 950（DAV_3510）文档标注不支持**。
  - **含 `PaddingMode`（Normal/Compact）**：仅 950 支持；Compact 允许块内非 32B、整段末尾补齐。
  - `DataCopyExtParams.blockLen` 单位均为 **1B**（两边）；`srcStride`（UB 侧）单位为 dataBlock(32B)，GM 侧为字节（见 UB→GM 文档图示）。
- 对齐要求：UB 侧地址 32B；GM 1B。`blockLen` 非 32B 对齐时每块 pad 到 32B（Normal）。
- 同步机制：同 DataCopy，需 MTE2/MTE3 与 Vector 间 Set/Wait。
- 参数限制：`blockCount∈[0,65535]`，`blockLen∈[0,2^21-1]` 且为 `sizeof(T)` 整数倍；勿超 UB。
- 代码中的使用位置：`arch22/chunk_loss_vec_op.h:167+`；`arch35/chunk_loss_kernel_arch35.h:442+`（UB→GM，无 pad 结构体重载）；`arch35/vector_api/vf_accum_dh.h:50`（GM→UB + `DataCopyPadExtParams`）；`arch35/vector_api/copy_z_dz.h:41+`

---

## 内存管理

### InitBuffer

- 代际差异: 950 上 UB 在静态内存基址上再动态分配（文档特有说明）；容量上 DAV_2201 UB≈192KB、DAV_3510≈248KB（用户可用以 `GetCoreMemSize` 为准）。两边均用于 `TBuf`（L1/L0A/L0B/L0C/UB），**未**使用 TQue。
- 对齐要求：分配长度应满足后续张量对齐；L0A/L0B 使用侧仍需 512B。
- 同步机制：无；生命周期随 `TPipe` 析构自动释放。
- 参数限制：单 Kernel 内 Buffer 总数 ≤64；勿与 L1/L0 静态数组混用；可 `Reset` 后重分配。
- 配对要求：本代码用 `TBuf`+`GetWithOffset`/`Get`，**无** AllocTensor/FreeTensor/EnQue/DeQue。
- 代码中的使用位置：`arch22/chunk_loss_hand_mmad.h:64-67`；`arch22/chunk_loss_vec_op.h:76`；`arch35/cube_op.h:48-51`；`arch35/chunk_loss_kernel_arch35.h:86,249`

### AllocTensor / FreeTensor / EnQue / DeQue

- 代际差异: 不适用（代码未使用）
- 说明: 核心清单内 API；本 Kernel 采用静态 `TBuf` 切分，同步用手写 Flag，检视时勿按 TQue 配对条款硬套，但需检查 Flag 配对与 UB 生命周期。

---

## 向量计算

### Add / Sub / Mul / Div

- 代际差异: count/高维形态两边均支持；950 上部分矢量 API 可能由 Reg VF 实现（行为兼容）。优先 count 形态（代码大量 `Add/Sub/Mul(..., count)`）。
- 对齐要求：UB 操作数起始 32B（通用地址对齐）。
- 参数限制：高维形态 `repeatTime` 每迭代 256B，`repeatTime∈[0,255]`（uint8）；count=0 时 A2/A3 为 NOP，950 行为见各 API 文档（可能不同）。Div 有 `DivConfig`。
- 精度约束：在线 softmax/LSE 路径用 float；注意 Exp/Div 溢出与 pad 值（`kPadLogit`）。
- 代码中的使用位置：`arch22/chunk_loss_vec_op.h:357+`；`arch35/vector_api/vf_online_lse.h:79+`；`arch35/chunk_loss_kernel_arch35.h:675+`（Pass2 Add）

### Cast

- 代际差异: 950 额外支持 FP8/HiF8 等转换组合；本算子主要为 `float↔half/bfloat16`。
- RoundMode：`CAST_NONE`(0，有损时≈RINT)、`CAST_RINT`、`CAST_FLOOR`、`CAST_CEIL`、`CAST_ROUND`、`CAST_TRUNC`、`CAST_ODD`、`CAST_HYBRID`(HiF8)
- 代码用法：
  - arch22：`CAST_RINT`（float→Element 存 dH/dz）、`CAST_NONE`（Element→float）— `chunk_loss_vec_op.h:542,629,1042+`
  - arch35：`CAST_ROUND`（`vf_build_dz.h:107`、`chunk_loss_kernel_arch35.h:728`）、`CAST_NONE`（`vf_accum_dh.h:54`）
- 对齐要求：UB 32B；count 受 UB 容量约束。
- 参数限制：dtype 对与 RoundMode 组合必须在产品支持表内（half/bf16↔float 常用 CAST_NONE 升精、降精用 RINT/ROUND）。

### Adds / Muls / Max / Exp / Ln / Axpy / Duplicate / Brcb

- 代际差异: 大体代际无关（A2/A3/950 均支持；Brcb 不支持部分旧推理系列）。arch35 部分 Sub+Exp 改走 Reg VF。
- 对齐要求：UB 32B；Duplicate 注释强调 32B-friendly 长度。
- 参数限制：`repeatTime∈[0,255]`；Brcb 每次迭代读 src 8 元素，`dstBlkStride≠0`，dst/src 不可同址。
- 精度约束：Exp/Ln 对 float；LSE 用 Exp 后 WholeReduceSum；CE 路径 `Ln`（`arch35/.../chunk_loss_kernel_arch35.h:567`）。
- 代码中的使用位置：Duplicate/Exp/Brcb 见 `vf_online_lse.h`、`chunk_loss_vec_op.h`；Axpy 见 `vf_accum_dh.h:63,106`；Muls 见 `chunk_loss_kernel_arch35.h:726`

---

## 归约操作

### WholeReduceMax / WholeReduceSum / BlockReduceMax

- 代际差异: **代际无关能力**（A2/A3/950 均有实现头）；属基础归约 ISASI（`kernel_operator_vec_reduce_intf.h`），语义对齐 `ReduceRepeat`（整 repeat 归约）与 `ReduceDataBlock`（32B block 归约）。文档无独立 `WholeReduce*.md` 页，约束参照 ReduceRepeat/ReduceDataBlock。
- 对齐要求：src 32B；dst 对齐见 ReduceRepeat 表。
- 参数限制：`repeatTime∈[0,255]`（代码用 `kMaxReduceRepeat=255`，超限则对半拆分）；dtype half/float；代码固定 `kDataPerRepeat=64`（float 下 256B/4）。
- 精度约束：累加/比较在 **float** 中间态（logits/sum/max 均为 float LocalTensor），符合“FP32 中间精度保护”。
- 配对/同步：归约前后 `PipeBarrier<PIPE_V>()`（代码已插）。
- 代码中的使用位置：`arch22/chunk_loss_vec_op.h:1153+,1195+,1164`；`arch35/vector_api/vf_online_lse.h:57+,68,93+`

### ReduceSum / ReduceMax（高阶/带 sharedTmpBuffer）

- 代际差异: 两边文档均支持，但**本代码未调用**；预研保留约束供对照：src/`sharedTmpBuffer` 32B 对齐；可与 dst 重叠但需满足临时空间。

---

## 同步与核间

### SetFlag / WaitFlag

- 代际差异: eventID 范围 A2/A3/950 均为 **0–7**；HardEvent 组合随架构流水差异（DAV_3510 多 FIX/VF 相关事件）。
- 配对要求：**必须成对且 event+eventID 完全一致**，否则 timeout；同流水同 ID 连续 SetFlag 未定义，再 `PipeBarrier<PIPE_ALL>` 可能卡死。
- 代码中的使用位置：arch22/arch35 大量；宏 `CHUNKLOSS_SET_FLAG`/`WAIT_FLAG`（`arch35/chunk_loss_common_arch35.h:30-31`）

### PipeBarrier

- 代际差异: 代际无关；不支持单独 `PIPE_S`。
- 参数限制：避免滥用 `PIPE_ALL`；MTE2/MTE3 重叠地址需单流水 barrier。
- 代码中的使用位置：`arch22/chunk_loss_hand_mmad.h:274`（PIPE_M）；vector LSE/CE 路径大量 `PIPE_V`

### CrossCoreSetFlag / CrossCoreWaitFlag

- 代际差异: 需 MIX Kernel（本算子 `KERNEL_TYPE_MIX_AIC_1_2`）；arch35 使用带 mode 模板的重载（如 L0C→UB 直通相关 mode），arch22 多用 `<2, PIPE_*>`。
- 配对要求：Set/Wait flagId 与 mode/pipe 匹配；AIC_ONLY/AIV_ONLY 不可用。
- 代码中的使用位置：`arch22/chunk_loss_common_arch22.h:103+`；`arch35/chunk_loss_kernel_arch35.h:126+`

### SyncAll

- 代际差异: 软件同步需 gm/ub workspace ≥ `GetBlockNum()*32B` 且清零；纯 AIV 场景优先硬件同步。
- 代码中的使用位置：`arch35/chunk_loss_kernel_arch35.h:737,741`（及 arch22 对应 loss 归约路径，若有）

---

## Cube / 原子

### LoadData / Mmad / Fixpipe

- 代际差异: **显著**。
  - arch22：`LoadData2dParams` + `FixpipeParamsV220` + `Mmad`（Hand MMAD）
  - arch35：`LoadData2DParamsV2`（**仅 950**）+ `FixpipeParamsC310` / L0C→UB（**仅 950**）+ `Mmad`（可 `disableGemv`）
- 对齐要求：L0A/L0B 512B；L0C 64B；L1 32B；Fixpipe 源 NZ 64B，目的 UB 32B / GM ND 1B。
- 参数限制：M/K/N 为 0 → NOP；M=1 默认 GEMV（950 可关）；Fixpipe mSize/nSize/ndNum 为 0 不执行。
- 代码中的使用位置：`arch22/chunk_loss_hand_mmad.h`；`arch35/cube_helper.h:73+,109,136,152`

### SetAtomicAdd / SetAtomicNone

- 代际差异: 950 原子通路 UB/L0C→GM；A2/A3 另含 L1→GM。
- 配对要求：`SetAtomicAdd<T>()` 后必须 `SetAtomicNone()` 恢复。
- 代码中的使用位置：`arch35/chunk_loss_kernel_arch35.h:206,229`（及 arch22 对应用法）

### DataCopy（GM→L1 ND2NZ）

- 见上 DataCopy；`Nd2NzParams`：ndNum≤4095，dValue*sizeof(T) 非 32B 时 L1 侧补 0。

---

## 代际专属 API（DAV_3510 / arch35 RegBase）

### `__simd_vf__` + `RegTensor` / `MaskReg` / `CreateMask`

- 代际差异: **仅 Ascend 950（及部分 Kirin）**；A2/A3 **不支持**。
- 约束：`RegTensor` 上限 32（超出进 8KB 预留 UB，可能掉性能）；生命周期限单 VF；`MaskReg` 上限 8；VL=256B。
- 用法：VF 内 `DataCopy`+`LoadDist`/`StoreDist` 读写 UB，`Sub`/`Exp` 带 `MaskReg`。
- 代码中的使用位置：`arch35/vector_api/vf_online_lse.h:24-47`；`vf_build_dz.h:24+`（及同类 VF）

### LoadData2DParamsV2 / FixpipeParamsC310 / Fixpipe L0C→UB

- 代际差异: **仅 DAV_3510**；arch22 对应 V220 / 非 V2 LoadData。
- 代码中的使用位置：`arch35/cube_helper.h`

---

## 未匹配 API（代码中使用但不在核心清单中的）

| API | 一行描述 |
|-----|---------|
| Duplicate | UB 标量填充；需 32B 友好长度 |
| Exp / Ln | 一元初等函数；LSE/CE 路径 |
| Adds / Muls / Max / Axpy / Brcb | 标量加减乘、二元 Max、ax+y、按行广播 |
| WholeReduceMax/Sum、BlockReduceMax | 基础归约（替代清单中的 ReduceMax/Sum） |
| SetFlag/WaitFlag、PipeBarrier、SyncAll、CrossCoreSet/WaitFlag | 核内/核间同步（替代 TQue 隐式同步） |
| LoadData、Mmad、Fixpipe | Cube 搬运与矩阵乘、FixPipe 搬出 |
| SetAtomicAdd/None | GM 原子加 |
| Copy（+CopyRepeatParams） | UB→UB 高维/掩码搬运（A2/A3/950 支持该形态） |
| SetSyncBaseAddr / GetUserWorkspace / GetBlockIdx 等 | SoftSync 基址、workspace、分核索引 |
| Reg 路径 DataCopy(LoadDist/StoreDist) | RegBase VF 内寄存器↔UB 搬运 |

---

## 日落 API

- 日落清单获取失败，clause-review 需 fallback  
  （`clause.get_sunset_api.py` 拉取返回 HTTP 403；未执行符号比对）
