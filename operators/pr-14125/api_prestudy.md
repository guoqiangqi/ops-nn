# API 预研报告

## 芯片代际

- 分析代际: **双代际并存** — `arch22` → **DAV_2201**（Ascend910B / Atlas A2）；`arch35` → **DAV_3510**（Ascend950PR/950DT）
- 判定依据:
  - 目录结构：`op_kernel/arch22/`、`op_kernel/arch35/`（archXX = DAV 编号前两位）
  - arch35 入口调用 `AscendC::InitSocState()`（`arch35/chunk_loss_grad.cpp`）
  - arch35 使用 `AscendC::MicroAPI` / `__simd_vf__` / `Reg::RegTensor` / `LoadAlign` / `StoreAlign`（仅 DAV_3510 RegBase 路线）
  - arch22 走 Memory 矢量 + `Brcb` + `TBuf` 双缓冲；common 侧 `chunk_loss_grad_fused.h` 为 Memory/`TQue` 路径，可被双代际复用
- 代际特有能力:
  - **DAV_3510 (arch35)**: SIMD-RegBase（`MicroAPI`/`__simd_vf__`）、UB 可用约 248KB（相对 DAV_2201 的 192KB）、L0C 256KB、CV 直通、BufferID 同步、FP8/MX 等数据格式；DataCopyPad 支持 `PaddingMode::Compact` 与带 mode 模板原型；核间同步 mode4 下 AIC flagId 扩展至 0–31
  - **DAV_2201 (arch22)**: 经典 Memory 矢量 + set/wait 强配对；UB 约 192KB；无 RegBase/SIMT 硬件

## 数据搬运

### DataCopy
- 代际差异: 连续 count 形态双代际均支持。`count * sizeof(T)` 须 32B 对齐，否则向下取整。UB 地址 32B 对齐；GM 按 dtype 对齐。目的地址重叠时需 `PipeBarrier<PIPE_MTE2/MTE3>`。DAV_3510 上部分 Memory API 经 VF/Reg 兼容实现。
- 对齐要求：UB 侧 32 字节对齐；`count * sizeof(T)` 需 32 字节对齐
- 同步机制：与 `EnQue`/`DeQue` 或 `SetFlag`/`WaitFlag` 配合；重叠写需 PipeBarrier
- 参数限制：count 形态优先；连续搬运不对齐会截断
- 函数签名（常用）: `DataCopy(LocalTensor<T>, GlobalTensor<T>, uint32_t count)` / 反向 UB→GM
- 代码中的使用位置：`arch35/chunk_loss_grad_batch.h:201`；`common/chunk_loss_grad_fused.h:177`；`arch35/chunk_loss_grad_legacy.h:179`；`arch35/chunk_loss_grad_direct_vector.h:99,163`（`Reg::DataCopy`）

### DataCopyPad
- 代际差异:
  - **blockCount**: DAV_3510 可达 65535；DAV_2201/A2/A3 为 [0,4095]
  - **stride 类型**: DAV_3510 为 `int64_t`（GM→UB 的 srcStride 可负，支持重复搬同一块）；A2/A3 为 `uint32_t` 且不可负
  - **PaddingMode**: 仅 DAV_3510 支持 `Normal`/`Compact` 模板参数；无 mode 的 GM→UB 原型在 950 文档标为不支持，带默认 `PaddingMode::Normal` 的原型支持
  - **通路**: GM→VECCALC 仅 950 支持
  - blockLen 单位均为 **1B**（非 32B）
- 对齐要求：UB 目的/源须 32B 对齐；GM 源 1B 对齐（GM→UB）、GM 目的无对齐硬约束（UB→GM）。非 32B blockLen 时自动 pad/丢弃 dummy
- 同步机制：需配合 `EnQue`/`DeQue` 或 `SetFlag`/`WaitFlag`（MTE2/MTE3）
- 参数限制：`blockLen` 为 `sizeof(T)` 整数倍且不超 UB；`leftPadding`/`rightPadding` 字节数 ≤32；b64 时 `paddingValue` 只能为 0；`blockCount`/`blockLen` 为 0 视为 NOP（A2/A3/950）
- 代码中的使用位置：`arch22/chunk_loss_grad_optimized.h:161,175,209-212`；`common/chunk_loss_grad_fused.h:147,194,199,214,220`；`arch35/chunk_loss_grad_batch.h:171-176,235,240,254,264`；`arch35/chunk_loss_grad_direct.h:133,137-142,324` 等

## 内存管理

### InitBuffer
- 代际差异: 双代际支持。DAV_3510 上 UB 在静态内存基础上动态分配（静态/动态分层）。单 Kernel Buffer 总数 ≤64；不建议与 L1/L0A/B/C/BT 静态数组混用。UB 容量：DAV_2201≈192KB，DAV_3510≈248KB（以 `GetCoreMemSize` 为准）
- 对齐要求：len 按实际 dtype 字节规划，应满足后续 DataCopy/计算的 32B 对齐
- 配对/同步要求：随 `TPipe` 析构释放；重新分配前可 `Reset`
- 参数限制：`InitBuffer(TQue&, num, len)` / `InitBuffer(TBuf&, len)`
- 代码中的使用位置：`arch22/chunk_loss_grad_optimized.h:81-84`；`common/chunk_loss_grad_fused.h:71-73`；`arch35/chunk_loss_grad_batch.h:88-93`；`arch35/chunk_loss_grad_direct.h:102-118`

### AllocTensor
- 代际差异: 同 TPosition 连续 AllocTensor 数量上限：DAV_2201/DAV_3510 均为 ≤8（训练老架构为 4）。non-inplace 内容可能含随机值
- 配对/同步要求：须与 `FreeTensor` 配对；中间经 `EnQue`→`DeQue` 切换流水所有权
- 代码中的使用位置：`common/chunk_loss_grad_fused.h:145,171,193,198,208`；`arch35/chunk_loss_grad_batch.h:164-167,185,234,238,244`

### FreeTensor
- 代际差异: 代际无关
- 配对/同步要求：释放 `AllocTensor` 所得 Tensor；与 EnQue/DeQue 生命周期配套
- 代码中的使用位置：`common/chunk_loss_grad_fused.h:178-179,215-216,225`；`arch35/chunk_loss_grad_batch.h:202-206,269-271`

### EnQue
- 代际差异: 代际无关（框架插入流水同步）
- 配对/同步要求：`AllocTensor` → 写数据 → `EnQue` → `DeQue` → 用数据 → `FreeTensor`
- 代码中的使用位置：`common/chunk_loss_grad_fused.h:148,175,195,200,211`；`arch35/chunk_loss_grad_batch.h:177-183,199,236,241,251`

### DeQue
- 代际差异: 代际无关
- 配对/同步要求：对空队列 DeQue 为异常；须与 EnQue 成对
- 代码中的使用位置：与 EnQue 配对，见上列文件对应行

## 向量计算

### Add
- 代际差异: 双代际支持。DAV_3510 上 Memory 形态经 VF/Reg 兼容；count/repeatTime=0 时 A2/A3 为 NOP，950 软仿不保证 NOP。950 高维切分占用 8KB UB
- 对齐要求：见通用地址对齐（通常 32B）
- 参数限制：优先 count 形态；`repeatTime≤255`（高维切分形态）
- 代码中的使用位置：`common/chunk_loss_grad_fused.h:202`；`arch35/chunk_loss_grad_vector.h:87,261`（`Reg::Add`）

### Sub
- 代际差异: 同 Add；arch22 使用 Memory `Sub` + `BinaryRepeatParams` 广播形态
- 代码中的使用位置：`arch22/chunk_loss_grad_optimized.h:291-292`；`arch35` 侧主要为 `Reg::Sub`（`chunk_loss_grad_vector.h:137,218`；`direct_vector.h:75,137`）

### Mul
- 代际差异: 同 Add
- 代码中的使用位置：`arch22/chunk_loss_grad_optimized.h:296-297`；`arch35` 侧 `Reg::Mul`（`chunk_loss_grad_vector.h:147,227` 等）

### Div
- 代际差异: 代码中仅见 **Reg::Div**（arch35）。精度模式：`DivAlgo::PRECISION_1ULP_FTZ_FALSE`（代码 `PRECISE_DIV`）；最大误差约 1ulp；FTZ 控制 Subnormal
- 代码中的使用位置：`arch35/chunk_loss_grad_vector.h:53,141,146,222,226`；`direct_vector.h:79`

### Cast
- 代际差异: 双代际支持。float→half/bfloat16 等需显式 RoundMode。代码统一 `RoundMode::CAST_RINT`（rint：四舍六入五成双）。DAV_3510 Reg 侧用 `Reg::CastTrait` + `CAST_RINT`
- RoundMode 选项: `CAST_NONE/RINT/FLOOR/CEIL/ROUND/TRUNC/ODD/HYBRID`；`CAST_NONE` 有精度损失时等同 RINT
- 对齐/重叠：短→长 dtype 地址重叠易错；按较大 dtype 计迭代元素数
- 代码中的使用位置：`arch22/chunk_loss_grad_optimized.h:170`；`common/chunk_loss_grad_fused.h:174,210`；`arch35/chunk_loss_grad_vector.h:68,94,155,184,206,234`（`Reg::Cast`）

### Muls / Adds
- 代际差异: 同 Add。950 上 count 形态 `isSetMask` 不生效。arch22/common 用 Memory `Muls`/`Adds`；arch35 热路径用 `Reg::Muls`/`Reg::Adds`
- 代码中的使用位置:
  - Memory: `arch22/chunk_loss_grad_optimized.h:300,335`；`common/chunk_loss_grad_fused.h:150,154,165,207`
  - Reg: `arch35/chunk_loss_grad_vector.h:47,57,61,63,...`；`direct_vector.h:36-38,87`

## 归约操作

- 本变更 Kernel 侧 **未使用** `ReduceSum` / `ReduceMax`

## 代际专属 API（DAV_3510 RegBase / MicroAPI）

> 仅 arch35 使用：`namespace Reg = AscendC::MicroAPI` + `__simd_vf__`。Reg 系列 API 产品支持标注为 **Ascend 950PR&950DT**。

### __simd_vf__ / MicroAPI
- 代际差异: 仅 DAV_3510。VF 内使用 RegTensor/MaskReg；寄存器生命周期限于单个 VF
- 代码中的使用位置：`arch35/chunk_loss_grad_vector.h:30,74,105,171,194,249`；`arch35/chunk_loss_grad_direct_vector.h:25,51,107`

### RegTensor / MaskReg
- 代际差异: RegTensor 上限 32；MaskReg 上限 8；超出溢到预留 8KB UB，可能劣化
- 代码中的使用位置：`arch35/chunk_loss_grad_vector.h:34-37` 等

### LoadAlign / StoreAlign
- 代际差异: 仅 950。DIST_NORM 下 UB 剩余不足 256B 可能越界；StoreAlign 需保证有效元素 ≤ 剩余 UB 且剩余 ≥32B。`StoreDist::DIST_PACK_B32` 用于 float→half/bf16 打包写回
- 代码中的使用位置：LoadAlign `vector.h:46,84,86,117,...`；StoreAlign `vector.h:69,95,97,156,188`；`direct_vector.h:35,41`

### Reg::Exp / Reg::Div（精度配置）
- 代际差异: 代码使用 `ExpAlgo::PRECISION_1ULP_FTZ_FALSE`、`DivAlgo::PRECISION_1ULP_FTZ_FALSE`；1ulp；FTZ_FALSE 保留 Subnormal（软件路径）。注释提示 software Exp 会重读 source
- 代码中的使用位置：`arch35/chunk_loss_grad_vector.h:24-26,50,53,56`

### CreateMask / UpdateMask / Move / Arange / Compares / Select / Pack / LocalMemBar / MaskAnd
- 代际差异: Reg 掩码与比较选择仅 arch35；`LocalMemBar<VEC_STORE, VEC_LOAD>` 用于同 UB 读写依赖（寄存器同名时硬件保序可不插屏障）
- 代码中的使用位置：集中于 `arch35/chunk_loss_grad_vector.h`、`arch35/chunk_loss_grad_direct_vector.h`

### InitSocState
- 代际差异: 静态 Tensor 编程须在 Kernel 入口调用；TPipe 范式通常自动初始化。arch35 入口显式调用
- 代码中的使用位置：`arch35/chunk_loss_grad.cpp:31,51`

### SetMMLayoutTransform
- 代际差异: Cube 布局变换开关，arch35 direct block 路径使用；须与 `PipeBarrier<PIPE_ALL>` 成对开/关
- 代码中的使用位置：`arch35/chunk_loss_grad_direct_block.h:33,44`

## 未匹配 API（核心清单外但代码实际使用）

- **Duplicate**: UB 填充；双代际；arch22/common Memory + arch35 Reg；`arch22/...:306`；`common/...:168,172`；`arch35/direct.h:119-127`；`Reg::Duplicate` 于 vector/direct_vector
- **Exp**（Memory）: arch22/common 使用 count 形态；950 Memory Exp 走 VF 兼容；arch35 热路径改用 Reg::Exp — `arch22/...:294`；`common/...:152`
- **Brcb**: 按 block 广播；`repeatTime∈[0,255]`；每次读 8 元素；dstBlkStride≠0；仅 arch22 — `arch22/chunk_loss_grad_optimized.h:246-247`
- **SetFlag / WaitFlag**: 核内流水同步，须 event+eventID 完全一致成对；同流水同 ID 连续 SetFlag 未定义且遇 `PipeBarrier<PIPE_ALL>` 可能卡死；eventID 范围 0–7（A2/950）— 广泛用于 arch22/arch35
- **PipeBarrier**: 不支持单独 `PIPE_S`；避免滥用 `PIPE_ALL`；地址重叠 DataCopy 需 MTE2/MTE3 barrier — arch22 `PIPE_V`；arch35 含 `PIPE_ALL`/`PIPE_V`
- **CrossCoreSetFlag / CrossCoreWaitFlag**: 核间同步，须成对；代码多用 `modeId=2`；pipe 不可为 PIPE_ALL/PIPE_S（mode 0/1/2）；flagId 0–15（950 mode4 AIC 可达 0–31）；计数器 0–15 — `arch22/...:100-113`；`arch35/batch.h:44-51`；`direct.h:44-53`；`fused_arch35.h`
- **GetBlockIdx**: 取逻辑核号；双代际 — batch/fused/direct/optimized 初始化
- **TPipe / TQue / TBuf / LocalTensor / GlobalTensor / HardEvent / DataCopyExtParams / DataCopyPadExtParams**: 基础设施类型，随上述 API 使用
- **Compare**（Reg）: `Reg::Compare` 于 `vector.h:150`（相对 `Compares` 标量比较变体）

## 日落 API

日落清单获取失败，clause-review 需 fallback
（`clause.get_sunset_api.py` 请求返回 HTTP 403 Forbidden）
