# conv2d_v2 5HD 数据通路 E24 挂死问题定位报告（2026-09-23 ~ 09-24）

- 环境：Ascend950DT_9582 + CANN 9.1.0，ttk（ops-test-kit）cst/JIT 直启流程，共享设备
- 用例：Conv2dV2_test_09_22（x (1,256,80,80) NCHW fp16，filter (256,256,3,3)，M 模式，tiling key 8658，
  kBL1=2304=weightKSize 即 BL1 fullload，pbBL1=1，workspace=17956864B = 16MB 系统区 + 1.125MB 用户区）
- 前序文档：`conv2d_v2_nchw_weight_5hd_design.md`（设计）、`conv2d_v2_nchw_weight_5hd_debug_20260923.md`
  （E1~E24：workspace 双重偏移根因 + OFFSET=0 修复 + E24 挂死遗留）
- 本文任务：解决 E24 遗留的挂死问题
- **§5（09-24 下午会话 E25~E29）：推翻 §1.2 通路失效结论，挂死必要条件收敛为
  barrier × AIC 5HD 装载路径；当前状态与下一步见 §5.6/§5.7**
- **§6（09-24 晚 E30）：§5.7-1 mix12 移植已执行但 inconclusive——发现环境回归：纯 mix12
  基线 ≥9 block 即挂（Sep 21 同产物 32 block PASS）；§5.1 必要条件结论待干净窗口复核；
  当前状态与下一步见 §6.4/§6.5**
- **§7（09-28 凌晨 E31/E32）：设备重启后全部验证通过——EXP=0 原始协议 3/3 PASS 精度 100%，
  5HD 设计端到端验收；挂死根因再归因为设备环境劣化（§5.1 结论作废）；问题关闭**

---

## 1. 结论摘要

### 1.1 已确证并保留的修复

| 修复                                                                                                                                | 证据                                                                  |
| ----------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `WEIGHT_5HD_WS_OFFSET = 0`（kernel workspace 参数即用户区起始，16MB 系统区由 runtime 传参时剥离）                                 | 前序文档 E20~E23 边界探测                                             |
| 5HD 模式 AIC 强制走`ReduceKPreload`                                                                                               | 本文 R5 干净复现 FmapPreload+fullload+MIX 挂死，与前序文档缺陷#2 互证 |
| AIC 装载次数 = 1（BL1 fullload + hasNL1IterFlag=false，loadBL1Flag 仅 FirstIterate 置位一次），与 AIV fullload 分支单次通知配对正确 | key 8658 模板参数推导 + ReduceKPreload 代码路径审查                   |
| AIV 侧全部代码无罪（转换三段流水 CopyIn/TransDataTo5HD/CopyOut + 本地事件链 + mode-0 全核 barrier id=8 + ready Set）                | R8 干净环境 PASS（精度 100%）                                         |
| AIC 的 TQue 装载结构（Alloc/EnQue/DeQue）无罪                                                                                       | R7/R8 PASS                                                            |
| AIC 从 workspace 用户区读 5HD 的地址范围合法（≤1.125MB）                                                                           | 地址数学核算                                                          |

### 1.2 核心未解问题：key 8658 kernel 的 AIV↔AIC 跨核 flag 通路双向失效

> **【09-24 下午已作废】**本节结论被 E25~E29 实验推翻（见 §5）：flag 通路本身完好
> （E25-1 无 barrier + Wait 形态 PASS 精度 100%）；R14~R19 的 mode-4 数据点疑为 AIV 侧
> Set/Wait 模式失配所致（AIV 侧从未 mode-4 Set），不可作为"双向失效"证据。

干净环境（独占设备窗口）下的可信实验矩阵：

| 实验 | AIC 装载路径（差异项加粗）                                             | 结果                        |
| ---- | ---------------------------------------------------------------------- | --------------------------- |
| R7   | 通用路径（Alloc+LoadBL1+EnQue），AIV 空壳，无任何跨核同步              | **PASS**              |
| R8   | 同 R7，AIV 全量（转换+barrier+ready Set）                              | **PASS（精度 100%）** |
| R9   | BL1SyncLoadQueued：**Wait<2, PIPE_MTE1>(9)** + From5HD + receipt | **挂死**              |
| R11  | **Wait<2> 标量(9)** + From5HD                                    | **挂死**              |
| R12b | **Wait<2> 标量(9)** + 旧 Dn2Nz(bgm)                              | **挂死**              |
| R13  | **Wait<2> 标量(9)** + 旧 Dn2Nz + receipt 禁                      | **挂死**              |
| R14  | **Wait<4(CV_ENHANCE), PIPE_MTE1>(9)+(25)** + 旧 Dn2Nz            | **挂死**              |
| R15  | **Wait<4, PIPE_MTE1>(0)**（vgager 精确复刻，单次）+ 旧 Dn2Nz     | **挂死**              |
| R16  | **Wait<4>(0)+(16)** + 旧 Dn2Nz + receipt 双向保活握手            | **挂死**              |
| R17a | R16 变体：**Wait 前置到 AllocTensor 之前**                       | **挂死**              |
| R17b | **Wait<3, PIPE_S>(0)**（mode-3 ffts）                            | **挂死**              |
| R19  | 反向测试：AIC**Set<4, PIPE_MTE1>(1)**，AIV Wait；AIC 不等        | **挂死**              |

结论链：

1. **R8 vs R13~R19 的 AIC 侧唯一差异 = "等 AIV 的跨核 flag Wait"一行**（receipt/Set 的有无、Wait 的
   mode/id/pipe/次数/位置均已单变量排除）→ AIC 的任何 flag Wait 都等不到 AIV 的 Set；
2. **R19 证明 AIC→AIV 方向同样不通**（vgager/框架 SyncAll 验证过的 mode-4 C→V 形式）；
3. **同 key 8658 kernel 内，AIV↔AIV 的 mode-0 全核 barrier（id 8）工作正常**（R8 的 AIV 全部到达并退出）；
4. 对照组：key 8693（vgager 旧路径，Conv2dV2_0002，同为 MIX_AIC_1_2）的 mode-4 双向同步正常（09-22 PASS）；
5. 两个 key 的 launch json 逐字段比对无差异（intercoreSync=1、coreType=MIX、taskRation=1:2、blockDim=32）；
6. mode 语义（dav_3510 框架源码 kernel_operator_sync_impl.h 确证）：mode-0/2/3 走
   `ffts_cross_core_sync`/`wait_flag_dev`（跨核消息），mode-4 走 `set_intra_block`/`wait_intra_block`
   （块内）；mode-2/3 的 ffts 消息 flagId 有效位 4 位（0-15）；mode-4 intra 槽 = subBlockId*16 + id，
   AIC 聚合双 subblock 需 Wait(id) + Wait(id+16)（框架 SyncAll 1:2 实现同款）。

即：**挂死根因在 AIV↔AIC 的 flag 传递硬件/固件通路，且仅限本 JIT 编译的 mix kernel（key 8658）**——
这加强了 09-22 设计文档附录 A "JIT 编译的 mix_aiv 段与运行时/驱动交互缺陷" 的怀疑。

### 1.3 当前代码状态（flag 方案干净基线）

- `conv2d_v2_weight_5hd_impl.h`：完整复原为原始 mode-2 同步协议（barrier id=8 / ready id=9 /
  receipt id=10，`BL1SyncLoadQueued` = Alloc→Wait<2,PIPE_MTE1>→From5HD→EnQue→ReadDone 原始顺序），
  保留 OFFSET=0 修复与调试结论注释；
- `conv2d_v2_common_func.h`：清除 E6 残留门控（`GetBlockIdx() != 0x7FFFFFFF`）；
- `conv_iterate_base_impl.h`：清除 R6 通用路径短路门控（AIC 走 5HD 装载分支）；
- `conv_iterate_impl.h`：清除实验注释（保留 5HD→ReduceKPreload 强制，缺陷 #2 修复）；
- 以上已全部同步安装目录（~/cann-9.1.0/opp/built-in/.../ops_nn/ascendc/），编译通过；
- 基线复测：09_22 挂死（与 R9 现象一致，AIC 自旋 AIC 100%/VEC 空闲）。

---

## 2. 定位过程时间线

### 2.1 现场勘察（09-23 08:30 ~ 09-24 02:30）

- 09-23 凌晨（04:43~08:19）已有 ~35 轮前序实验：07:32 编译失败（中间态语法错误）、
  07:40~08:19 七轮 AIC_ERROR；08:19 版本挂死 430s+（ttk op，被中止）。
- plog 解读（08:16/08:18 轮，error 95 "MTE DDR address out of range"）：
  - AIC 全 32 核：error code 0 + **L1 error info 0xa303 非零**，pc 偏移 0x68e8（mix_aic 段尾）；
  - AIV：error 95（MTE DDR 越界），pc 偏移 0x1F34/0x1F7C（mix_aiv 段内），多核同址；
  - 符号表：mix_aic ∈ .text[0, 0x6d58)、mix_aiv ∈ [0x6d58, 0x9538)；无反汇编器（llvm-objdump
    不识别 hiipu 指令、msobjdump 仅 ELF 结构 dump、.o 无 debug line），pc 无法定位到源码行。
- tiling key 8658 模板参数解码（对照 conv2d_v2_tilingkey.h 的 ASCENDC_TPL_ARGS_DECL）：
  FmapTiling=OTHER(2)、WeightTiling=FULLLOAD_BL1(0)、L1PingPong=AL1_OPEN(1)、L0PingPong=ALL_OPEN(3)、
  OutputOrder=M_MODE(1)、IterOrder=MITER_FIRST(0)、WeightUbTrans=OPEN(1)。
- host tiling 日志（plog grep）：`selected=1, kBL1=2304, weightKSize=2304, pbBL1=1, khkw=9, orgCi=256`。
- 关键框架事实核查：
  - `QUE_MAX_EVENT = 8`：本地 HardEvent（FetchEventID）池仅 id 0-7，跨核 flag 与本地事件共享 16 槽，
    11-14 框架保留 → 8/9/10 槽位选择合法；
  - mix12 README：mode-0 全 AIV barrier 无需 AIC 参与（32 blocks 实测 PASS）；
  - conv3d_bp_util_arch35.h：3510 上 AIV 的 `GetBlockIdx() >> 1` = block 编号，即 AIV GetBlockIdx ∈ [0,64)，
    5HD 的 N 分摊（nQuot=256/64=4）数学正确；
  - `WeightUbTransInitKValue/InitNValue`（AIV 骨架 init 复用）为纯标量计算，host 5HD 分支
    bUbKStep=kBL1/bUbNStep=nBL1 保证无除零。

### 2.2 R 系列二分实验（09-24 02:35 ~ 06:15）

实验方法：独立编译期常量门控（`constexpr bool ..._EXP_...`）+ 安装目录热同步 + ttk cst/JIT 现场编 kernel。
每个实验约 1.5~2 分钟（含 JIT 编译 ~40s）。

**第一轮（污染期，结论作废）**：R1（转换禁+同步保留）、R2b（全同步禁）、R3（+AIC 旧 Dn2Nz）、
R4（+AIV Init 禁）、R5 首跑（FmapPreload 强制）连续"挂死"。NHWC 探针同样"挂死"暴露问题：
**挂死 kernel task 残留设备（杀 ttk 进程不清设备侧，AIC 被占 100%），后续 launch 排队假挂死**。

**设备重启后（干净窗口）**：

- 探针（NHWC 用例，不命中 5HD）PASS → 设备健康判据建立；
- R5 复跑：**真挂死** = FmapPreload + fullload + MIX（22 日缺陷 #2 复现，5HD 必须走 ReduceKPreload）；
- R7/R8：**PASS**（AIV 空壳 → AIV 全量，AIC 通用路径），锁定挂死在 AIC 5HD 装载的同步原语；
- R9~R19：单变量排查 AIC 的 Wait 形态（见 §1.2 矩阵），**全部挂死**；
- R12b 一度误判 PASS：compare.log 的 100% 实为 R8 旧记录（未核时间戳）+ w008133 用户 02:51 起
  周期性并发实验（timeout 1200~2400 循环跑 conv2d_ci_e2e_repro）造成排队假象，后修正；
- R21（GM 心跳绕过方案）：实现中编译错误，按指示中止并复原 flag 方案。

### 2.3 复原（09-24 06:00 ~ 06:15）

见 §1.3。基线复测确认：编译通过、09_22 挂死现象与 R9 完全一致。

---

## 3. 方法论教训（补充前序文档 §3）

1. **挂死 task 的设备残留**：MIX kernel 挂死后核被占（AIC 100% 自旋），杀 host 进程不清理；
   自愈约需 10 分钟（实测），期间任何 launch 排队假挂死。**每轮挂死实验后必须等待 + 探针校准**。
2. **共享设备并发污染**：w008133 用户周期性跑实验，两次与本方实验几乎同时 launch，导致 R12/R14
   首跑等假结论。**实验前必须 `ps` 查并发 + 探针，实验后核对 compare.log 条目时间戳/PID**。
3. **结果判读必须自证**：compare.log 的 PASS 记录要看时间戳归属（曾把 R8 的 100% 误读为 R12）；
   STATUS 行缺失 = 未完成（编译失败/挂死），不能默认成功。
4. **编辑后必查语法**：R10 因 edit 引入多余 `}` 提前闭合类作用域，编译失败被误当运行结果。
5. **kill 命令注意进程归属**：共享环境下 kill 循环要过滤用户（对本用户外进程无权限，但避免误伤）。
6. **【09-24 下午补充】编译失败会伪装成运行 FAIL**：ttk 尾部汇总同样打出 FAIL 0/1，必须显式
   grep `compile failure` / error log（E27/E28-1 连续三轮踩坑，"E27 不挂死"假结论曾据此产生）。
7. **【09-24 下午补充】printf 缓冲 ~16KB 尾部截断**：多行/核打印会丢尾部核（61/64 假象），
   计数类打印控制在 ≤2 行/核；输出在运行 stdout（`ASCENDC_DUMP=1`），plog 无。
8. **【09-24 下午补充】探针选型**：NHWC ttk 探针（MIX 32 block）在残留期会排队假挂且无法与
   真挂区分；改用 nchw2fz_dn2nz 单核直调探针（用户指定），挂死后每 5 分钟复测直至恢复。

---

## 4. 遗留问题与后续方向

### 4.1 挂死根因（flag 通路双向失效）

> **【09-24 下午已作废】**见 §5.1：flag 通路完好，根因收敛为 barrier × AIC 5HD 装载路径的
> 相互作用，与 JIT 产物缺陷无关的证据不足。

- 证据已收敛到 **JIT 编译产物（key 8658 mix kernel）与运行时/驱动的交互层**：
  - launch json 无差异、同 kernel 内 AIV↔AIV mode-0 正常、key 8693 的 mode-4 正常；
  - 建议：向 CANN 框架侧提单，附 §1.2 实验矩阵 + kernel_meta 产物（.o/.i/json）；
  - 可选深挖：`--opkernel` 出预编译二进制跑 BIN 模式对比（22 日附录建议 #2，可区分 JIT vs 预编译）；
  - 可选深挖：msprof pcSampling / 设备侧堆栈工具取 AIC 挂死点 pc（当前工具链不支持）。

### 4.2 数据通路待验证项（flag 通路解决后）

- `LoadBL1From5HD` 的 Nd2Nz 参数：`dstNzC0Stride = td->nBL1` 依赖 tiling 的 nBL1 实际值
  （需 = 本 block n 窗口行数才能匹配 BL1 契约 k1 步距；nBL1 值尚未观测到，host 日志未打印，
  可在 flag 通路恢复后用 dump 或 tiling 日志补测）；
- CopyIn 的 MTE2 32B 超读：最后 n 的尾批源跨度 4KB 超出 filter 名义末尾 ~1.2KB（ttk 的 rtMalloc
  多给 544B，2MB 页对齐下未触发保护），存量风险，建议尾批收窄 blockCount 或标量补拷；
- 骨架循环分支（非 fullload shape）的信用量协议未经端到端验证（当前仅 fullload 用例）。

---

## 5. 下午会话（E25~E29，07:00 ~ 11:10）：通路结论推翻与挂死必要条件收敛

- 方法：同 §2.2（constexpr 门控 + 安装目录热同步 + ttk cst/JIT），新增 printf 计数与
  nchw2fz_dn2nz 单核探针（用户指定，替代 NHWC ttk 探针）。
- 代码载体：`WEIGHT_5HD_EXP_SINGLE_SYNC` 选择器（conv2d_v2_weight_5hd_impl.h，0~10）。

### 5.1 结论摘要（supersede §1.2 / §4.1）

1. **§1.2 "flag 通路双向失效 / JIT 交互缺陷" 作废**：E25-1（无 barrier + mode-2 Set +
   AIC Wait）**PASS 精度 100%**——AIV→AIC 通路本身完好。R14~R19 mode-4 数据点疑为 AIV 侧
   Set/Wait 模式失配（AIV 侧代码从未发过 mode-4 Set），"AIC→AIV 方向不通"结论不可靠。
2. **挂死必要条件（实验矩阵收敛，§5.3）**：
   **mode-0 全核 barrier（AIV 侧）× AIC 5HD 装载路径（MTE1 Nd2Nz 读 AIV 并发写入的
   workspace 5HD 区域）**——两者同时存在即挂死（AIC 100%/VEC 62% 稳定签名）。
3. **已单变量排除的因素**：
   - AIC Wait 有无（E28c 无 Wait 也挂）与形态（模板 MTE1 / 模板 MTE2 / 无模板标量流）；
   - AIV Set 管道（PIPE_MTE2 / PIPE_MTE3，E25-1/2 双形态均通）；
   - 同步 id 方案（8/9/10 与 mix12 的 2/0，E29）；
   - AIC 计算流水（全流水与仅装载最小形态均挂，E27 重跑）；
   - **Set/Wait 次数失配**（E28 printf 计数实证完全匹配：AIC 每核每 launch 恰 1 次
     WAIT9，AIV 每核恰 1 次 RS9，SET10/WR10 = 0）；
   - 回执未配对残留（已修复门控 + E28 实证零流量）。
4. **关键对照**：R8（barrier + AIC **通用路径** Dn2Nz 读 filter GM + 无 Wait）PASS vs
   E28c（barrier + AIC **5HD 路径** Nd2Nz 读 workspace + 无 Wait）挂死——差异仅在 AIC 的
   读取路径与目标区域。
5. **疑点指向**（待 mix12 移植验证）：AIC 的 MTE1 Nd2Nz 读 AIV 并发 MTE3 写入的同一 GM
   区域，与 AIV 侧 mode-0 广播（64×64 消息）在 fabric/内存系统层面的相互影响。

### 5.2 API 与机制研究（回答 2026-09-24 早晨 4 个问题）

1. **CrossCoreSetFlag/CrossCoreWaitFlag 用法**（官方文档 + dav_3510 实现源码确证）：
   - Set 双模板参数必填；Wait 默认 `<0, PIPE_S>`；**Wait 的 modeId 模板参数不参与路由**
     （WaitEventImpl 仅区分 mode 4 与非 4，pipe 决定落哪条队列）——conv3d 生产代码即
     `Set<0x2, PIPE_MTE2>` ⇔ 无模板 Wait 配对；
   - mode 0/1/2 显式支持的 pipe：V/M/MTE1/MTE2/MTE3/FIX（不支持显式 PIPE_S/PIPE_ALL）；
     950PR/DT 支持 mode 0/1/2/4；
   - flagId 4bit 截断（0-15），计数 0-15 超限异常；mode-0/mode-2/本地 HardEvent 共享 16 槽
     （mix12 P4）。
2. **疑点1（cube 管道 MTE2/MTE3）**：dav_3510 `IsSplitCubePipe` = {S, MTE1, **MTE2**, FIX, M}
   （**无 MTE3**），`IsSplitVectorPipe` = {S, V, MTE2, **MTE3**}（无 MTE1）——**管道选错侧别
   = 编译通过但静默 no-op**（NotifyEventImpl/WaitEventImpl 的侧别分支均不命中）。原实现
   AIV=MTE3/AIC=MTE1 均合法；后按指示 AIC 侧统一改 PIPE_MTE2（MTE1 装载不被 MTE2 Wait
   门控的保序代价已评估：chunk 互不相交，无数据风险）。
3. **疑点2（batchmode）**：**确认未开启**——conv2d_v2 host 无 `SetScheduleMode(1)`，launch
   json 无该字段。官方文档：mode 0 使用建议开启 batchmode（多流并发死锁风险）；同仓
   deformable_offsets_grad 有先例（`context->SetScheduleMode(1)`）。独立风险项，与本挂死
   无直接关系（独占窗口复现）。ttk cst 链路对该 tiling 输出的传递方式待确认。
4. **生产先例修正**：vgager 旧路径（key 8693）实为 **mode-4**（`CV_ENHANCE_MODE=4`，AIV
   Set/Wait 挂 PIPE_MTE3、AIC 挂 PIPE_MTE1，槽位含 subblock 偏移）——设计文档 §1.2 参考
   工程描述中 "V→C mode-2" 有误；conv3d quant 为 mode-2 + AIV Set PIPE_MTE2 + AIC 无模板
   Wait。**conv 仓 JIT 链路中无 mode-2 + AIV PIPE_MTE3 Set 的生产先例**（mix12 为独立直调
   工程）。

### 5.3 实验矩阵（E25~E29，当前代码、5HD AIC 路径）

| # | AIV（fullload 单轮） | AIC | 结果 | 时间 |
|---|---|---|---|---|
| E25-1 | 无 barrier，Set<2,PIPE_MTE2>(9) | 全流水 + 无模板 Wait(9) | **PASS 精度 100%** | 07:51 |
| E25-2 | 无 barrier，Set<2,PIPE_MTE3>(9) | 全流水 + 无模板 Wait(9) | 不挂（精度 nan，预期内） | 07:52 |
| E25-4 | barrier + Set<2,PIPE_MTE2>(9) | 全流水 + 无模板 Wait(9) | **挂死** | 07:53 |
| EXP=0 复测 | barrier + Set<2,PIPE_MTE3>(9) | 全流水 + Wait<2,PIPE_MTE2>(9) + 回执门控 | **挂死** | 09:26 |
| E27 重跑 | barrier + Set<2,PIPE_MTE3>(9) | **仅一次装载**（跳过全部计算）+ Wait<2,PIPE_MTE2>(9) | **挂死** | 10:32 |
| E28 | 无同步（printf 计数） | 全流水 + printf（无 Wait） | 不挂（计数匹配） | 10:22 |
| E28c | barrier + Set(9) 真实（+打印） | 全流水 + **无 Wait**（printf） | **挂死** | 10:49 |
| E29 | barrier Set<0,PIPE_MTE3>(2) + Set<2,PIPE_MTE3>(0)（mix12 精确方案） | 仅一次装载 + 无模板 Wait<2>(0) | **挂死** | 11:02 |
| （对照 R8，旧代码） | barrier + Set(9) | **通用路径**（Dn2Nz 读 filter GM）+ 无 Wait | PASS | 上午 |

### 5.4 E28 计数实验详情（2026-09-24 用户指示：确认核间 Set/Wait 次数是否匹配）

- 方法：EXP=8 去除全部核间 Set/Wait，原调用点改 printf 计数（`ASCENDC_DUMP=1`，输出在
  ttk 运行 stdout，前缀 `[AIC/AIV Block n/N]`）；AIC 侧另备输出张量标量标记读出通道
  （PipeBarrier 后写 + dcci，落地 3/32，GetPhyAddr 语义/缓存问题未深究，printf 通道已足够）。
- 结果（3 次 launch 汇总）：
  - AIC：32 核 × 每 launch **1 次 WAIT9（序号恒 #0）**，SET10 = 0（fullload 门控生效）；
  - AIV：每核每 launch 1 次 BS8/BW8/RS9，WR10 = 0（骨架循环未执行）；
  - **配对账本平衡**：每 block 2×AIV Set(9) ↔ 1×AIC Wait(9)（mode-2 聚合）、barrier 64↔64、
    回执零流量——**次数失配假设排除**。
- 61/64 打印缺失分析：缺失核恰为 **61/62/63** 且核 60 序列中断（BS8 后截断），日志尾部
  停在核 60——**printf 缓冲 ~16KB 尾部截断**（AIV 547 行 × ~29B ≈ 15.9KB），非未执行；
  R8/E25-1 精度 100% 佐证 64 AIV 全部执行转换（每 AIV 独占 4 channel，缺 3 核必 FAIL）。
  **结论：无 AIV 未执行同步语句**（用户疑点排除；低量打印 ≤2 行/核才可靠）。

### 5.5 编译失败事故与修复（方法论重要）

- **E27 首跑（09:52）与 E28-1（10:11/10:18）三轮"结果"实为编译失败被误读为运行 FAIL**
  （error log "dynamic operator compile failure"；tty 尾部仅见 FAIL 汇总）——E27 首跑
  "不挂死"结论作废，10:32 重跑实测为**挂死**。
- 根因：conv_iterate_impl.h（经 conv_common_func_arch35.h:22 在包含链中先于 5hd 头文件
  解析）引用非依赖名 `Conv2dFunc::WEIGHT_5HD_EXP_SINGLE_SYNC` → 命名空间未定义。
- 修复：门控逻辑移入 `Weight5HDProcessTools::IterateMModeMinimalHook`（模板依赖名方法，
  conv2d_v2_weight_5hd_impl.h），conv_iterate_impl.h 仅做依赖调用 `self->ctx.
  weight5HDProcessTools.IterateMModeMinimalHook(self)`。
- 连带修复/新增（检视发现）：
  - **回执 fullload 门控**（BL1ReadDone）：fullload 时 AIV 从不 Wait(10)，回执 Set(10) 为
    未配对 Set，违反严格配对硬约束——已按 `kBL1 < singleCoreCi*khkw`（直读 tiling，避开
    AIC 侧 group-opt 尾块覆写）门控；
  - AIC 侧 Wait/Set 管道 MTE1→MTE2（用户指示）；
  - printf 基础设施（`#include "utils/debug/asc_printf.h"` + `__asc_aicore::printf`）。

### 5.6 当前代码状态

- `conv2d_v2_weight_5hd_impl.h`：`WEIGHT_5HD_EXP_SINGLE_SYNC = 10`（mix12 方案 + E27 最小
  装载，挂死形态）；选择器 0~10 各形态注释齐备；回执门控 / MTE2 管道 / MinimalHook /
  printf 计数均在内；
- `conv_iterate_impl.h`：MinimalHook 依赖名调用（编译修复）；
- `conv2d_v2.h`：EXP==8 输出张量读出通道（标量写 + dcci，落地率问题未深究）；
- 三文件均已同步安装目录；E29 为最后一次运行（挂死，残留按 5 分钟探针周期监测）。

### 5.7 下一步（2026-09-24 用户指示）

1. **mix12 移植复现**：将 conv2d 场景移植到 `121_test/mix12_multiround_sync.asc`（独立直调
   工程，本机 32 block 实测 PASS）——AIC 侧将标量+dcci 扫描替换为 **MTE1 Nd2Nz 读 AIV
   并发写入区域**（模拟 From5HD），验证是否复现挂死；
2. 复现后基于 mix12 可控变量定位：AIC 读方式（scalar/dcci ↔ MTE1 DataCopy ↔ Nd2Nz）、
   AIV 写入量（marker 级 ↔ 5HD 全量）、barrier 有无、单轮/多轮；
3. E26a（Set(9) 前置到 barrier 之前，全配对）保留作 fabric 干扰方向对照；
4. 备选修复方向（根因短期未定位时）：GM 心跳标记（R21 方案）替代跨核 flag；或 AIC 回退
   通用路径读 filter GM（放弃 workspace 中转，架构回退）。

---

## 6. 晚间会话（E30 系列，11:35 ~ 13:50）：mix12 移植复现 + 环境回归发现

- 方法：执行 §5.7-1。新建独立直调工程 `121_test/mix12_5hd_repro/`（INV-20260924-E30，executor
  委派）：以 mix12_multiround_sync 为基线，AIC 标量扫描 → conv2d 形态 Nd2Nz 读（16 c1 ×
  {ndNum=1, nValue=nWin, dValue=144, srcDValue=2304, dstNzC0Stride=nWin, dstNzNStride=1}，
  dst=LocalTensor(B1)），AIV 增加 conv2d 形态 5HD 写出（每 AIV n 窗口 × 每 (n,8 c1 批)：
  MTE2 DataCopyPad{blockCount=128, blockLen=18B} → MTE3 DataCopyPad{blockCount=8, blockLen=288B,
  srcStride=7}，本地事件 4/5），fivehd 区 2 slot ping-pong（g&1），barrier/数据量/读方式全部
  运行时开关（cfg 8 字 + argv 9 参）。参数逐项复刻 `LoadBL1From5HD` /
  `Weight5HDConvertChunk`。构建 0 警告 0 错误，一次通过。日志：`mix12_5hd_repro/logs/`。

### 6.1 实验矩阵结果（32 block 除注明外；HANG = timeout 120 杀掉）

| # | 配置（aicWork/aivData/barrier） | 结果 |
|---|---|---|
| E30-0 | 0/0/ON（**纯 mix12 基线**，100 轮×10 iters） | **HANG** |
| E30-0b | 0/0/ON（纯 mix12 基线，1 轮×5） | **HANG** |
| E30-1 | 1/1/ON（全复刻 conv2d 挂死条件） | HANG（但被基线污染，不可归因） |
| E30-4 | 1/1/**OFF**（无 barrier） | **PASS**（5/5） |
| E30-2 | 0/1/ON（AIV 5HD 写 + AIC 标量扫描） | HANG（同上污染） |
| E30-3 | 1/0/ON（AIC Nd2Nz 读 + AIV 仅 marker） | HANG（同上污染） |
| E30-6/6b | 1/1/ON，**4/8 block** | **PASS**（5/5，~1.6-1.7ms/launch） |
| E30-5a/b | 1/1/ON，32 block × 10/100 轮 | HANG（污染） |
| E30-5c/d/e | 1/1/ON，**8/4 block** × 100 轮（含 100 iters） | **PASS** |
| 阈值扫描 | 纯基线 0/0/ON：**8 block PASS / 9 block HANG**（精确阈值；与 delay 0/2000、aicWork、aivData 均无关，1 轮即挂） | — |
| E30-t12d | 12 block 0/0/**OFF** | 完成 + viol FAIL（无 barrier 语义必然，非挂） |
| E30-t16 | 16 block 1/1/**OFF** | **PASS** |

**原工程二进制对照（mix12_multiround_sync Sep 21 14:14 产物，未改动）**：32/16 block HANG，
1/4/8 block PASS——**同一二进制，Sep 21 全阶梯 PASS vs 今日 ≥9 全挂**。

### 6.2 核心发现：环境回归（supersede 本窗口内的归因能力）

1. **mode-0 全核 barrier 在当前设备状态下 ≥9 block 必挂**（18 AIV / 27 核起），与 5HD 通路、
   AIC 读方式、轮数、错峰完全无关；barrier=OFF 的全部配置（含 32/16 block 全量 5HD 通路）
   均正常完成。当前窗口内挂死唯一必要成分 = mode-0 barrier × block 数 ≥ 9。
2. **E30 核心命题（脱离 conv2d 复现 barrier × 5HD 挂死）本窗口 inconclusive**：不存在
   "基线 PASS 而 5HD 条件 HANG"的可分离区间（≤8 block 全 PASS，≥9 全挂）。
3. **对 §5.1 必要条件的冲击**：R8 等价形态（barrier + AIC 通用/标量读路径）当前 32 block
   挂死。时间线：早晨重启后干净窗口 R8 PASS（~05:00-06:00，32 block barrier 正常）→
   07:53 起 barrier+5HD 全挂（E25-4/E27/E28c/E29）→ 11:55 起 barrier ≥9 block 全挂。
   两种解释未定：H1 挂死/恢复循环累积致设备渐进劣化（窗口内 8 次恢复均未还原 ≥9 block
   barrier）；H2 协 tenant 09:25 起 forkserver 常驻（其进程无可见 davinci 句柄，弱证据；
   且 02:51-06:15 期间 w008133 周期实验与 R8 PASS 并存，H2 存疑）。
4. **"恢复"≠"干净"**：nchw2fz 单核探针 PASS 只证明单核可用；**9-block 纯 mix12 基线是
   更敏感的设备健康探针**（建议后续采纳为标准健康判据）。

### 6.3 事实修正与工具缺口

- **Nd2Nz 管道归属修正**：CANN 9.1.0 dav_3510 头文件证据（`kernel_operator_data_copy_impl.h`
  ：GM→L1 ND2NZ 用 `set_mte2_nz_para`，"only support CubeCore PIPE_MTE2"）——**GM→L1 Nd2Nz
  走 cube MTE2 指令**，本仓 conv2d 源内"Nd2Nz 走 MTE1 队列"注释（conv2d_v2_weight_5hd_impl.h
  BL1ReadDone 注释）有误；09-24 上午"AIC 侧统一改 PIPE_MTE2"的决策方向与此一致。
  连带：mix12_5hd_repro 的 PIPE_MTE1 回执保序前提不严格成立（Nd2Nz 实为 MTE2 队列），
  多轮 ping-pong 的 WAR 保证需改挂 PIPE_MTE2（单轮无影响，本轮数据未受污染——viol/采样
  校验通过且 ≤8 block 多轮 100×100 PASS）。
- **npu-smi 为假 wrapper**（`/home/y50059782/.../bin/npu-smi`，635B 静态输出脚本，为 TTK
  validator 兼容而设）：本机无真实 npu-smi，AIC/VEC 利用率签名采集能力缺口；E30 各 HANG
  未能采集设备侧签名。

### 6.4 当前状态

- `121_test/mix12_5hd_repro/`：工程完整保留（构建产物 + logs + SUMMARY.md），作为后续
  clean-window 复测载体；禁改目录（ops-nn / cann-9.1.0 / mix12 原工程 / nchw2fz_dn2nz）
  零改动；
- 设备：最后一次探针 PASS（13:44），无残留本用户进程；**≥9 block barrier 挂死状态未消除**
  （未在最后一次恢复后复测，按窗口内 8 次恢复一致行为推断）；
- conv2d 侧代码维持 §5.6 状态（EXP=10 挂死形态），未动。

### 6.5 下一步（待用户决策）

1. **设备复位/重启以恢复干净窗口**（共享设备，需用户协调，尤其 w008133 在线）：复位后
   验收序列——(a) mix12 原工程 32 block × 100 轮 PASS（Sep 21 行为还原判据）；(b) 阈值
   扫描确认 ≥9 block 恢复；(c) E30-0 基线 PASS 后跑 E30-1（32 block 全量 5HD 复刻）；
   (d) 复跑 R8/E25-4 等价对照，复核 §5.1"barrier × AIC 5HD 装载路径"必要条件在干净窗口
   是否成立；
2. 若复位后 E30-1 挂而 E30-0/E30-4/E30-2/E30-3 按 §5.3-2 矩阵分离 → 复现成立，转入
   mix12 可控变量深挖（AIC 读方式三态、AIV 写量两态、barrier、单/多轮）；
3. 若复位后 E30-1 仍不挂 → conv2d 挂死需 conv2d 特有成分（TQue 本地事件/JIT 产物/
   workspace 布局/fmap 流水），下一轮按 E27/E28c 差距面逐项移植；
4. E26a 与备选修复方向（GM 心跳 / AIC 回退通用路径）维持 §5.7-3/4 不变。

---

## 7. 凌晨会话（E31/E32，2026-09-28 03:13 ~ 03:32）：环境重启验证，设计验收通过，问题关闭

- 前提：设备已重启（用户操作）。主会话预检（03:13-03:14）：单核探针 PASS；**9-block 纯基线
  PASS（767 µs/launch）**——09-24 晚"≥9 block 必挂"的环境回归确认消除，干净窗口确立。

### 7.1 E31（executor，03:15 ~ 03:18）：mix12 独立载体矩阵（§6.5 验收序列）

| # | 配置 | 结果 |
|---|---|---|
| E31-0 | 纯基线 32 block × 100 轮 × 10 iters | **PASS**（64.2 ms/launch，Sep 21 行为还原） |
| E31-0o | 原工程二进制（Sep 21 产物）32 × 100 × 20 | **PASS** |
| E31-1 | **全量 5HD 复刻**（barrier + AIC Nd2Nz 读 + AIV 5HD 写，32 block） | **PASS**（1003 µs/launch；复跑 1154 µs、错峰变体 1639 µs 均 PASS） |

全程零挂死零恢复。**"barrier × AIC 5HD 装载路径"猜想在独立载体上未复现**（E31-2/3/4
隔离实验因前提"E31-1 挂"未发生而 not_run，无信息量）。

### 7.2 E32（主会话，03:20 ~ 03:32）：conv2d 本尊，干净窗口复测（日志 evidence/20260928_E32-*.log）

| # | 代码状态 | 结果 |
|---|---|---|
| E32-1/2 | EXP=10（E29 同形态：最小 AIC + mix12 精确同步） | **2/2 不挂**（~60 s 完成；输出恒 1.0 = 跳过计算的预期 FAIL） |
| E32-3/4/5 | **EXP=0（原始完整协议：全流水 + barrier/ready/receipt 全同步）** | **3/3 PASS：PRECISION_STATUS PASS，CST_GOLD 100.0%，CST_PERF ~43.8-44.1 µs，CST_MEM OK，无挂死** |

- 5HD 路由证据链：EXP=10 输出恒 1.0（`IterateMModeMinimalHook` 仅在 WeightUbTrans OPEN +
  M_MODE 分支执行 → tiling key 8658 生效）；workspace=17956864（16MB + 1.125MB 5HD 区，
  launch json + 运行时 [DBG-WS] 行双重确认）。
- **E24 挂死问题关闭**：同 EXP=10 代码 09-24 11:02 挂 / 今日 2/2 过；同 EXP=0 协议 09-24
  09:26 挂 / 今日 3/3 过 + 精度 100%。

### 7.3 根因再归因（supersede §5.1 / §6.2 的悬置）

**conv2d 09_22 的 Sep 23~24 挂死系列为设备环境劣化所致，非 kernel 同步协议死锁**：

1. 同代码同协议：污染窗口 100% 挂（R9~R19、E25-4、E27、E28c、E29、EXP=0 复测，15+ 次）vs
   干净窗口 100% 过（今日 5/5，含完整协议精度验证）；
2. 独立载体三要素复刻（E31-1）干净窗口不挂；
3. 设备级劣化独立确证（09-24 晚纯 mix12 ≥9 block 必挂，重启消除，闲置 3.5 天不自愈）；
4. 劣化链推断：09-23 凌晨 workspace 双重偏移 bug 引发 error-95（MTE DDR 越界）硬件异常 →
   设备同步 fabric 状态受损（mode-0 barrier 可用规模随挂死循环次数渐进劣化）→ 后续所有
   含 barrier 的 kernel 表现为"挂死"，且其恢复（任务级清理）不清除该状态，仅完全重启可清。
5. 设备内部劣化机制（fabric/固件级）未定位，属平台侧问题，建议携 §6.2 证据向 CANN/
   驱动侧提单（含"9-block 纯 mix12 基线"作为可复现探针）。

**§5.1「barrier × AIC 5HD 装载路径」必要条件结论作废**：R8 PASS（~05-06 时）至 E25-4
（07:53）之间无 barrier+通用路径对照数据点，无法排除劣化在 R9~R19 的 11 次挂死循环期间
已经开始；该结论是在已污染设备上收敛的伪必要条件。

**保留的正确修复**（与挂死无关，为 5HD 通路正确性所必需）：WEIGHT_5HD_WS_OFFSET=0、
5HD 强制走 ReduceKPreload（缺陷 #2）、回执 fullload 门控（严格配对）。三者加上干净环境
即得完整可用通路。

### 7.4 验收与遗留

- 原始入口 Conv2dV2_test_09_22：3/3 PASS（golden 100%，tolerance 0.001/0.001）——设计文档
  §12 通过标准 1/2/3 满足；**标准 4（全量 16 用例回归）经用户指示豁免（2026-09-28）**，
  存量回退路径影响面待后续合入前统一回归。
- 代码终态（2026-09-28 12:40 更新）：**实验分支已全部清理**——`WEIGHT_5HD_EXP_SINGLE_SYNC`
  选择器及全部 if constexpr 实验分支（E25~E29 形态）、printf 基础设施（asc_printf include）、
  E27 MinimalHook 门控（conv_iterate_impl.h）、E28 计数读出通道（conv2d_v2.h）、
  `weight5hdLoadSeq` 调试字段（conv2d_v2_api_impl.h）均已移除，仅保留生产语义（原 EXP=0：
  barrier id=8 / ready id=9 / receipt id=10 门控 / AIC Wait 挂 PIPE_MTE2）。四文件已同步
  安装目录；清理后 09_22 复测 PASS、精度 100%、CST_PERF 44.26 µs（与清理前一致，
  evidence/20260928_E33_cleanup_exp0_0922.log）。BL1ReadDone 注释同步修正 Nd2Nz 管道归属
  （cube MTE2，见 §6.3）。
- 遗留小项（不影响验收，后续观察）：MTE2 32B 超读尾行越界名义边界（§4.2，精度已证未受影
  响）；骨架循环分支（非 fullload shape）信用量协议端到端未验证；CIN%16≠0 / fp32 等
  回退路径由 host 条件保证。

### 7.5 方法论教训（补充 §3）

9. **硬件异常后设备状态不可信**：error-95（MTE DDR 越界）类硬件异常发生后，设备同步
   fabric 可能受损且**任务级恢复不清除、闲置数天不自愈**——后续一切运行结果（含"单变量
   对照"）均在污染态上取得，可产生高度自洽的伪根因（本例两次：§1.2"通路双向失效"、
   §5.1"barrier × 5HD"，各耗 10+ 轮实验）。**硬件异常后必须重启设备再继续归因**。
10. **归因实验前先验环境基线**：mix12 阶梯基线（1/4/9/32 block）或 9-block 单点探针应作为
    共享设备调试的标准前置检查；单核探针 PASS 不等于多核同步能力健康。
