# Conv2d Small Kernel 性能优化方案（Ascend 5162）

## 1. 背景与范围

- 目标芯片：**Ascend5162A**（端侧，`NpuArch::DAV_5162`，`__NPU_ARCH__ == 5162`，SoC 映射 `ascend5162a`，见 `cmake/soc_arch_variables.cmake`）。注意与 mc62（`DAV_5102`，`__NPU_ARCH__ == 5102`）是**不同 arch**。
- 算子仓目录大部分沿用 `arch35`，5162 适配经 PR #9914（"Conv adaptation for 5162"）以 `__NPU_ARCH__ == 5162` 守卫加入；**本地 master 尚未包含该 PR**（当前 conv 代码内无 `== 5162` 守卫）。
- 涉及模板（三态分发见 `conv2d_v2.cpp` L108–151，5162 上需经适配 PR 激活）：

| 模板 | 文件 | 场景 |
|---|---|---|
| 全载基础版 | `op_kernel/arch35/conv2d_small_kernel.h` | fmap + weight 全量驻留 L1，M/HW 双模式 |
| Cin 切分并行版 | `op_kernel/arch35/conv2d_small_kernel_parallelism.h` | Cin 轴 L1 切分 + L1/L0 多级预取 |
| FM 部分载版 | `op_kernel/arch35/conv2d_small_kernel_fm_partload.h` | fmap 按 Cin 分块载入、weight 一次性全载 |

- arch35 传统数据流：`GM --MTE2--> L1 --MTE1(Load3D/Load2D)--> L0A/L0B --M(Mmad)--> L0C --Fixpipe/MTE3--> GM`；**5162 上该通路不成立**（见 §2）。
- 本方案仅覆盖 conv2d_v2 small kernel 路径，conv3d 不在范围内。

## 2. 5162 芯片规格与适配现状

### 2.1 关键规格（DAV_5162 / Ascend5162A）

| 特征 | 5162 值 | arch35 常规值（当前代码假设） | 影响 |
|---|---|---|---|
| 核数 | **1（单核）** | 多核（如 24/28/32） | 无核间切分，blockIdx 分解逻辑退化为单核顺序执行 |
| L1 | **768 KB** | 512 KB（host 侧 `L1_SIZE=524288`） | 全载/切分容量边界变化，全载适用范围扩大 |
| L2 | **无** | 112–192 MB | GM 访问无 L2 缓解，重搬代价高，L1 驻留价值提升 |
| L0A | **无** | 64 KB（`conv_util.h` L0A_SIZE） | Load3D→A2 通路不存在 |
| L0B | **16 KB** | 64 KB | B 侧预载容量大幅缩小 |
| L0C | **无** | 256 KB | Mmad→L0C 累加器不存在，Fixpipe(L0C→GM) 通路不存在 |
| UB | 128 KB | 248 KB | 任何 UB 中转路径容量减半 |
| VL | 32 B | 256 B（服务器版） | Vector 吞吐为服务器版 1/8，Vector 后处理要避让 |
| Cube MAC 阵列 | B16: 4×16×16（1024 MAC/cyc）；INT8: 4×32×16（2048） | 16×16×16 级基本块 | m/n/k 基本块粒度与 GM0/GN0/GK0 需按新阵列确认 |
| Cube 结果类型 | **固定 int32** | fp32/int32（L0C 可浮点累加） | 浮点输出必经 int32 定点累加 + 搬出降精度 |
| L1 搬出 | **仅 FixPipe，只支持 b8/b16** | MTE1 多路 | 输出位宽约束，fp32 输出路径不可用 |
| BT / mxbuf / ppbuf | 1 KB / 2 KB / 2 KB（FB 改名 ppbuf） | BT 4 KB | bias 经 BT 的路径容量受限（b16 时 bias ≤ 512 通道） |
| SIMT | 不支持 | — | 无影响（small_kernel 非 SIMT），RegBase/NDDMA 可用 |
| Simulator | 无 | — | 验证只能真机 |

### 2.2 对 small_kernel 数据通路的直接影响

1. **L0 层级模型重构**：当前 `MmadAccumulateTile` 的 kL0 预载 + L0A/L0B 半分乒乓 + Mmad 写 L0C + Fixpipe 读 L0C 的整条链在 5162 上不成立。需按 5162 Cube 数据通路（A/B 操作数进给方式、int32 累加器位置、FixPipe 搬出）重设计 kL0 级流水——通路自行设计，**PR #9914 仅作 offset/stride 计算与数据搬运流程的参考，不构成依赖**。
2. **输出路径约束**：Cube 结果固定 int32，L1 仅 FixPipe 搬出且只支持 b8/b16 → fp16 输出必经"int32 累加 + FixPipe 降精度"，降精度在搬出时由硬件完成，**5162 无 fixShiftVal 软件路径**；dtype 范围仅 **a16w16 与 a8w8**（无 a16w8 场景）；现模板的 `L0cT=float` 浮点累加与 `GetQuantPreFp32` 路径在 5162 不可用；VECTOR_QUANT/VECTOR_RELU 的 L1 scale 直读是否保留需按 5162 FixPipe 能力确认。
3. **单核化**：`InitCommon` 的 blockIdx 四维分解（batch→group→N→M）、`singleCoreCo/nIdx_` 分核偏移、`groupDim` 核间分配、ASWT 窗口调度（`conv2d_v2_base_tiling.cpp` L658，且该特性仅判 `DAV_5102`）在单核上全部退化——tiling 搜索空间与 kernel 侧块循环都应按单核重写，反而是 scalar 削减的机会。
4. **无 L2**：`PrefetchCinBlock(0,...)` 跨 N tile 的 fmap 窗口 GM 重搬（parallelism L744–746）在无 L2 下代价直接落到 GM 带宽上，消除重搬的优先级提升。
5. **VL 32B**：small_kernel 把量化/激活内联在 Fixpipe 的设计恰好避开了 Vector 路径，在 5162 上是正确方向，应保持；不要引入 UB/Vector 中转的后处理。

### 2.3 现有代码与 5162 的冲突点清单

| 位置 | 现值 | 5162 应为 |
|---|---|---|
| `conv/common/op_kernel/arch35/conv_util.h` L93–95 | L0A/L0B=64KB、L0C=256KB | L0A=0、L0B=16KB、L0C=0 |
| `conv2d_small_kernel.h` L21–24 | `AL0/BL0_BUF_BYTES = L0x_SIZE/2` 半分乒乓 | 按 5162 通路重构 |
| `conv/common/op_host/op_tiling/arch35/conv_template_utils.h` L184–185 | `L1_SIZE=524288`、`L0C_SIZE=262144` | L1=768KB；L0C 不存在 |
| `conv2d_v2_base_tiling.cpp` L658 | ASWT 仅判 `NpuArch::DAV_5102` | 5162 单核不适用，确认不误开 |
| conv 全域 arch 守卫 | `__NPU_ARCH__ == 5102`（如 fm_partload L282/L348） | 需区分 5102 与 5162（PR #9914 引入 `== 5162` 守卫，如 conv_config.h 的 `IterateParam`） |
| host tiling 侧 | `CalcAL1SpaceSize` 等按 512KB 搜索 | 按 768KB 重算全载判定与双缓冲 |

## 3. 现状基线（已具备、无需重复做的优化）

历史已合入：bias/scale 惰性加载与 MTE1 搬运重叠（#5673）、L0A/B 半分 ping-pong（#4835）、Cin 块 L1 双 buffer 预取 + chunk/batch 边界预取 `PrefetchNextUnit`（#5795）、N 轴 L0B 分裂独立写回、group FIX_MTE2 细化同步（#5795）。后续优化应在该基线上叠加，避免与已有流水设计冲突。其中 L0 级流水部分在 5162 上需随通路重构迁移（§2.2）。

## 4. 优化方案

### 4.1 全局（成员）变量削减，scalar 更轻量

**现状**：基础模板成员约 60 个（块分解、group、L1 偏移链、H/W 窗口等，`conv2d_small_kernel.h` L124–213），全部经 `this` 指针访问；热路径计数器（`l0Pingpong_`、`l1Pingpong_`、`curBatchIdx_`）跨 5 层调用链读写（如 `RunKL0Loop` 尾部 `++` 后 `ProcessCinBlocks` L739/L760 再 `++`），存在栈回写/重载，且乒乓计数与事件 buf 选择两套逻辑并存、易错。

**措施**：
1. 变量分层：按"launch 内不变 / chunk 级不变 / tile 级可变"归类。不变量（`kTotal_`、`cinAligned_`、`orgWin_`、L1 各偏移）在 `Init` 集中计算一次，后续经局部 const 副本下传，热循环不再经 `this` 读取。
2. 热循环计数器全部改为函数内局部变量、单点推进，函数边界用返回值/结构体传递，消除成员读写。
3. 清理仅用一次的中间成员（如各 L1 偏移量只在 `SetupL1Layout` 使用），收敛为局部变量。
4. **5162 单核加成**：blockIdx/groupDim/分核偏移类成员（`nIdx_`、`singleCoreCo` 相关）在单核模板中整体删除，成员数量天然下降。

**收益**：减少 load/store 与 `this` 解引用；提高编译器将热值常驻标量寄存器的概率。

### 4.2 局部变量参数传递，避免寄存器溢出

**现状**：方向正确但矫枉过正——`ProcessCinBlocks` 达 22 个参数（`conv2d_small_kernel_parallelism.h` L676–686），远超标量传参寄存器数，必然发生栈传参/溢出，而该函数每个 N tile × 每 M chunk 调用，是热路径；`MmadAccumulateTile` 用 `bool& needLoadBias` 引用做 in/out 回写（L409）。

**措施**：
1. chunk 级上下文（kernelHxW、padTop/Bottom/Left/Right、hiLoadOff/wiLoadOff、extendParams、groupIter 等 launch/chunk 不变量）收敛为一个栈上结构体，按引用传一次，热循环内只读结构体字段。
2. tile 级可变量（kOff、curCin、buf、ev）保持少量标量参数。
3. 消除引用型 in/out 参数（`needLoadBias`），改为结构体字段或返回值，让编译器自由分配寄存器。

**风险**：参数过少会退回成员变量依赖（与 4.1 冲突），平衡点是"热循环活跃值全局部、上下文收敛传引用"。

### 4.3 去除 TBuf/TQueue，地址 + 偏移手动管理 tensor

**现状**：small kernel 系已无 `TPipe/TBuf/TQue`，采用手工 `LocalTensor(TPosition, offset, size)` + `SetupL1Layout` 偏移链（L544–568），对比通用 `Conv2dBase`（TPipe + TQue EnQue/DeQue 自动同步）省掉了框架层 scalar。遗留问题：
1. 事件 id 靠注释约束复用：`EVT_MTE2_DONE` 与 batch 事件复用 id 2（L30–33）；Parallelism 与基础模板事件空间含义不同（0/1/2 语义冲突）。
2. `SetupL1Layout` 每次 batch 双缓冲判定时整链重算。

**措施**：
1. 建立 constexpr 事件分配表（每模板一份，注明生命周期），杜绝同名不同值（两个文件的 `EVT_WBS_DONE` 值不同）与隐式复用；5162 若采用 BufferID 同步（DAV_35 家族新同步机制）则随适配 PR 一并收敛。
2. L1 偏移链 Init 一次生成，热路径只做 `buf * bufBytes` 加法（现状已接近，保持并固化）。

**收益**：无 EnQue/DeQue 同步指令与 TQue 生命周期管理 scalar；tensor 生命周期显式，可控性更强。

### 4.4 简化全载场景逻辑，fmap/weight 搬运无冗余步骤

**现状冗余点**：
1. `LoadChannelWiseL1FullLoad`（L40–53）每次加载 bias/scale/relu 前先 `InitConstValue` 清区 + `PipeBarrier` 再 `DataCopyPad`——若保证右侧 padding 位不被读取（L1 内偏移已按 32B 对齐、消费端按实际长度读），清区可省，MTE2 上少一写。
2. `LoadBiasScaleL1ForGroup` 每个 vector 参数前后各一对 `SetFlag/WaitFlag<Fix_MTE2>(0)`（L999–1000、1008–1009、1018–1019、1027–1028），最多 8 条同步指令把 MTE2 串行化——这些拷贝目标 L1 offset 互不重叠，可合并为一次下发、一次同步。
3. `CalcKL0()` 运行时因子搜索（parallelism L347–361，最多约 288 次带取模循环）应在 host tiling 侧算好下发（FmPartload 已改为直接取 tiling 的 kL0，Parallelism 仍是运行时算）。

**收益**：全载首路径（group 卷积、bias/scale/relu 打开时）MTE2 排队次数与 scalar 循环显著减少。

### 4.5 kL0/kL1 预加载，指令提前发射，流水更优化

**现状（arch35 通路，对 mc62/5102 有效）**：L0 半分乒乓已就位（`MmadAccumulateTile` L416–461：第 i 轮 LoadAL0/LoadBL0 预取 i+1 块，同时 Mmad 计算 i 块）；Cin 块 L1 双 buffer 预取 + `PrefetchNextUnit` 跨 chunk/batch 预取已就位。

**5162 上的设计要点**（通路自行设计，参考 PR #9914 的搬运流程）：
1. **kL0 级流水重构**：无 L0A/L0C、L0B 仅 16KB → kL0 切分粒度按新 Cube 通路重定义（B 侧驻留 16KB L0B 或 L1 直供），A 侧与累加器的乒乓按 int32 累加路径设计；指令发射次序保证"搬运 i+1 块与计算 i 块重叠"的等价语义。
2. **kL1 级预载保留**：Cin 块 L1 双 buffer + chunk/batch 边界预取逻辑与硬件通路无关，可平移；L1 768KB 使双 buffer 更宽裕。
3. **group 级乒乓缺失**：基础模板 `ProcessMMode` 每 group 先 `Wait<MTE2_MTE1>(EVT_MTE2_DONE)` 再启动计算（L1445–1448），group 间 MTE2 与 M 完全串行；`EVT_GROUP_L1_DONE` 语义已具备，可做 group 双缓冲：group i 计算时预载 group i+1 的 fmap/weight 到对侧 L1。768KB L1 下可行性提高。
4. **N 分裂时 fmap 窗口从 GM 重搬**：Parallelism 在下一 N tile 复用同一空间窗口时执行 `PrefetchCinBlock(0, ...)` 从 GM 重新搬同一块 fmap 到 L1（L744–746）。无 L2 下该重搬直接消耗 GM 带宽——L1 三 buffer 或 fmap 窗口 N tile 内常驻可整窗省掉。
5. **`LoadBiasToBT` 在 N 分裂时每个 N tile 首个 kl0 重复执行**（L439–440），可评估 N tile 间 BT 复用；注意 5162 BT 仅 1KB。

**收益**：多 group / N 分裂（nL0 < nBL1）场景 MTE2 空泡消除，计算对搬运的覆盖率提升。

### 4.6 补充：热循环内循环不变量外提

1. KL0 尾块取模每轮执行：`kTotalFmap_ % tiling_->kL0` 在 `MmadAccumulateTile` L421 / `RunKL0Loop` L412 的循环体内，循环不变——外提一次。
2. `DoLoadBL0` 每次 L0 迭代 3 次除法/对齐（`CeilDiv(curK, GK0)`、`AlignB(curN, GN0)` 等，L1118–1120）——`curN` 相关项 N tile 内不变，可外提。
3. `ProcessHwMode` 每个 N tile 重做 `SetLoadDataRepeat` + `load3dXmTmp_` 重拼（L1343–1349）；Parallelism 每 tile 重建 `InitMmadParams`（L1012–1013）——m/n 中仅尾块项变化，chunk 级建一次、tile 级只改变化字段。
4. `nOff += tiling_->nL0` 等经 `tiling_` 指针循环重读（L1358/L1404），拷贝到局部变量后再自增。

### 4.7 补充：Fixpipe 热路径 GM 标量读消除

`DoCopyOut` 中 `SCALAR_QUANT` 的 `scale0Gm_.GetValue(0)`（L1273）、`SCALAR_RELU` 的 `reluWeight0Gm_.GetValue(0)`（L1262）**每次 Fixpipe 都读一次 GM**，而该值整个 launch 不变——`Init` 时读一次缓存为成员标量（或直接由 ExtendParams 首地址取）。5162 无 L2，GM 标量读延迟全额暴露，此项收益放大。同理 `batchOutOff = curBatchIdx_ * hwOut * effectiveCout` 等 64bit 乘法每次重算（L1211–1226），`hwOut * effectiveCout` 等子项 launch 内不变，可缓存。

### 4.8 补充：Load3D/Load2D 配置字增量更新

`load3dXtBase_` 拼装约 10 次移位 + 或；基础模板 `SetupLoad3DBase` 每 group 一次尚可，但 Parallelism 的 `SetupLoad3DForChunk` **每个 Cin 块全量重拼**（L633–670，`ProcessCinBlocks` L731/L753 两次调用），其中 stride/kh/kw/dilation 全是不变量，仅 `curCin` 变。拆成"base 一次拼装 + 循环内仅更新 CIN 位域"，每 Cin 块省约 8 条标量指令。Load3D 在 5162 上的等价指令形态随适配 PR 确认后平移该优化。

### 4.9 补充：一致性与健壮性

1. **fixShiftVal 判据不统一**：基础模板用 `__DAV_35_FAMILY__`（L390–394、L1229–1233），FmPartload 用 `__NPU_ARCH__ == 5102`（L282–286、L348–352）。matmul 侧已改用特性宏 `__FIXED_POINT_ONLY_CUBE_TO_L0C__`（commit 67dc5f96f），conv 侧建议统一（仅涉及 mc62 等现有 arch；5162 only_l0b 无 fixShiftVal 路径，不受影响）。
2. **L1 布局无容量校验**：基础模板 `Init` 有 `SetupL1Layout(2) > TOTAL_L1_SIZE` 单 buffer 回退（L626–631），但 Parallelism 的 `ApplyL1SplitLayout(2)` 与 FmPartload 直接信任 tiling（`al1BufBytes_ = aL1SpaceSize`），存在 tiling/kernel 错配越界风险——补运行时校验或断言；5162 上 `TOTAL_L1_SIZE`=768KB 与 host 侧 `L1_SIZE`=512KB 的错配必须随适配 PR 一并修正（§2.3）。
3. 事件号集中管理（见 4.3）。

### 4.10 补充：代码规模与指令 Cache

`isNHWCin/out × IsHwMode × WeightFmt × dtype` 模板组合展开出巨型函数，icache/寄存器分配压力大。保持热函数（`RunKL0Loop`、K 循环体）inline，对冷路径（`DoCopyOut` 非热分支、尾块搬运、group 尾部处理）加 `__noinline__` 裁剪体积，平衡 icache 命中与函数调用开销。

### 4.11 补充：5162 专属优化点

1. **单核 tiling 简化**：host 侧核数=1，`batchDim/mDim/nDim/groupDim` 核间分配、ASWT 窗口调度整体退化为单核顺序遍历——tiling 搜索维度减少（kernel 侧 `InitCommon` 块分解同步简化，scalar 直接受益，见 4.1）。
2. **L1 768KB 重估全载边界**：`GetSmallKernelVal()` 的全载判定（`conv2d_v2_base_tiling_tilingkey.cpp` L169–242）按 768KB 重算——更多 shape 落入全载/双 buffer 态，batch 双缓冲命中率上升；`CalcAL1SpaceSize`（`conv2d_v2_api_tiling.cpp` L456–496）联动。
3. **无 L2 的 GM 访问纪律**：所有 GM 重搬点（4.5.4 的 N 分裂窗口重读、跨 batch `SetFmapGmBatch` 切换）优先消除；GM 标量读缓存（4.7）收益放大。
4. **输出 dtype 路径收敛**：fp16 输出走 int32 定点累加 + FixPipe 降精度（硬件完成，无 fixShiftVal）；dtype 仅实例化 a16w16/a8w8，无 a16w8（模板组合减少，代码体积受益，见 4.10）；fp32 输出确认不支持后在 tiling 侧提前拦截（避免运行时 fallback）；VECTOR_QUANT/VECTOR_RELU 按 5162 FixPipe 能力确认，避让 VL=32B 的 Vector 路径。
5. **基本块粒度确认**：B16 4×16×16 / INT8 4×32×16 的 MAC 阵列下，`GM0/GN0=16`、`GK0/C0=32` 常量与 `ml0/nl0/kL0` 搜索空间需按 5162 阵列复核（INT8 的 k 粒度与 B16 不同）。
6. **BT 1KB 约束**：`LoadBiasToBT` 的 bias 通道数上界（b16 时 512）在 tiling 侧加校验。

## 5. only_l0b 新模板建设路线

**决策**：不在 small_kernel 三模板上加 5162 守卫（芯片规格差异大、守卫会引入额外参数与分支劣化热路径、拖累 mc62 回归），而是新建 only_l0b 模板族，参考 small_kernel 的优化手段、day-one 按 §4 原则编写。约束与 small_kernel 对齐：要求一个方向全载 L1（5162 为 768KB），`pad<=kernel`、非 disContinuous、非 C04 等沿用；多 batch、切 kernel（L1 切分/Partload）首期不适配。

### 5.1 结构决策（阶段 1 启动前定稿）

| 项 | 待定内容 | 倾向 |
|---|---|---|
| 目录 | `arch516` 新目录 vs `arch35` + 5162 守卫 | arch516 优先（npu-arch 文档约定），需确认构建系统对 conv2d_v2 per-arch 编译支持 |
| tiling 侧 | host tiling 生成与注册 | **先行不管**：kernel 侧用测试 tiling 数据驱动开发（UT `tiling_def` 方式），PR #9914 合入后直接继承其 tiling 生成与注册（含 L1=768KB、L0B=16KB 等 host 常量修正） |
| tilingKey | only_l0b 分发态枚举 | 类比 `CONV_SMALL_KERNEL` 三态新增，`conv2d_v2.cpp` 分发入口按 5162 守卫；tiling 侧就绪前由测试 tiling 直接指定 |
| 通路定义 | 5162 Cube 数据通路（A/B 操作数进给、int32 累加器、FixPipe 形态、Load3D 等价指令） | **不依赖 PR #9914 合入**：通路自行设计，PR 代码仅作 offset/stride 计算与数据搬运流程的参考 |

### 5.2 分阶段计划

| 阶段 | 范围 | 关键点 | 验收门禁 |
|---|---|---|---|
| 1 | 普通卷积（groups=1）全载，单 batch、无切分 | 打通 GM→L1(NDDMA)→Cube(int32 累加)→FixPipe(b8/b16) 全链路；量化/relu 内联 FixPipe（无 fixShiftVal）；dtype a16w16/a8w8；bias 经 BT（≤1KB）；fp32 输出在 tiling 侧拦截 | 真机功能+精度+性能基线 |
| 2 | group 场景 | group 循环在数据通路外层，按 group 双 L1 缓冲设计（§4.5.3，768KB 下可行） | 多 group shape 精度+性能 |
| 3 | M/N 切分 | L0B 16KB 下 nL0 候选空间重估（N 切分可能结构性必切）；M 切分（ho/wo chunk）与通路无关先行；fmap 窗口 N tile 内 L1 常驻避免 GM 重搬（§4.5.4，无 L2 下代价高） | 切分边界精度+性能 |
| 4 | 全载改切分（Parallelism 类比） | Cin 块 L1 双 buffer 预取 + chunk 边界预取平移；kL1 级流水按新通路重构 | 对比阶段 1 全载的适用边界 |

> 建议将 group（阶段 2）置于 M/N 切分（阶段 3）之前：group 循环便宜且业务优先，M/N 切分需先摸清适配后 Cube 通路再设计。多 batch 双缓冲在阶段 4 之后视需要补。

### 5.3 设计原则（day-one 落地，来源 §4）

1. 变量分层与 chunk 上下文结构体（§4.1/4.2）：成员变量只留 Init 一次量，热循环计数器全局部；参数经栈上结构体引用传递，杜绝 22 参数式溢出。
2. 手动 L1 布局 + constexpr 事件分配表（§4.3）：无 TBuf/TQueue，`LocalTensor(位置, 偏移, 长度)` 直构。
3. 不变量外提、配置字 base+增量、GM 标量读缓存（§4.6/4.7/4.8）：热循环零取模零除法，仅更新变化位域。
4. 量化/激活内联 FixPipe（§2.2.5）：避让 VL=32B 的 Vector 路径。
5. 冷路径 `__noinline__`（§4.10）；单核无 blockIdx 分解、无 ASWT（§4.11.1）。
6. 公共助手（channelwise 搬运、对齐数学、块索引计算）与 small_kernel 共享，仅 fork L0/Cube/Fixpipe 层，控制双模板族维护成本。

## 6. 实施依赖与优先级

**前置依赖**：无——only_l0b 不依赖 PR #9914 合入，kernel 侧即时启动：Cube 通路自行设计（PR 代码仅作 offset/stride 计算与数据搬运流程的参考），tiling 侧暂以测试 tiling 数据驱动，PR 合入后继承其 tiling 生成与注册（§5.1）；§2.3 冲突清单中的 host 侧常量修正（L1=768KB、L0B=16KB 等）随 tiling 继承一并解决。

**执行方式**：按 §5.2 阶段推进 only_l0b 模板建设；§4 各项优化手段不作为对 small_kernel 的独立整改 PR，而是作为 only_l0b 的 day-one 设计原则（§5.3）在各阶段内落地。

**small_kernel 侧独立保留项**（与 only_l0b 并行、互不阻塞，主要惠及 mc62 等现有 arch）：

| 项目 | 内容 | 风险 |
|---|---|---|
| 4.9.1 fixShiftVal 判据统一 | `__DAV_35_FAMILY__` vs `__NPU_ARCH__==5102` 统一为特性宏 | 低，需 A16W16 精度回归 |
| 4.9.2 L1 容量校验兜底 | Parallelism/FmPartload 补运行时校验 | 低 |

**验证方案**：
1. 编译链路：`build.sh --soc=ascend5162a`（5162 无 Simulator，功能与性能验证均需真机）。
2. 功能：现有 ST 用例（`tests/st/arch35/ttk_kernel_conv2dv2_st.csv`，14 条含小 shape/group 卷积）+ UT 全量回归；UT 侧需补 `ascend5162a` SoC 映射用例（参考 `test_conv2d_v2_ascendc_stridewrite_tiling.cpp` 的 MC62CM12AA 样式）。
3. 精度：only_l0b 的 int32 累加 + FixPipe 硬件降精度路径（a16w16/a8w8）需专项精度比对；fp32 输出拦截逻辑专项验证；small_kernel 侧 4.9.1 判据统一单独做 mc62 A16W16 精度回归。
4. 性能：以 5162 真机建立 per-shape 基线，覆盖三模板分发态（全载 / Parallelism / FmPartload）、group 多寡、N 分裂开关、bias/scale/relu 开关的组合；以 AI Profiling 拿 scalar 占比与 MTE2/M 队列空泡作前后对比；单核下无多核负载均衡噪声，基线更稳定。
5. 分批合入：每项独立 PR，先 P0 后 P1，P2 逐项评审（L1 布局变更需 tiling 侧联动评估 `CalcAL1SpaceSize`）。
