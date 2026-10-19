# 融合性能劣化复盘、A5 切块对齐与 v5 修改（2026-10-19 10:36:36 CST）

记录时间：2026-10-19 10:36:36 CST，Asia/Shanghai。分析开始于同日 10:35 前，本记录对应当前工作区的 v5 修改。起始提交：ops-nn `81b7af960`，ops-tensor `6047cfc`。用户确认此前版本 example、ST、perf 的正确性均已 PASS；本轮处理性能，不再把此前设备异常当作当前阻塞。**新修改尚未在 Ascend950 上编译、验证数值或采样性能，不能宣称已达成性能目标。**

## 1. 证据与结论（2026-10-19 10:36:36）

用户以 msprof 对每个算子调用30次取均值，默认 `E28/M1539/K3584/N6144`：

| 路径 | 算子总耗时 | Cube 指标 | Vector 指标 |
| --- | ---: | ---: | ---: |
| CANN9.2 GMM | 140us | 114us | 75us |
| ops-nn SituMxQuant | 31.7us | 不适用 | 28.5us |
| 当前正确性通过的融合版本 | 298us | 115us | 138.5us |

用户已澄清75us是 Vector，提供的字段名为 `aic_vec_time`；没有原始 CSV，本文不擅自替换为其他字段，也不要求用户提供 CSV 后才继续。

- 孤立单算子总耗时相加为171.7us。融合比这个和高126.3us，约73.6%；该和**不是**已实测的两算子连续调用墙钟时间。
- Cube 指标115与114接近，首先应排查向量额外工作及调度气泡，而不是声称矩阵计算量扩大数倍。
- 若 Vector 字段的统计方式一致，75+28.5=103.5us，融合138.5us多35us，说明不能只归因为“把两个已有阶段放到一起”。但这不是准确的分阶段墙钟分解。
- Cube/Vector 指标可能是核间均值、指令执行计数换算等，不等于时间线上互不重叠的区间。**不能将298−115−138.5称为确定的同步时间，也不能由三个数字反推出精确重叠率。**

官方[性能字段说明](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md)区分流水指令指标与任务/核执行时间。未拿到本次文件头时，仅采用用户确认的含义，并保留统计口径的限制。

源码可以确认：当前存在权重 prologue 与 Cube 的 K 片重叠，但 **SiTU/MX 与下一配对块 Cube 的跨块流水没有完整打通**。这是当前最重要的结构局限。

## 2. 到底有没有对齐单算子 M/N（2026-10-19 10:36:36）

不能回答“已经完全对齐”。需区分 host 的基本块参数、device 的实际块宽，以及完整 N 与融合半宽 H。

基线源码：

- `ops-transformer/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_weight_quant_batch_matmul_tiling.h`：基础 M256/N256，最小 N128。
- 同目录 `.cpp`：`CalcResplitTiling`、`CalcFullNumBlocksResplitTiling`、`CalcNoFullNumBlocksResplitTiling`。
- device `weight_quant_basic_block/grouped_matmul_weight_quant_resplit_controller.h`：按专家真实 M 枚举实际 tile，动态选 Kb/Ka。
- `weight_quant_basic_block/basic_api/weight_quant_basic_api_v1.h`：L0 K 选择及 ×64 BF16 搬出。

按这些源码、32 AIC 推导，完整 N6144 的重切分为32个 N192。这里是**本地 A5 源码推导**，不是已读取服务器 CANN9.2 包的 tiling dump；不能把两者说成逐字段实测一致。

M1539 均匀分给28个专家：27个专家55行，最后1个54行。因此虽设 baseM256，每个专家实际只有 M55/54 一个块。

| 项目 | A5 GMM 源码推导 | 修改前融合/v5 legacy切块 | v5默认 aligned | v5 wide 对照 |
| --- | --- | --- | --- | --- |
| 调度 N 范围 | 完整6144 | 半宽3072 | 半宽3072，块宽从完整N基线获得 | 半宽3072 |
| host baseM | 256 | 256 | 128 | 128 |
| 该业务真实 tile M | 55/54 | 55/54 | 55/54 | 55/54 |
| 单半矩阵实际 N | 192 | 96 | 192 | 256 |
| 每专家任务 | 32个独立GMM块 | 32个gate/up配对块 | 16个gate/up配对块 | 12个gate/up配对块 |
| 每专家半矩阵GMM调用数 | 32 | 64 | 32 | 24 |
| Kb L1 | 256 | 512 | 256 | 256 |
| Ka L1（该真实M下） | 512 | 512 | 512 | 512 |
| L0 K（该真实M下） | 128 | 256 | 128 | 128 |
| SiTU 输出行宽 | standalone另行分块 | 96补到128 | 192，无补齐 | 256，无补齐 |

v5 默认对齐的是**实际 M55/54、N192、动态 Kb/Ka/L0 K**。host baseM仍不同，组间轮转、gate/up配对、单目标UB结果搬出、SiTU分工也不可能与独立GMM完全一样。

为什么不把 baseM 也直接设256？配对 gate/up 各保留一个128KiB L0C区，要求 `baseM * tileN * sizeof(float) <=128KiB`。256×192不满足，128×192满足。本业务真实 M 没有因此改变；大 M 则会改变权重重复加载，不能忽略。

“32”来自平台32个 AIC，加上旧策略试图对**每个专家的半宽**都切满核，不是 SiTU 数学要求32份。专家之间本来可以凑足任务：新方案28×16=448个配对任务，在32核上每核14个，已有足够并行度。

## 3. 计算流程与为什么会慢（2026-10-19 10:36:36）

当前每个配对块的实际关系是：

```text
AIV: gate权重展开/scale搬运 ---> up权重展开/scale搬运 ---> Drain/交出共享UB
         | K片ready/free流水         |                        |
AIC: gate MMAD ----------------> up MMAD ----------------> 两路Fixpipe -> 等待DONE
                                                               |
AIV:                                         等待READY -> SiTU -> MX -> 输出完成 -> DONE

随后双方才处理下一配对块。
```

### 3.1 有哪一种掩盖，缺哪一种

权重 prologue 通过两个 B-L1 槽、ready/free 跨核标志与 MMAD 重叠；这是已有 GMM 能力。

但 `kernel_wqgmm_situ_mx.h::RunCube` 在 `RunPairToUb` 后执行 `WaitEpilogueDone()`，下个 tile 在这之后才开始。`RunVector` 先完成两半 prologue，再 `DrainForEpilogue()`、释放UB，等待结果，做 SiTU/MX 并通知 DONE。

因此这里并非“Cube算下一块的同时，Vector处理上一块结果”的完整流水。Cube在本块后处理阶段会停；Vector又承担下一块必须先提供的权重展开，形成额外启停。

### 3.2 为什么不直接删除等待

权重预处理和 epilogue 都从本 AIV 的 UB 低地址分配，地址有意重用。若 Cube 结果尚在UB中做激活，下一块 MTE2/展开覆盖它，会产生精度或设备错误。只做 `MTE3->V` 依赖也不能阻止标量继续发后续 MTE2；v4已为此保留实际标量栅栏。

这次没有删除 `DrainForEpilogue`、UB release、READY/DONE、输出完成等待，也没有恢复非法的双目标 BF16 转换。性能不能通过取消必要依赖来“优化”。

### 3.3 N96 放大了向量工作

旧 SiTU 以64个 FP32 lane 为一段：每行96个真实数仍执行两段，第二段只使用32个lane；同时将输出行补到128，MX扫描完整补齐行，并执行零填充。

以28行、N96为例：实际2688个数，MX却扫描3584个数。N192时，同样的完整业务数据不再有这些空洞。

对整个 M1539/H3072，旧MX扫描 `1539×32×128=6,303,744` 个BF16位置；新默认扫描 `1539×16×192=4,727,808`。**扫描位置减少25%，不是总耗时必然减少25%。** FP32向量数学分段数也从每行32×2=64段降为16×3=48段。

旧融合的 Vector 指标还包含 FP4展开、ScaleB转置、SiTU、多次MX/VF调用等。不能把融合138.5us全部当成standalone SiTU的28.5us被放大。

### 3.4 小块增加交接和固定成本

默认均匀分组下，旧28×32=896个配对块，v5 aligned为28×16=448个。每块两半结果各写两个AIV，单目标结果搬运从3584次降为1792次；AIV epilogue调用从1792次降为896次。tile级scalar调度、READY/DONE/UB ownership交接、ScaleB窗口启动及A/scaleA分块加载调用也随之减少。

没有声称所有权重字节或 MMAD 指令都减少一半：N翻倍使 Kb由512降256，每半K循环从7变14；全局K片计数仍为 `896×2×7 = 448×2×14 = 12,544`。矩阵乘加总量不变。这也解释了为何原观测Cube耗时变化很小。

没有时间线，不能准确宣布以上哪个环节“贡献了多少us”；已确认的是源码依赖和冗余工作，性能贡献需 A/B 证实。

## 4. v5 实际改了哪些代码（2026-10-19 10:36:36）

### 4.1 先对齐基线实际块宽，不默认冒进到 N256

`grouped_matmul_situ_quant_tiling.cpp` 让原 N-resplit helper 接收主块/最小块参数，默认仍128/64。新增 `GetAlignedBaselineN` 按完整 N、基线256/128配置重算一次，只有结果是统一块宽、64对齐且能均匀切分半宽，才允许采用。

新增纯 host/device-independent 的 `grouped_matmul_situ_quant_perf_policy.h`：要求 `ceil(totalM/E)<=128`、总M不小于E、全局专家×N任务足以覆盖AIC、N块数在1..255。符合时采用 baseM128；否则保留旧 M256/半宽重切分。

内部新进程对照开关 `GMSQ_TILE_POLICY`：

- `aligned`，默认：优先用完整N基线推导块宽；A5业务为192。
- `legacy`：强制旧切块，不回退旧二进制或数学实现。
- `wide`：在小M、任务数等条件也满足时试N256，仍有保护回退。

三种策略共用同一个新内核与紧凑prologue；legacy是**同包切块对照**，不等于逐指令还原原v4包。切换环境必须新进程，不能在已缓存executor的进程中改环境后当作有效A/B。

### 4.2 宽N前先解决UB资源约束

原 prologue 预留：packed输入80KiB、展开输出128KiB、两组bias共4KiB、转置ID1KiB、ScaleB输出两槽共32KiB，总预留245KiB。之前N<=128只使用ScaleB输出槽的部分，最大实际末尾237KiB，仍在240KiB内；原“248KiB硬件上限”的注释不能当作950真实容量。

N192/K3584下旧地址图的最大活动末尾为239.5KiB，尚未越界；但N192/K>=4096为241KiB，N256/K3584为243KiB，直接放大N并不具备通用安全性。

`ops-tensor/.../wqgmm_mx_ub_policy.h` 新增可独立测试的存储策略；`GroupedWeightPrologueMx` 增加默认false的第四模板参数。只有本融合适配器传true：展开输出4槽改2槽，总输出池128→64KiB，完整prologue预留为181KiB。输入4槽、ScaleB两槽、每槽 `MTE3->V` 完成保护和双L1信用协议保留。interleaved输出stride从1024变512，转换VF与UB→L1均从tensor layout取stride，不是只改总字节数。

其他调用者仍默认false，4槽和原地址图不变；未修改其他算子入口、standalone SiTU、全局构建或SDK。

epilogue `MAX_TILE_N` 放宽至256，但每AIV最大元素数固定16384，物理UB仍121344B。M256/N128、M128/N192、M128/N256都受L0C/UB界限约束。**这两个阶段依然共享UB，并未因为prologue变小而自动获得独立双缓冲。**

### 4.3 对齐密集行改成连续向量循环

`ops-tensor/.../epilogue/tile/arch35/situ.h`：当真实列宽等于补齐列宽且为64的倍数时，按 `rows*N/64` 一条连续循环处理，使用全掩码；原来是逐行循环、每行多次更新mask。N192/N256采用新路径，N32/N96等带尾掩码路径保留。

逐元素FP32多项式、Exp、Div、Select、乘法顺序，以及BF16 RINT、MX每32值分组和量化配置未改；不降低精度阈值，不换近似公式。GMM切块会改变累加调度，不能据此保证所有数据逐bit一致，仍需现有单算子精度对照验证。

### 4.4 性能脚本明确30次区间

`benchmark_cann92_single_vs_fused.py` 保留实际 CANN GMM→standalone SiTU 对照、同一组输入及正确性前检。新增：

- event结果额外报告 `mean_us`，原median保留；event测得的是调用序列时间，含潜在host供给间隔，不冒充kernel duration。
- `--profile-target gmm|situ|fused|sequential`：前检、warmup后只在MSTX `gmsq_measure` 内调用目标30次，退出，不再运行4组event测试。
- `--profile-launches` 默认30，sequential每次两算子；预检和warmup不在这个range，但普通全进程采集仍会看到它们。
- MSTX能力或range创建失败时报清楚，不静默把全程序当成测量区。打印切块策略标签；它只说明请求策略，实际fallback以host tiling日志为准。

官方[msprof op区间筛选示例](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/extended_functions.md)支持MSTX范围和launch-count。普通msprof与msprof op选项不可混用。这里不把新脚本定义包装成“用户原来的30次统计一定错了”。

## 5. 理想总耗时应不应该接近Cube（2026-10-19 10:36:36）

方向正确，但条件必须齐全。理想稳态吞吐近似：

```text
每块稳态时间 ≈ max(Cube工作, 权重预处理+SiTU/MX的Vector工作, 关键搬运/标量资源需求)
总时间 ≈ 填流水 + 多块稳态 + 排空/最终输出
```

权重预处理和SiTU都在同一批AIV上，不能把两段Vector当成可彼此完全重叠的独立引擎。想靠近115us，必须把融合Vector总工作压到Cube附近或更低，并让它们在时间上重叠。

当前138.5>115，所以在口径可比的前提下，单靠重排不改工作量也不能承诺115us。若优化后接近基线向量工作75+28.5≈103.5，Cube主导才更有希望；103.5也只是参考，不是对新内核的预测。有限任务、填充排空、FIX/MTE/标量等待决定总耗时一般仍高于单独Cube指令时间，140us GMM本身也不等于114us Cube。

实现完整跨块掩盖至少需要：

1. 给仍在使用的epilogue输入/工作区和下一块prologue分配不冲突的UB区，必要时缩小M或动态排布，而不是把当前181+118.5KiB静态相加塞进240KiB。
2. 区分“结果已从L0C安全搬入UB”“SiTU已不再读输入”“输出MTE3已完成”等资源释放时刻；按缓冲区生命周期返回不同信用。
3. Cube可以在Vector处理上一块时计算下一块；Vector需要安排下一块权重供给与上一块激活/量化，避免AIC刚启动就因缺下一K权重而停住。
4. 对跨专家、M尾、空专家、K窗口切换及退出分别核算信用，并通过正确性回归和时间线证明重叠。

**本轮没有实现或宣称实现上述完整异步调度。** 当前交付是保留正确性约束的切块/向量开销优化与可重复A/B工具。仅“对齐N/M”也不自动提供掩盖。

## 6. 为什么之前的改动没有解决这次性能问题（2026-10-19 10:36:36）

v2/v3主要修共享UB所有权、标量发令边界，v4修非法双目标BF16转换和FP4展开后遗漏×64；用户现在确认正确性通过，应承认这些修复的效果，而不是把它们继续称为全部失败。

此前性能设计/说明的不足：

- 沿用了A5重切分算法形式，却将输入N从完整6144改成半宽3072、主块上限128，**算法相似不代表实际tile对齐**。README还残留GM-workspace阶段的旧流程，容易误导判断。
- 为保证UB安全采用配对块串行交接，恢复了正确性，却没有完成异步跨块调度；将权重预处理与Cube的重叠泛称“融合流水掩盖”不准确。
- 小M时仍努力给每个专家切满32核，忽略跨专家已有足够任务；未充分算出N96补128和VF重复启动的成本。
- 本地只能做host合同检查，不能用这些检查证明CANN设备编译、精度或性能。此前没有板端计数时不应预先保证性能。

本轮新增证据是用户全部PASS后的实际性能数据，以及沿tiling→scheduler→MMAD→FIX→SiTU/MX逐段对照。不是将此前所有历史精度问题强行归因为同一性能原因。

## 7. 本机验证与未验证项（2026-10-19 10:36:36）

本轮本机通过：

- `tests/compile/check_situ_header.sh`：SiTU头文件在devkit8/9 include分支实例化；1536种scale归属；48组参考descriptor；生产同步helper；1536组真实single-target store helper的M/N/stride/×64合同；512种FP4 nibble映射；21672组生产切块策略和两槽地址不重叠检查。
- Python compile测试30项：含实际host resplit函数提取编译/执行，覆盖6144→192、3072→96及多N/专家数；MSTX范围前后顺序、30次调用数、默认/回退策略、21个case选择等。
- host UT更新8个case的期望：A5及M1024走M128/N192；大M21504、M1保留旧策略。**CANN/gtest host UT未在本机运行。**

新增两项设备回归：`mx_compact_k4096`、`mx_compact_k_tail4160`，均E4/N6144，分别检查完整ScaleB窗口及跨窗口尾K。原9个业务shape保持，回归从10增为12，`--suite all`共21个；验证wrapper额外跑legacy N96与wide K4160。

开发过程中新加的resplit测试最初错误要求“预留tile宽总和等于N”，触发失败；A5 AlignUp分支允许最后块预留补齐、device按真实N截断。修正测试为核对真实裁剪区间覆盖，不为迁就测试修改已有生产重切分行为；修正后30项通过。

本机无CANN/NPU，以下仍必须在服务器验证：新模板/布局设备编译、example、21项实际精度、两种A/B分支以及30次性能均值。新marker为v5，用于诊断核验配套源码/安装包；正常精度PASS不能只靠marker得出。

## 8. 上板对照步骤（2026-10-19 10:36:36）

同步ops-nn和ops-tensor两仓的本轮改动，再编译安装；只更新Python不会替换device kernel。示例安装根目录用用户此前的路径，`.run`文件名以实际产物为准，不把多个通配安装包一起执行：

```bash
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950
# 执行本次生成的唯一目标.run，安装至 /home/100957539/ori/custom
source /home/100957539/ori/custom/vendors/custom_nn/bin/set_env.bash

GMSQ_TILE_POLICY=aligned bash matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh \
  /home/100957539/ori/custom
```

wrapper包括真实单算子精度对照及event性能；msprof核时间另用新进程采集。默认业务与同包旧切块对照：

```bash
GMSQ_TILE_POLICY=aligned msprof op --mstx=on --mstx-include=gmsq_measure --launch-count=30 \
  python3 matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py \
  --profile-target fused --profile-launches 30

GMSQ_TILE_POLICY=legacy msprof op --mstx=on --mstx-include=gmsq_measure --launch-count=30 \
  python3 matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py \
  --profile-target fused --profile-launches 30
```

同样将target换成gmm、situ分别采集；wide供进一步对照，不预设优于aligned。两算子链用 `--profile-target sequential`，30次链共60个算子，launch-count相应60。工具选项以服务器CANN9.2 `msprof op --help`为准。

如果继续用普通msprof全进程采集，应按MSTX时间范围筛选目标调用；前检也会执行GMM/SiTU/fused，warmup也会执行所选目标，不能把全进程同名记录统统平均。MSTX范围只表示测量窗口，不会让应用不再执行前检。

验收记录均值、样本数、Cube/Vector同口径字段、实际tiling、精度通过与否；确保同卡/频率/负载/预热及profiler模式一致。先看Vector与total是否一起下降，Cube是否不劣化，再判断是否需要独立缓冲调度的下一阶段。**当前没有新板端数字，不填预计的115/140/171us作为已测结果。**

## 9. 仍然存在的局限（2026-10-19 10:36:36）

- 完整跨块SiTU/MX掩盖尚未实现；N对齐不是最终调度架构。
- 小M保护基于总M/E的shape信息，并不知道device group_list的实际倾斜。极端一个专家承载几乎所有行时，baseM128可能较M256增加权重重载；因此不保证所有分布都更快。
- 单专家/任务过少、大M和混合基线N尾块主动回退；不是所有shape都强制N192或N256。
- 两槽虽然受独立MTE3事件保护，仍改变融合实例的局部缓存/发令行为，需要上板检查是否引入搬运等待；legacy对照不是原四槽二进制的完全还原。
- SiTU连续循环也作用于融合中的N64/N128密集块，不能因大M切块未变就宣称大M性能一定不变。
- 安装的CANN9.2 GMM可能与本地ops-transformer源码版本不同。要声称“包内tiling完全一样”，仍需服务器实际tiling证据；本轮只能给出源码对齐。
- 正常公开接口、dtype、NZ格式、MX分组、BF16舍入、×64恢复、精度容差均未放宽；不靠换INT8/改变输入/略过正确性测试获得速度。
