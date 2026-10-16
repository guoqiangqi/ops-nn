# 融合异常再次复查、v3 交接及分段诊断（2026-10-16 16:36:00 CST）

记录时间：2026-10-16 16:36:00 CST（Asia/Shanghai）。依据本轮三张截图，复查当前最新组件实现。开始时 ops-nn HEAD 为 `458f31c81`，两个仓库工作区干净。本轮只改本融合算子、它使用的 ops-tensor 组件路径及相关测试/文档；未改 standalone `quant/situ_mx_quant`、其他算子、全局构建脚本，没有回退旧 workspace 实现。

> 复测更新（2026-10-16 17:41:24 CST）：IMG_7849证明v3 stage1及设备探针通过、stage2失败，因此当前阻塞收窄到新增结果搬运，不是设备初始化或SiTU/MX计算。继续审核确认双目标模式+F322BF16违反约束，并发现UB路径遗漏旧GM搬出的×64恢复。v4改为单目标scalar64→BF16，详见[2026-10-16 17:41:24 修复记录](2026-10-16_17-41-24_fixpipe_dual_target_and_scale64_v4.md)。本文v3分析为历史过程，不应继续作为唯一根因结论。

## 1. 必须先纠正结论（2026-10-16 16:36:00 CST）

**前一版 v2 没有被证明解决设备异常；用户的最新实测直接说明，至少当前已安装融合路径仍然失败。不能把本文新增的同步握手再宣布成已证实的唯一根因或已上板修复。**

当前本机为 macOS，没有 CANN 编译器、torch/torch_npu 和 Ascend950，无法替用户执行设备编译和上板验证。下面明确区分“截图事实”“源码缺口/保守加固”“尚未验证的根因”。本轮交付了代码修改及可执行的分段定位手段，但最终 507015 是否消失、19 项精度是否通过、性能是否保持，都要由健康设备实测，不以本地 UT 代替。

## 2. 三张新截图不是同一个失败阶段（2026-10-16 16:36:00 CST）

| 时间及操作 | 实际失败位置 | 可得结论 |
| --- | --- | --- |
| 16:08:55，6 项 host UT | 全部通过 | 只证明被测 tiling 输出满足断言；没有执行融合设备 kernel |
| wrapper 中 example 命令 | 只有 Run example Options/Examples 用法文本 | 少了 `eager cust` 位置参数；example 当时没有真正执行，不能算通过 |
| 16:10:18，`mx_odd_final_expert` | `[BASELINE-GMM-PASS]`、`[BASELINE-SITU]`、`[FUSED]` 后的同步报 507015 | GMM 数值预检已通过且非零 probes=384；standalone SiTU 后的同步也完成，执行到融合后才异常。首个需要查的仍是融合路径 |
| 16:11:45，`mx_shared_ub_reuse` | 第一次 `tensor.npu()`，`LazySetDevice` 报 507033/E39004/TsdOpen | 尚未执行本次 GMM、SiTU 或融合 kernel，不能据此判断该 case 精度或 UB 复用是否通过 |
| 16:15:59，显式带 `eager cust` 的 example | `aclrtSetDevice(DEVICE_ID)` 报 507033 | 同样没有到 workspace 查询或算子执行阶段，不是新的 shape/tiling 失败 |

时间先后与“前一个异常后设备/服务未恢复”相符，**但仅凭图片不能证明 507015 是后面 E39004 的唯一原因**，驱动/设备服务本身的问题同样需要排除。不能以“再开一个 Python 进程”替代设备恢复。

华为官方对 [E39004](https://www.hiascend.com/doc_center/source/en/canncommercial/850/maintenref/troubleshooting/atlaserrorcode_15_0135.html) 的解释是 AI CPU scheduler 初始化异常，需要设备日志/技术支持。这里只用其故障类别，不把其他 CANN 版本的文档当作本机 9.2 的唯一病因。AI Core 的 PC/指令定位可参考官方 [AI Core Error 信息解析](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/maintenref/troubleshooting/troubleshooting_0515.html)。本轮没有执行设备 reset、重启驱动、杀进程、清理用户日志等操作。

## 3. 为什么前面的修改没解决（2026-10-16 16:36:00 CST）

1. **验证层级混淆。** tiling UT 不会运行 AIC/AIV；C++ stub 只核对方法可解析和发令参数，不会模拟 MMAD、Fixpipe、硬件计数器、核间时序。它们通过不能推出“编译调用和精度都已通过”。此前表达若给出这个印象，应更正。
2. **直接从错误现象推断了过多根因。** 507015 是设备执行异常的上层结果；同步栈不是故障指令的 PC。旧的 AIV timeout/trap 可以提示同步、地址或指令问题，但不能唯一锁定 UB 覆盖。v2 增加真实 M、M→FIX fence、prologue drain 等有相应源码依据，却没有板端证据证明它们就是这次失败的充分修复。
3. **v2 没有明确建模共享 UB 的双向所有权。** Vector 在 drain 后等待 Cube 写完，Cube 却未直接等待两个 Vector 宣告释放 UB。本轮补齐这条显式边。必须同时承认：原来 B-ready→MTE1→M→M_FIX 可能已提供相关传递顺序，因此“缺少显式边”本身不等于“已证明 v2 实际发生覆盖”，更不能据此宣布 507015 必定消失。
4. **把进程隔离误当成设备隔离。** 原 parent 遇到子进程设备异常还继续后续 case。设备/服务级异常可以跨进程持续，结果是一串 507033，并非后面每个 shape 都重新触发了融合错误。
5. **wrapper 的 example 命令确实写错。** `build.sh --run_example` 需要位置参数 `eager cust`。只检查退出码不足，因为当前脚本错误用法可能打印帮助后返回 0。此前没有覆盖这种假成功分支。
6. **“当前 Python 源码”不等于“当前设备安装包”。** JIT 只编译 ACLNN adapter，不重编设备 kernel。v2 宏只约束打包时的头文件，无法鉴别当前加载的已安装包。截图不提供已安装 kernel 的协议版本，不能指责用户装错，也不能无证据排除此项。

因此本轮不是再重复“加 barrier 就修好了”，而是补交接、修验证、提供设备分段执行证据，保留尚未闭环的部分。

## 4. v3 共享 UB 交接（2026-10-16 16:36:00 CST）

正常生产模式仍是 MXFP8×MXFP4、一个 mixed-core launch、左右两半分别留在 L0C、不写 BF16 GM workspace。切块、布局、SiTU 数学公式、精度阈值、输入类型和业务 shape 列表均未修改。

新增 `UB_RELEASED=5`，第二个 AIV 对应 AIC 侧 flag 为 21。已有权重通道仍用 0/1；epilogue READY 用 4/20、DONE 用 6/22。硬事件编号与跨核 flag 不是同一命名空间。

每对 tile 的顺序：

```text
AIV0、AIV1                           AIC
左/右权重 prologue  --------B-ready----> 两半 MMAD，返回 B-L1 credit
回收尾部 credit、MTE3→S drain
各自发 UB_RELEASED(5) -------------> 等 flag 5 和 21（PIPE_S）
                                     再发两次 L0C→UB Fixpipe
等 READY(4) <----------------------- FIX 发 READY(4/20)
SiTU + MX + 输出完成
各自发 DONE(6) --------------------> 等 DONE(6/22)，再做下一对 tile
```

Cube 的 UB-release wait 放在**两半 GMM 已经发出之后、两次 Fixpipe 之前**，不能移到 RunPair 之前，否则 AIV 等 Cube 消费权重、Cube 等 AIV 做完 prologue，会形成循环等待。AIV 的 release 放在 `DrainForEpilogue()` 之后，再等 READY。只发自己本地 flag，Cube 等两个 AIV，不用 AIV0 替 AIV1 宣告释放。

`BLAZE_GMSQ_UB_HANDOFF_VERSION` 提升到 3，ops-nn 薄适配器要求 >=3。现有普通 GM/UB 输出路径不调用 `RunPairToUb`，源码搜索中该入口调用者仅是本融合 kernel。没有更改其他算子的行为路径。

这属于保守同步加固。每 tile 增加的握手可能影响性能，不能承诺维持此前 140us；须在完整精度通过后测量。

## 5. 不再盲猜：设备分段诊断（2026-10-16 16:36:00 CST）

新增 `--diagnose-pipeline`，默认用本次首个融合失败的 `mx_odd_final_expert`（E=2,M=3,K=3584,N=64，groups=[2,1]）。阶段顺序为 **1→2→3→0**，每段一个新进程，任一段非零退出立即停止；并不宣称进程切换可以恢复设备。

| 阶段 | 执行内容 | 故意不执行 | 成功能证明什么 |
| --- | --- | --- | --- |
| 1 | 相同 tile 调度、权重/scale prologue、左右 MMAD、credit/drain、交接控制 | L0C→UB 数据搬运、SiTU、MX/输出 | 此组算术/搬运/同步路径能完成；不证明 GMM 数值正确 |
| 2 | 阶段1 + 两次 Fixpipe 和 UB READY/DONE | SiTU、MX/输出 | 加入结果搬运后能完成；不证明 UB 值正确 |
| 3 | 阶段2 + SiTU BF16 tile 计算，V→S 完成栅栏 | MX 和数值输出 | 加入 SiTU 后能完成；不证明公式数值一致 |
| 0 | 完整融合；同输入执行 CANN GMM→standalone SiTU 并比较 | 无 | 才是该 case 的正常精度测试 |

前三段没有正常数值输出，不能计时，不能打印成精度通过。设备在 y 前六字节写 `47 4d 53 51 03 stage`（十六进制前四字节为 GMSQ），Python 同步后验证协议版本/阶段号，日志明确输出 `DIAGNOSTIC-SYNC-PASS` 和 `NO accuracy/performance conclusion`。标记由设备执行，不是 Python 自说版本；用 `DataCacheCleanAndInvalid` 刷新 GM 标记缓存。**若某段在同步前就失败，拿不到标记，仍不能据此证明安装包是 v3。**

内部使用 `GMSQ_DIAGNOSTIC_STAGE=0..3` 传给 host tiling，只复用 `GmsqSituParams` 的一个 reserved byte；结构大小保持 12 字节、总 tiling 保持 80 字节，不增公开属性、ACLNN 参数或输出。正式生产默认 0。每段新进程避免 executor/tiling 缓存复用掩盖环境变量切换。

不要手工长期 export 此变量：ST 对未显式请求的非零诊断环境报错，perf 遇非零值直接拒绝计时。诊断是开发工具，不是退化输入/数值替代方案。

段2/3/0失败只将范围收窄到相对上一成功阶段新增或改变的路径，**并不严格证明上一阶段数值正确或新增指令就是唯一病因**。例如段1失败还可能涉及 prologue、MMAD、scale、调度、credit 或安装包，需结合首条设备故障 PC；不应再凭一个阶段名下定论。

## 6. 验证和 perf 脚本具体修正（2026-10-16 16:36:00 CST）

- 新增共用 `tests/device_health.py`：实际执行 set_device、int32 张量分配、H2D、同步、D2H 校验。`is_available()` 和设备名不是健康证明。探针在所有自定义算子和计时前执行。
- 硬件/初始化异常统一退出码 2；数值不一致和普通前端调用错误仍为 1。识别 507xxx、E39004、AICPU scheduler、TsdOpen、aicore exception 等。此分类用于中止后续验证，不负责诊断错误码的唯一根因。
- CLI parent、pytest 和分段诊断在设备故障/子进程异常退出时停止；普通数值失败可以由独立子进程继续其他 case。未运行的 case 不是 PASS，也不重复归类为精度失败。
- ST `--benchmark` 先对同一 case 完整做精度对比，成功后才预热计时；perf 独立脚本保留原来 GMM/SiTU/fused 各步同步的数值预检。
- wrapper 自动 source 本次指定安装前缀下 `vendors/custom_nn/bin/set_env.bash`；缺文件立即失败。它不负责重新打包设备 kernel。
- wrapper 正确使用 `... grouped_matmul_situ_quant eager cust ...`，还要求 example 日志出现实际同步成功标志，不认可只有用法文本的退出码 0。
- wrapper 顺序：设备探针→host UT→odd-final 分段诊断及其完整精度→shared-UB 完整精度→example→精度 guard→19项完整精度→A5/M1024 perf。任一失败停止。19项仍是 10 个回归 + 9 个业务 shape，包含 A5 M1539、历史 M1/128/512/1024/21504/25600/516096/512000。

## 7. 修改文件范围（2026-10-16 16:36:00 CST）

ops-tensor：

- `include/blaze/gemm/kernel/situ_mx_sync.h`：UB-release 两端及 SiTU-only V→S fence。
- `include/blaze/gemm/kernel/kernel_wqgmm_situ_mx.h`：v3、prologue release、阶段传递/分支。
- `include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h`：仅 paired 入口增加 UB-release wait 和诊断跳过 Fixpipe。
- `include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h`：仅诊断 stage3 在 SiTU 后返回。

ops-nn：本融合的 host tiling、tiling data、adapter、entry、ST/perf/wrapper、CPU检查。没有删除 fusion-local SiTU 快照；没有修改其他算子源码、全局构建文件或 torch_npu/op-plugin。

## 8. 本地验证与边界（2026-10-16 16:36:00 CST）

执行：

```bash
bash matmul/grouped_matmul_situ_quant/tests/compile/check_situ_header.sh
python3 -B matmul/grouped_matmul_situ_quant/tests/compile/test_latest_comparison_contract.py
python3 -B matmul/grouped_matmul_situ_quant/tests/compile/test_device_health.py
bash -n matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh
git diff --check
git -C ../ops-tensor diff --check
```

结果：头文件双 include 分支、960 项 scale 字节归属、48 项 baseline descriptor、生产同步 helper 发令和 valid/padded M 检查通过；15 项契约检查、8 项故障流程检查通过；shell 语法及 diff 检查通过。tiling 结构大小有 C++ static_assert。故障流程检查用真实 shell 执行 wrapper，但 build/python/NPU 被明确替换为 mock，不伪造硬件 PASS。

新增测试覆盖帮助文本退出 0 被拒绝、设备初始化失败不分配/不执行自定义算子、硬件失败停止后续 case/perf、数值失败允许隔离继续、分段顺序与遇错停止、诊断不能计时、UB-release 在双 MMAD 之后/双 FIX 之前。开发测试中一次 argparse mock 未正确替换真实 `sys.argv`，两项测试最初报 NameError；修正 mock 后15项通过，不涉及设备运行失败。

**未完成：CANN9.2设备编译、example真正执行、950分段结果、19项板端精度、真实性能。这里没有把 stub C++ 编译扩大成完整 kernel 模板编译。**

## 9. 服务器执行方式（2026-10-16 16:36:00 CST）

首先让维护者按机器正常管理流程恢复到设备初始化/小张量探针可以通过的状态；有其他任务时不要自行 reset 整卡或重启驱动。当前照片的 507033 发生在算子之前，改融合 kernel 不会直接修复该初始化错误。保留首条 507015 的原始日志，不要反复运行覆盖线索。

同步 **ops-nn 和 ops-tensor 两个仓库** 的修改，确认构建输出 `Find ops-tensor source dir` 指向包含 v3 文件的目录。构建优先选同级 `../ops-tensor`，否则取 third_party；不要只复制 Python 文件。执行：

```bash
cd /home/100957539/ori/ops-nn
unset GMSQ_DIAGNOSTIC_STAGE
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950
# 使用本次实际生成的 .run 完成安装，安装前缀仍为 /home/100957539/ori/custom。
# 不要把下方 source 当成重新编译/安装设备 kernel。
source /home/100957539/ori/custom/vendors/custom_nn/bin/set_env.bash

# 一条命令：分段定位、19项精度、example及两个业务性能对比；任一失败即停。
bash matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh /home/100957539/ori/custom
```

只做最小定位：

```bash
python3 matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --diagnose-pipeline
```

若探针失败，尚未测试融合；若 `[PIPELINE-DIAG-STOP] stage=...`，不要继续在失效设备上跑全套，保留同一次启动的完整日志。若4段通过，只证明这个最小 case；仍要继续 wrapper 的其他精度/性能检查，不能直接宣布全部业务验证完成。

## 10. 尚不能下的结论（2026-10-16 16:36:00 CST）

目前不能宣布“已找到 507015 唯一具体指令”“v3必然消除异常”“全部业务精度已通过”“性能没有下降”。本轮确定修复的是 example 验证假成功和设备故障后的测试传播问题；内核增加显式交接并提供可验证分段路径，**剩余根因须由健康950设备上的结果继续闭环**。这比把仍无板端证据的假设写成已解决，更符合当前证据。
