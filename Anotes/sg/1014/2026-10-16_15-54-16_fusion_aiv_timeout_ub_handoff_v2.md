# 融合 kernel AIV 异常复查与 UB 交接协议 v2（2026-10-16 15:54:16 CST）

记录时间：2026-10-16 15:54:16 CST（Asia/Shanghai）。本轮依据用户提供的 IMG_7844.jpg、IMG_7845.jpg，继续修正当前 Phase B/C/D 组件版本，不回退 workspace 版本，不修改其他算子的实现。

> 复测更正（2026-10-16 16:36:00 CST）：用户16:10:18实测 odd-final 在融合后仍报507015，因此本文 v2 不能视为设备修复成功。随后 shared-UB/example 是初始化507033，不是各自 kernel 精度失败。旧 wrapper 缺 `eager cust`，帮助文本退出0不能算example成功。当前修正、v3显式交接及分段定位见 [2026-10-16 16:36:00 最新复查](2026-10-16_16-36-00_fused_fault_reaudit_v3.md)。UB覆盖仍非已证实唯一根因。

## 1. 图片已经证明什么，不能证明什么

### 1.1 Example：已过 workspace 阶段，失败在融合设备 kernel

IMG_7844 的设备记录时间为 2026-10-16 15:26:42。日志明确给出：

```text
error is aivc error, core id is 3
errorStr: timeout or trap error, subErrType: 0x4
retCode=0x26 [aicore exception]
fault kernel_name=GroupedMatmulSituQuant_..._high_performance_0
rtStreamSynchronize execution failed, reason=aicore exception
```

因此不能继续把这次错误解释成 `GetWorkspaceSize=161002`，也不能再要求用户先修改 scale shape。它已经进入融合 kernel 执行。`timeout or trap` 是日志原文，不足以区分具体是哪一条 wait 超时或哪条 vector 指令 trap；仅凭照片中的 PC 和寄存器值，没有对应实际二进制/设备 trace，不能唯一映射到源码行。

### 1.2 Perf：两个单算子前置执行已成功，失败定位到融合同步

IMG_7845 中的运行环境为 torch 2.10.0+cpu、torch_npu 2.10.0.post4、CANN 9.2.0。`+cpu` 不表示本测试在 CPU 执行：NPU 由 torch_npu 接入，图中确实调用了 CANN 设备算子。

已有成功证据：

```text
[CANN-GMM-PROVIDER] .../cann-9.2.0/lib64/libopapi_transformer.so
[BASELINE-GMM-PASS] perf_preflight: packing/scale checked against CPU, nonzero probes=1203434
```

逐行核对拍照版本脚本：第 346 行运行 SituMxQuant，第 347 行同步；第 348 行运行融合；第 357 行再次同步，异常发生在第 357 行。因此这份日志不仅证明 CANN GMM 正常，也表明 standalone SituMxQuant 的那次同步已经返回。不能把它说成基线 GMM、SiTU 或 format-cast 失败。

`shared_weight` 的 Torch format=30 是 uint8 五维原始字节载体的 base format，不等于传给 CANN 的 ACL format。适配器建立的实际 ACL descriptor 是 FLOAT4_E2M1/FRACTAL_NZ；GMM 与独立 CPU 的非零数值校验已通过，不能仅凭 Torch carrier format=30 就再更改权重打包。

ST 没有本轮独立截图，不能声称其每一个失败都已由这些照片唯一解释；它调用同一个融合 kernel，本轮一起修正，并继续逐 case 独立进程验证。

## 2. 本轮核对发现的确定缺陷

### 2.1 把单流水等待误当成整个共享 UB 生命周期的等待

旧融合代码的三个边界是：

- AIV `WaitEpilogueReady` 使用 `CrossCoreWaitFlag<4, PIPE_V>`。
- AIC `WaitEpilogueDone` 使用 `CrossCoreWaitFlag<4, PIPE_FIX>`。
- epilogue 末尾使用 `MTE3_V`，然后从函数返回并继续下一 tile。

这在 950 上不能表达“整个阶段完成后才能复用 UB”。官方 [CrossCoreWaitFlag 文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/ascendcopapi/docs/api/SIMD-API/%E5%9F%BA%E7%A1%80API/%E5%90%8C%E6%AD%A5%E6%8E%A7%E5%88%B6/%E6%A0%B8%E9%97%B4%E5%90%8C%E6%AD%A5/CrossCoreWaitFlag_ISASI.md) 明确区分：950 的 pipe 参数生效，只阻塞指定流水；A2/A3 的该参数不影响功能，会阻塞全部流水。本地 asc-devkit 对应文档也明确支持 950 模式 4 的 PIPE_S。

本算子两阶段实际复用了同一片 UB：

| 使用者 | UB 物理区间，KiB | 生命周期 |
|---|---|---|
| prologue packed FP4/scale staging | 0～80 | MTE2 写，V 读 |
| prologue expanded FP8 staging | 80～208 | V 写，MTE3 读入 L1 |
| SiTU/MX epilogue 输入与输出临时区 | 0～118.5 | FIX 写输入、V 计算、MTE3 读输出 |

`MTE3_V` 只建立 MTE3→V 依赖，不使 scalar 控制流在函数返回前等待 MTE3。后续 tile 的 MTE2 仍可能提前取得旧 prologue 的 buffer credit，覆盖上一 tile 的输入/输出临时区。一个 pipe 上有 wait，并不意味着所有读写共享 UB 的 pipe 都受保护。

这是可从代码和 API 语义确认的共享 UB 复用缺口；不应进一步跳成“已经证明每一个 507015 都是它造成的”。尤其 example 的单核单 tile 不一定经过下一 tile 的复用路径，因此还需要同时检查首次/退出交接，而非只修复跨 tile 一处。

### 2.2 将 Fixpipe 的偶数 M 补齐带进了 GM 输入读取

`GetInputTensor` 为 split-M Fixpipe 将 M 向上补齐为偶数；旧 `BlockMmad::Run` 从这个输出 tensor 的 M 取 `blockParam.mL1Size`，再用同一个值读取 A/scaleA。

例如最后专家只有 M=1，输出 Fixpipe 需要的 physical M=2，不代表 X 真有两行。旧代码会按 M=2 构建 GM slice，读到专家边界之外，末尾专家还可能越过整个输入分配。大多数偶数 M case、以及只测 scalar scale 地址归属的检查，都不能覆盖此问题。

本轮将 paired fusion 的计算 M、A/scaleA GM load M 改为 `tensorA` 的真实行数；只有 Fixpipe 搬出使用补齐的 M。M=1 与 M=2 的 L0C 16 行分形 stride 相同，dummy 行可以搬出但不能当成真实输入读取，也不会由 AIV 写回为有效行。

### 2.3 手工 SoC 初始化入口没有显式最终排空

当前 entry 只调用 `InitSocState()`，没有 TPipe 对象提供末尾清理流程。原实现直接在组件返回后退出，未明确排空最后的跨核通知及剩余流水。

本轮在两种 linear-beta 模板调用之后统一增加 `PipeBarrier<PIPE_ALL>()`。本地 asc-devkit 的 `data_copy_l0c2ub` mixed-core 样例也在 kernel 结束前显式进行全流水同步。这个修正明确了退出合同，并不意味着仅凭截图就能证明缺少这一行是本次 trap 的唯一原因。

## 3. 修改后的设备执行顺序

保持 tile 内融合、FP4→FP8 prologue、双 L0C、SiTU/MX 组件和 N-resplit scheduler，不恢复 BF16 GM 中间结果。

```text
AIV: 左/右 weight prologue → 排空最后两个 AIC credit + MTE3→S
AIC: 左/右 MMAD → M→FIX 显式 fence → 两半 L0C→UB → READY
AIV: S 等 READY → SiTU/MX → 输出/scale UB→GM → MTE3→S → DONE
AIC: S 等两个 AIV 的 DONE → 下一 tile
```

### 3.1 新的交接组件

新增 ops-tensor `include/blaze/gemm/kernel/situ_mx_sync.h`，统一实现：

| 信号 | 发送端 | 发送 pipe / flag | 接收端 wait |
|---|---|---|---|
| epilogue READY | AIC | FIX，4 和 20 | 每个 AIV：模式4、PIPE_S、local flag 4 |
| epilogue DONE | 每个 AIV | MTE3，local flag 6 | AIC：模式4、PIPE_S、6 和 22 |
| output store completion | AIV 本核 | MTE3_S，event 7 | scalar 等待后才返回 epilogue |

原 K 循环的 AIC/AIV weight ready / L1 credit 同步仍沿用组件，不替换为全局核屏障，也没有让全部 32 个 AIC 相互等待。READY/DONE 仍是一个 AIC 和它的两个 AIV 之间的局部握手。

### 3.2 Prologue 排空与 credit 收支

在原 prologue 新增可选方法 `DrainForEpilogue()`，只有本融合调用。它消耗最后 `min(cvLoopIdx,2)` 个 outstanding credit，再使用 event 6 的 MTE3_S 等待，使 UB→L1 读者结束后才交接 UB。

paired tile 的两个半矩阵 K 分块数相同，总迭代数是 `2*ceil(K/kbL1)`，必为偶数，因此下一个 pair 的 B-L1 槽位回到 0。排空后重置 credit window 的 `cvLoopIdx_`，但不重置 UB 四槽、scale 等实际循环索引，否则会破坏各槽 hard-event credit 对应关系。

已有单算子不调用新方法，仍保留原有连续流水和析构排空。空专家不进入 tile，也不凭空多发或少等一组 READY/DONE。

### 3.3 Paired L0C 使用显式 M→FIX，而非隐式 unitFlag

当前融合本来就先完成两半 MMAD，再开始两半 Fixpipe；没有依赖 MMAD/FIX 同时操作同一半 L0C 的细粒度并行。因而 paired 模式改为：

- MMAD 的 unit_flag 关闭。
- 两半 MMAD 后增加匹配的 `SetFlag/WaitFlag<HardEvent::M_FIX>`。
- 两次 L0C→UB 的 unit_flag 同样关闭。
- FIX 完成后通过 READY 交接 UB，scalar DONE 等待保护下一个 tile 的复用。

依据本地 UnitFlag 文档，它按 512B 内存块维护可读/可写状态；不能把它当作 GM 边界检查或整个 UB 的所有权协议。本次显式同步是为了消除这条延迟 paired 写回路径对隐式 L0C 状态的依赖，不把 unitFlag 机制本身称为 SDK bug。

GM/普通 UB 单算子模式不改变 unitFlag、真实计算或调度。源码搜索确认目前 `RunPairToUb` 与新 drain 方法的调用者只有本融合 kernel。

### 3.4 构建版本约束

组件 kernel header 标识 `BLAZE_GMSQ_UB_HANDOFF_VERSION=2`；ops-nn 薄适配器要求版本≥2，避免新 nn 入口悄悄编到旧交接协议组件。这个标识只验证编译时 header，不验证服务器上已经安装的 .run；后者仍要重新打包、安装、source，并启动新的 Python 进程。

## 4. 为什么之前的修正没有解决这次错误

1. CeilAlign/CMPMODE 修的是编译名称查找，不可能修复已进入设备执行的 wait/trap。
2. storage shape、Float attr、ND/NCL 和错误信息修的是调用合同。现在截图表明已能进入 kernel，不能继续拿同一个参数类原因解释后续设备异常。
3. small-tile `PIPE_M` 修的是同一 L0C 的连续 K 累加，不能保护 AIV 的共享 UB，也不能代替阶段 scalar fence。
4. scale 写回范围修正和非零数据修正针对错误结果/测试覆盖，不能使错误的跨流水依赖自动正确。
5. 上轮错误地把 `MTE3_V`、`Wait<PIPE_V>` 当成了函数返回/整个阶段的完成条件，未按 950 的 per-pipe 语义审核共享 UB 生命周期，这是本轮应承担并纠正的核心审查遗漏。
6. 旧 host smoke 只检查 SiTU 头文件和 scalar 地址范围；不会执行跨核 flag、MTE2/MTE3 或 kernel 退出。即使 source-pattern 测试通过，也不能证明设备调用或精度通过。本机缺少 CANN 和 950，之前未取得真实端到端验收结果。

本轮修复覆盖了上述可确认缺口，并把 paired 同步改为保守明确的协议；**照片仍不足以证明所有失败的唯一硬件根因，更没有新版本已在 950 上通过的证据**。这点不能用“预计通过”替代。

## 5. 测试与脚本同步修改

- 新 `situ_mx_sync_test.cpp` 直接包含生产 `situ_mx_sync.h`，用 host instrumented API 记录真实 helper 发出的 mode/pipe/flag/event，检查两个 AIV 映射和 scalar fence；不是重新手写一份生产同步函数。
- 检查 M=1～256 的真实/偶数补齐 M，确认物理 L0C stride 相同但 GM load 不扩大。
- 新增 paired credit 收支测试，覆盖 M 阈值、N32/64/96/128、K64/256/512/3584/4096/4160/8192，连续五个 tile pair，确保每个 pair credit 清零且 B/scale 双 buffer 回到一致槽位。
- 新增 `mx_shared_ub_reuse`：E1/M513/K512/N6144，同一核连续处理多个 M tile，不能只验证每核首个 tile。
- 新增 `mx_odd_final_expert`：E2/M3/K3584/N64，groups=[2,1]，直接覆盖末尾单行专家。
- `--suite all` 从17项增到19项；原9个业务 shape 不变。
- Perf 对 GMM、standalone SiTU、fusion 各自打印 launch/synchronized 标记，fusion 后立即同步，后续不再需要靠移动后的行号猜测阶段。
- Example 增加融合 launch 和成功同步标记，不把 workspace 成功当成设备成功。
- `verify_installed_arch35.sh` 在 example 和19项精度之后，继续做 A5/M1539 与 E14/M1024 的精度预检和性能对比；任意一步失败立即返回非零。

本机实际通过：SiTU 两个 include 分支 smoke、960组 scale layout、48组 GMM descriptor、新生产 sync helper 编译运行、256组行 stride，以及9项 host contract/data 检查、Python/shell 语法、两个仓 diff 格式检查。

**没有执行**：真实 SDK 设备编译、新 .run 安装、950 上的 example/ST/perf。新增 trace/accounting 检查不是硬件模拟器，也没有模拟向量数值结果；不能把这些 host PASS 写成板端精度 PASS。

## 6. 文件范围与板端执行

ops-tensor 必须同步以下5个文件，其中第一个是新文件：

```text
include/blaze/gemm/kernel/situ_mx_sync.h
include/blaze/gemm/kernel/kernel_wqgmm_situ_mx.h
include/blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h
include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h
include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h
```

ops-nn 修改仅在 grouped_matmul_situ_quant 的 entry/薄适配器、example、测试和对比脚本，以及 Anotes 文档内；`quant/situ_mx_quant`、其他算子和全局 CMake 不改。

构建系统优先选取同级 `../ops-tensor`，若没有则进入 third_party 拉取/checkout 固定提交的分支。不要只把新组件文件散放到 build_out，也不要仅同步 ops-nn；核对构建输出中的 `Find ops-tensor source dir`。

按截图中的服务器目录，执行：

```bash
cd /home/100957539/ori/ops-nn
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950
# xxx.run 替换成这次实际生成的包名
./build_out/xxx.run --install-path=/home/100957539/ori/custom
source /home/100957539/ori/custom/vendors/custom_nn/bin/set_env.bash

# 一条命令执行 host UT、example、19项精度，以及 A5/M1024 两组性能预检和计时
bash matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh /home/100957539/ori/custom
```

若只想先快速检查新增漏洞场景：

```bash
python3 matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --only mx_shared_ub_reuse
python3 matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --only mx_odd_final_expert
```

## 7. 性能影响与当前剩余局限

保留 K 内 B prologue/Cube 的双 buffer 重叠、同一个 mixed-core launch、双 L0C 和 BF16 tile 不落 GM。新增 fence 在 tile 所有权/退出边界，不在每个向量元素上加同步，也没有全核 barrier。

但这是一版更保守的正确性交接协议，scalar 阶段串行化和关闭 paired unitFlag 可能改变性能；没有板端数据，不能保证仍是此前 140us，也不能保证绝不劣化。应先完成 example/精度，再比较最新性能脚本输出。后续若需要恢复跨 tile 预取，必须为下一 tile 分配不与 epilogue 重叠的独立 UB 区，并证明相应 credit/地址生命周期，而不是撤掉所有权 fence。

此外，当前函数没有融合内部 BF16 debug 输出接口，最终数值不一致时不能仅凭测试结果断言错误发生在融合内部 GMM 还是 SiTU；真实模型数据/专家分布和更多随机种子仍需要补充验证。
