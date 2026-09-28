# M=1 探索性研究证据，2026-09-17

本目录保存已完成的研究报告、未入选原型，以及候选筛选过程的证据。**不能把这里的最好单次结果当作最终普通 API 收益，也不能把原型 CPU 验证当作最终包验证。** 最终源码、包、`final_focus` 和最终全量测试由父目录另行记录，未包含在此次归档中。所有设备结果来自 950PR；DT 条目仅为平台参数下的 CPU 求解或模型预测。

归档由显式文件白名单生成，没有递归打包实验根目录，没有复制 ELF、共享库、对象文件、张量输出、原始 profiler trace、私钥或未完成实验。原始报告保持字节不变，内部绝对路径仍表示实验发生时的位置；归档路径见 `manifest.json`。CSV 使用确定性 gzip 压缩，解压内容与原件完全一致。

## 证据索引

| 目录或文件 | 范围和解释 |
| --- | --- |
| `gemv_retest/m1_retest_{0,1,2}.json` | 同 ELF、手动 tiling 的 direct bridge 三轮复测，保留约 9.3% 的原始出处；不是 CMCT 普通 API 对照。 |
| `experiments/api_bridge_same_input.json` | 相同输入 allocation 下普通 API 与 direct bridge 的交替调用。runner 的 side=2 是普通 API，side=0/1 是 direct baseline/candidate。 |
| `experiments/api_bridge_resident.json` | 加入其它驻留输入后的相同输入对照；结合 runner 阅读内存生命周期。 |
| `experiments/cache_sweep.json` | 驻留场景的 cache prefix 扫描。 |
| `experiments/normal_sweep/` | 9 份普通 API 报告，比较 CMCT、原版本和 N64/N96/N128 tiling。 |
| `experiments/normal_cache_sweep/` | 7 份普通 API cache 扫描报告，包括交替 CMCT 控制。 |
| `experiments/n64_confirmation/` | N64 普通 API 三轮确认：7 份单次报告及汇总/任务配置。 |
| `experiments/evicted_sweep.json`、`evicted_all_candidates.json` | 改变缓存状态后的 direct 候选扫描；runner 保留清缓存行为定义。 |
| `experiments/memory_profile/` | `all_tasks.csv.gz` 与必要的 kernel_details、L2、SoC PMU 计数器；对应报告为同级 `memory_profile.json`。计数器采集会扰动时延。 |
| `experiments/l0c_MAIN01.json` | 原 L0C 与两半 ping-pong 原型的隔离对照。 |
| `experiments/priority_sweep.json` | cache priority/prefix 探索，不能据单轮提升推出通用策略。 |
| `l0c_prototype/` | 源码、patch、安全审查及 CPU 地址算术检查；混合 M 与 SWAT 合并边界尚未完成通用证明。 |
| `model_review/` | all-M1、nonresident streaming、halfstage 三个 CPU 原型 patch、构建/分析脚本、矩阵汇总和报告。均不等于最终 3/4 cache 预算版本。 |
| `model_review/events/` | 明确依赖关系的离线事件模型，18 个候选输入、代码、排名和三条事件轨迹。所有 cycles 都是模型值。 |
| `referenced_inputs/` | direct 报告引用且 SHA 匹配的原 runner/manifest。JSON manifest 压缩保存，仅元数据，不含 kernel 二进制。 |

每份设备报告对应 `<报告去扩展名>/all_tasks.csv.gz`。其中保留 duration、variant/side 或 tag、warmup、源 CSV 和源行号，可以追溯每个计时样本。普通 API 报告自身包含输入 digest、设备型号、包路径、精度与样本信息。

## 9.3% 的准确含义

`gemv_retest/m1_retest_1.json` 的 `N64_K512_KL1024_44`：baseline before=50.021146667 us，after=50.101803333 us，candidate=45.408750000 us；相对两端均值，时延变化为 **-9.294022999%**。另两轮同候选为 -9.111085723% 和 -7.571418685%。两侧使用相同 R7 package ELF，改变 tiling；这不是 CMCT 普通 API 的 9.3% 提升。

后续相同 allocation 对照、其它输入驻留、evicted 扫描及普通 API 结果表明，缓存/内存生命周期会改变收益。例如 `n64_confirmation/summary.json` 中 MAIN01 三轮相对 CMCT 的差值为 -4.69709、-0.397245、-0.124443 us，不能只保留第一轮；汇总 MAIN16 还有 +0.382451 us，因此 `main3_no_regression=false`。

L0C 原型在 `l0c_MAIN01.json` 的同 tiling 隔离试验中没有改善：L0C_V4 为 +0.0142%，L0C_N64 为 +0.1065% 时延变化。它不减少 Fixpipe 指令数；本轮没有把它作为有效优化合入。安全审查还明确指出配置块尺寸不能证明 SWAT 所有实际合并块都不越过半 L0C。

事件模型解释了跨 N 保持流水、两 AIV 分片及 ring credit 等依赖，但使用现有常数仍不能稳定预测较大 N64 优势；不能据此调参强制选 N64。`streaming_summary.json` 与 `halfstage_summary.json` 的全部自动 tiling 在各自原型上保持不变；all-M1 原型则可能改动驻留小例的 buffer 选择。详细限制见原报告，最终方案的 CPU 验证另行归档。

## 完整性及 Task 计数

`manifest.json` 对每个拷贝文件记录绝对 source path、source SHA256/bytes、archive path、archive SHA256/bytes 和压缩方式。`task_count_validation.json` 保存分报告和分 variant/side/tag 的计数，`task_counts.csv` 是简表。

此次共 **34 份完成且精度通过的设备报告，100,442 条原始 Task，89,760 条计时样本，10,682 条 warmup/精度检查 Task**。normal 系列每报告 7 cases × (30 warmup + 300 samples)=2,310；direct 系列按报告 `blocks` 的顺序逐块校验。归档时还逐块或逐 tag 从 CSV 重算均值，与报告核对至 1e-8 us。计数只针对导出的目标算子 Task，不代表 profiler 中全部设备操作数量。

本地无 NPU 完整性检查：

```bash
python3 verify_archive.py
```

`archive_research.py` 仅用于来源仍在原位置时重建白名单归档，绝不运行设备实验。归档保留的历史 runner/build 脚本含原环境绝对路径、外部 SDK/bridge/源码依赖；它们用于解释实验，不是脱离环境即可运行的测试包。事件模型的候选输入已保存在同目录 `model_review/events/m1_search_candidates.json`；若离线复算，应在副本中把 model.py 的 SOURCE 改为此本地文件，并把输出写入独立目录，避免覆盖历史结果。
