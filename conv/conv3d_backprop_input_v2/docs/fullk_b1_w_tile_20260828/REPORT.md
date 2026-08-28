# Conv3DBackpropInputV2 共享 1D W-tile FullK B1 跳零迁移结果报告（Conv3DTransposeV2）

## 1. 结论

按照“停止新方案探索、恢复已证明有效的 FullK B1 完整覆盖跳零方案、迁移到库上既有 1D W-tile 并做全量收尾”的最终指令，本轮只保留 pure-AIC 的 FullK+bias 子分支；V4/V5、pure-AIV、mixed-AIC/AIV 均未迁入库上代码。

- 冻结 48 例执行、性能、OOB、精度记录均为 `48/48`，无 `not run`。
- 以项目冻结 BF16 门禁 `close ratio >= 99.9%`、有限值、OOB 通过计，精度 `48/48 PASS`；TTK 更严格的原生逐元素状态为 `35/48 PASS`，两种口径均完整保留。
- 全 48 例 baseline 几何平均延迟 `133.626 µs`，candidate `40.887 µs`，几何平均加速比 **3.268x**，达到最终整体 `>=3x` 目标。
- 新 `1D_W_TILE_DENSE_FULLK_BIAS` 12 例几何平均 **15.863x**；其中 9/12 达到 1.5x，007/043/045 分别为 1.410x/1.302x/1.457x。
- 历史 canonical20 逐例 `>=1.5x` 门槛为 `0/20`，未通过；其几何平均为 1.037x。根据最终“停止探索、以本方案收尾”的指令，本轮不再开启新结构优化，失败项原样记录。

## 2. 事件与时间

| 事件 | UTC 时间 | 改动/目的 | 结果 |
|---|---|---|---|
| E001 | 2026-08-28 14:30:05 | host 构建命令预检 | `--ophost --ops` 组合不合法，未编译；改用仓库支持的 host 构建入口 |
| E002 | 2026-08-28 14:30–14:37:07 | 编译库上 host/tiling | `libophost_nn.so` 构建成功 |
| E003 | 2026-08-28 14:37:18–15:33:36 | 首轮 opkernel 批量构建 | 全部 40 个 high-performance 配置通过；并发 TTK 时 optional HF32 配置因共享 OPC debug 目录报 `Another process is using this dir`，非源码错误，随后停止并发 |
| E004 | 2026-08-28 15:12:30–15:14:23 | 备份并热替换 candidate host/source/kernel | 完成；原安装态文件均备份 |
| E005 | 2026-08-28 15:14–15:16:15 | 4 例首轮冒烟 | pre-launch 动态编译失败：安装 closure 缺 `conv3d_backprop_input_v2_init_output_arch35.h`；无 kernel launch |
| E006 | 2026-08-28 15:16:43–15:21:23 | 补齐同版本 closure 后重跑 4 例 | 4/4 执行、OOB、冻结精度通过；023/047 命中新 FullK+bias，010 保留 W-tile，001 正确回退 |
| E007 | 2026-08-28 15:27:42–15:43:51 | 同口径全量 48 例精度+性能 | 48/48 有效；整体几何平均 3.268x |
| E008 | 2026-08-28 15:44:37–16:39:23 | 无 TTK 并发的 opkernel 构建复验 | high-performance 40/40 通过；HF32 0–4、39 通过，HF32-5 被上轮遗留 stale lock 阻断，非源码错误 |
| E009 | 2026-08-28 15:46:19 | 恢复测试前 CANN 安装态 | host/wrapper/key/目标 `.o/.json` 与备份逐字一致；新增头文件移入可恢复备份，安装路径恢复 absent |
| E010 | 2026-08-28 15:47 | kernel 严格同步扫描 | 1 file，0 findings |
| E011 | 2026-08-28 16:40:48–16:45:57 | HF32-5 stale lock 恢复与串行补编 | 核对记录 PID 已不存在，将 lock 移入报告备份；重生成 binary script/config 后单配置 `asc_opc` exit 0 |
| E012 | 2026-08-28 16:49 | 提交并推送有效源码 | commit `b644bc50bf7bcfb0533e7e25644cbb9a6e0e62dd`；`origin/split-win` 推送成功，远端 hook PASS |
| E013 | 2026-08-28 17:00–17:15:27 | 中文注释、交付材料整理与最终 host 复编 | 关键准入、tiling、B1 跳零、数据流和事件状态机均补充中文注释；有效材料归并到本目录；`bash build.sh --ophost -j8` PASS；历史无效产物清理 |

## 3. 最终代码改动

最终实现位于 `Conv3DBackpropInputV2` 的共享 tiling/kernel 目录；`Conv3DTransposeV2OneDimWTileTiling`
与 SmallKernel、FullLoad 等模板一致，仅通过继承共享实现并注册到自身模板链，没有在
`Conv3DTransposeV2` 下复制或另建一套 FullK kernel。

### Host/tiling

- 在既有 `Conv3DDXV2OneDimWTileTiling` 内增加严格的 dense FullK+bias 准入：BF16 NCDHW、FP32 bias、group=1、1D、dilation=1、pad=0、无 quant/scale/offset。
- 继续使用既有 raw key `0x0B000002`，不增加公共 ABI，不改变 legacy group/no-bias key。
- 搜索 `baseM/baseN/Wtile`，同时校验 L1/L0A/L0B/L0C/BT、MMAD 字段上限和核数；FullK 不可行时返回原模板链。
- 新分支 workspace 为 0，work owner 为 `(batch, Ntile, Wtile)`，`usedCoreNum=min(workItems, coreNum)`。

### Kernel

- 在已有 `conv3d_dx_1d_w_tile.h` 内增加 BF16 NCDHW dense FullK+bias 分支；AIC 完成 Dn2Nz、W 反转、MMAD、Fixpipe，未使用 AIV-only 或 mixed kernel。
- B 矩阵按 FullK 全载；仅当 N/Cout 尾块存在时清 B1，完整覆盖块跳过 `ZeroL1Tensor(b1)`。
- bias 经 C1→BT，使用四操作数 `Mmad`；双 C0 与独立 A/B/C0 event 状态机来自已通过直调功能验证的 R2-D1 实现。
- 原 legacy group/no-bias W-tile 分支保持不变；不准入 dense case 继续走原 OSW。

提交代码身份：

| 文件 | SHA-256 |
|---|---|
| `conv3d_backprop_input_v2_1d_w_tile_tiling.h` | `c23f37c5b58391eac7ebb1b4246f203df72241f6eec47623cd1a0460352a45fc` |
| `conv3d_backprop_input_v2_1d_w_tile_tiling.cpp` | `ff2ce0c3cef5c25e6668ac2afa08138d8f4ca9685ec5694938ed058f289fc291` |
| `conv3d_dx_1d_w_tile.h` | `4e4cecc7397cddfc4d7d3963447d6d79d7e72b6339f588bd706dc4edbcf7f2e3` |

静态扫描确认上述最终代码中无 `AIV_ONLY`、`MIX_AIC`、V4/V5 key/symbol；`git diff --check` 通过。
正式性能测试对应功能提交 `b644bc50bf7bcfb0533e7e25644cbb9a6e0e62dd`；E013 只补充中文注释和整理材料，
没有改变任何表达式、分支、tiling 字段或 kernel 指令。

## 4. 环境、输入和计时口径

| 项目 | 值 |
|---|---|
| 设备 | Ascend950DT_9592，device 0，V120 |
| CANN | `/home/linruihan/Ascend/cann-9.2.0` |
| ops-nn 基线/最终提交 | `161d9a2a75bcc4786bfdef0c678ff75bbd648517` → `b644bc50bf7bcfb0533e7e25644cbb9a6e0e62dd`，branch `split-win`；`origin/split-win` 已同步 |
| TTK | commit `48be00d097253a3cab880c43a738e20400760803` |
| 原始 CSV | `case/ttk_kernel_conv3d_transpose_v2.csv`，SHA `20a15980f86f1ae4c9b5151db77f689563cc840f1bc3b24594d090d34b1d46f4` |
| candidate 输入 | [cases_libfullk.csv](full48/cases_libfullk.csv)，仅加唯一前缀，SHA `cc26ae395cd710862e2c0faa86a648d314b223f83389abd00e568f5e1ed1a7be` |
| baseline | [baseline_48_close.csv](full48/baseline_48_close.csv)，SHA `24bc5601722d341067d23b5355d318e20efebeb71f653810cfaff2935bf29364` |
| candidate 原始结果 | [candidate_48_close.csv](full48/candidate_48_close.csv)，SHA `5eb32d942c45a76938f1d541447b579b0b334466fce09cd4f043b691800cc35a` |
| 逐例 join | [comparison.csv](full48/comparison.csv)，SHA `00daa7b958653d56fca4637bb535eb3b220959de1160c04259d819252d4c3971` |
| 汇总 | [summary.json](full48/summary.json)，SHA `ff86fc2f32fe8ebc7d5fe9d479fac102ef054c014e7dd1c2a19a461a791f58a8` |

正式 A/B 使用同一 device、dynamic online compile、`pc=1`、seed 42、`run=3`、`compare=close`、内存检查开启；性能字段统一取 TTK `dyn_perf_us`。完整命令见 [command.txt](full48/command.txt)，原始日志见 [stdout.log](full48/stdout.log)。

## 5. 汇总结果

| 集合/最终分支 | Case 数 | Baseline GM (µs) | Candidate GM (µs) | Speedup GM | `>=1.5x` | `<1x` |
|---|---:|---:|---:|---:|---:|---:|
| 全量 | 48 | 133.626 | 40.887 | **3.268x** | 18 | 10 |
| dense+bias | 24 | 143.782 | 35.980 | **3.996x** | 9 | 2 |
| group/no-bias | 24 | 124.188 | 46.464 | **2.673x** | 9 | 8 |
| 新 FullK+bias W-tile | 12 | 326.555 | 20.586 | **15.863x** | 9 | 0 |
| 既有 group W-tile | 9 | 2489.863 | 180.712 | **13.778x** | 9 | 0 |
| 保留 group-enlarge | 15 | 20.550 | 20.568 | 0.999x | 0 | 8 |
| 保留 OSW | 12 | 63.307 | 62.883 | 1.007x | 0 | 2 |
| 历史 canonical20 | 20 | 31.534 | 30.398 | 1.037x | 0 | 6 |

核数分布：36 核 46 例，12 核 2 例（018、030）。

## 6. 全量用例测试表格

| Case | 最终分支 | 核数 | Baseline (µs) | Candidate (µs) | 加速比 | Close | 冻结精度/OOB |
|---|---|---:|---:|---:|---:|---:|---|
| Conv3DTransposeV2_001_g1_bias | `OSW_ORIGIN` | 36 | 74.947 | 74.610 | 1.005x | 99.98292349726776% | PASS/PASS |
| Conv3DTransposeV2_002_g768_nobias | `GROUP_ENLARGE` | 36 | 12.764 | 13.285 | 0.961x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_003_g1_bias | `OSW_ORIGIN` | 36 | 64.799 | 63.791 | 1.016x | 99.98464320321152% | PASS/PASS |
| Conv3DTransposeV2_004_g384_nobias | `GROUP_ENLARGE` | 36 | 15.894 | 15.877 | 1.001x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_005_g1_bias | `OSW_ORIGIN` | 36 | 49.480 | 49.469 | 1.000x | 99.98858011841983% | PASS/PASS |
| Conv3DTransposeV2_006_g192_nobias | `GROUP_ENLARGE` | 36 | 18.818 | 19.122 | 0.984x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_007_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 29.916 | 21.220 | 1.410x | 99.99117721929093% | PASS/PASS |
| Conv3DTransposeV2_008_g96_nobias | `GROUP_ENLARGE` | 36 | 31.960 | 32.162 | 0.994x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_009_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 707.813 | 20.242 | 34.968x | 99.99334583159747% | PASS/PASS |
| Conv3DTransposeV2_010_g48_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 2072.556 | 150.200 | 13.799x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_011_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 833.278 | 15.800 | 52.739x | 99.99638335300789% | PASS/PASS |
| Conv3DTransposeV2_012_g24_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 2072.432 | 150.231 | 13.795x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_013_g1_bias | `OSW_ORIGIN` | 36 | 80.152 | 80.084 | 1.001x | 99.97826086956522% | PASS/PASS |
| Conv3DTransposeV2_014_g768_nobias | `GROUP_ENLARGE` | 36 | 15.696 | 16.003 | 0.981x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_015_g1_bias | `OSW_ORIGIN` | 36 | 80.014 | 79.522 | 1.006x | 99.98358143607706% | PASS/PASS |
| Conv3DTransposeV2_016_g384_nobias | `GROUP_ENLARGE` | 36 | 20.654 | 20.598 | 1.003x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_017_g1_bias | `OSW_ORIGIN` | 36 | 76.730 | 76.527 | 1.003x | 99.98721321058015% | PASS/PASS |
| Conv3DTransposeV2_018_g192_nobias | `GROUP_ENLARGE` | 12 | 123.283 | 123.229 | 1.000x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_019_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 700.450 | 28.985 | 24.166x | 99.98972189738342% | PASS/PASS |
| Conv3DTransposeV2_020_g96_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 2942.498 | 257.378 | 11.433x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_021_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 1060.551 | 28.896 | 36.702x | 99.99276673245133% | PASS/PASS |
| Conv3DTransposeV2_022_g48_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 3919.203 | 256.461 | 15.282x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_023_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 1572.255 | 21.406 | 73.449x | 99.99451774423449% | PASS/PASS |
| Conv3DTransposeV2_024_g24_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 3919.643 | 250.548 | 15.644x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_025_g1_bias | `OSW_ORIGIN` | 36 | 77.335 | 76.704 | 1.008x | 99.9767156862745% | PASS/PASS |
| Conv3DTransposeV2_026_g768_nobias | `GROUP_ENLARGE` | 36 | 13.682 | 13.884 | 0.985x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_027_g1_bias | `OSW_ORIGIN` | 36 | 69.146 | 69.148 | 1.000x | 99.9823708432304% | PASS/PASS |
| Conv3DTransposeV2_028_g384_nobias | `GROUP_ENLARGE` | 36 | 18.180 | 17.716 | 1.026x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_029_g1_bias | `OSW_ORIGIN` | 36 | 62.892 | 62.892 | 1.000x | 99.98822625421376% | PASS/PASS |
| Conv3DTransposeV2_030_g192_nobias | `GROUP_ENLARGE` | 12 | 79.286 | 79.307 | 1.000x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_031_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 527.464 | 24.902 | 21.182x | 99.99080456919923% | PASS/PASS |
| Conv3DTransposeV2_032_g96_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 2174.440 | 189.708 | 11.462x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_033_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 783.362 | 27.210 | 28.789x | 99.99400687762457% | PASS/PASS |
| Conv3DTransposeV2_034_g48_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 2894.990 | 189.039 | 15.314x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_035_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 1161.736 | 20.712 | 56.090x | 99.9947299241109% | PASS/PASS |
| Conv3DTransposeV2_036_g24_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 2895.764 | 197.238 | 14.682x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_037_g1_bias | `OSW_ORIGIN` | 36 | 65.826 | 65.435 | 1.006x | 99.9857190860215% | PASS/PASS |
| Conv3DTransposeV2_038_g768_nobias | `GROUP_ENLARGE` | 36 | 10.396 | 10.010 | 1.039x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_039_g1_bias | `OSW_ORIGIN` | 36 | 45.072 | 45.116 | 0.999x | 99.98577193708608% | PASS/PASS |
| Conv3DTransposeV2_040_g384_nobias | `GROUP_ENLARGE` | 36 | 11.528 | 11.194 | 1.030x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_041_g1_bias | `OSW_ORIGIN` | 36 | 35.124 | 33.832 | 1.038x | 99.99075614716214% | PASS/PASS |
| Conv3DTransposeV2_042_g192_nobias | `GROUP_ENLARGE` | 36 | 13.792 | 13.586 | 1.015x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_043_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 22.440 | 17.234 | 1.302x | 99.98987830834722% | PASS/PASS |
| Conv3DTransposeV2_044_g96_nobias | `GROUP_ENLARGE` | 36 | 14.376 | 14.594 | 0.985x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_045_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 19.200 | 13.182 | 1.457x | 99.99276821253356% | PASS/PASS |
| Conv3DTransposeV2_046_g48_nobias | `GROUP_ENLARGE` | 36 | 21.547 | 21.846 | 0.986x | 100.0% | PASS/PASS |
| Conv3DTransposeV2_047_g1_bias | `1D_W_TILE_DENSE_FULLK_BIAS` | 36 | 345.016 | 14.934 | 23.103x | 99.99594963662454% | PASS/PASS |
| Conv3DTransposeV2_048_g24_nobias | `1D_W_TILE_LEGACY_GROUP` | 36 | 1039.142 | 77.864 | 13.346x | 100.0% | PASS/PASS |

## 7. 回退、低加速比与最终分支

12 个 dense+bias case 回退到 `OSW_ORIGIN (0x01000001)`：

- `001/003/013/015/025/027/037/039`：`FullK > 4095`，超出 MMAD 字段上限。
- `005/017/029/041`：FullK 的 L1/L0/并行搜索无合法方案。

10 个 `<1x` case 全部位于未修改路径：`002/006/008/014/026/027/030/039/044/046`；最差是 002 的 0.961x。保留 group-enlarge 15 例的整体几何平均为 0.999x，保留 OSW 12 例为 1.007x，符合计时波动特征；没有新 FullK case 发生性能回退。

## 8. 构建、同步与热替换恢复

- host build：PASS，构建结果见 [BUILD_AND_CHECK.md](logs/BUILD_AND_CHECK.md)。
- strict sync：1 file / 0 findings，见 [sync-check-strict.json](logs/sync-check-strict.json)。
- opkernel：high-performance 40/40 通过；可选 HF32 配置 0–5、39 通过。HF32-5 首次被上轮遗留的 stale lock 阻断，在确认 PID 已不存在并移走 lock 后，单配置串行 `asc_opc` exit 0。其余 HF32 变体未作为本次 BF16 NCDHW FullK 分支的全量门禁。
- 热替换恢复：安装态 host/wrapper/key/目标 BF16 `.o/.json` 均与 `hotpatch_backup/pre_candidate/` 字节一致。原先不存在的 `conv3d_dx_1d_w_tile.h` 与 `conv3d_backprop_input_v2_init_output_arch35.h` 已移动到 `hotpatch_backup/candidate_added_headers/`，可恢复；安装源目录恢复为 absent。

## 9. 最终总结

本轮库上迁移已在 48/48 有效精度记录的前提下获得 3.268x 全量几何平均加速，达到最新整体 3x 目标；新增 FullK+bias 分支本身达到 15.863x。历史 canonical20 逐例 1.5x 目标未达到，但根据最终停止探索指令不再扩展结构方案。最终代码只包含已证明有效的 FullK B1 完整覆盖跳零及其必要的 FullK/N/W tiling、bias 和 AIC 数据流；所有未准入 case 保留原库分支。
有效源码已以 `b644bc50bf7bcfb0533e7e25644cbb9a6e0e62dd` 提交并推送到 `origin/split-win`。
