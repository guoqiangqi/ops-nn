# l2_normalize L0 用例黑盒执行清单（ST）

> **文档状态**：迭代一 B 轨道 ST 测试工程就位（2026-09-03）。
> **用例真值源**：`tests/st/testcases/l2_normalize_l0_test_cases.csv`（30 条 L0，全部 `is_enabled=1`）。
> **测试对象**：`l2_normalize`（Ascend 950PR/DT，arch35/`ascend950`），GE IR / registry invoke 唯一调用方式（本算子**无 aclnn 接口**，REQUIREMENTS §5）。
> **执行入口**：`bash tests/st/run.sh --mock`（开发期）/ `bash tests/st/run.sh --real`（上板，默认迭代一子集，`--all` 全量）。

## 1. 执行口径

| 项目 | 说明 |
| --- | --- |
| 分级 | 全部 30 条为 **L0 门槛级**（核心功能直通：6 TilingKey 分支直通矩阵 × dtype、默认属性路径、canndev ST 基线形态、PLAN 迭代一主线/穿刺 shape） |
| 启用状态 | 30 条全部 `is_enabled=1`（L0 无禁用行） |
| 迭代一执行子集 | **20 条 float16**（下表 `iter1=✔` 列；PLAN 迭代一验收口径 `st: float16 L0 核心用例通过`）。构成：脚本基线 fp16 13 条 + 规格分支直通 fp16 7 条 |
| 迭代二扩展 | 其余 10 条 float32（含双 binary 验证）+ L1/L2/probe 全量（TEST.md §3） |
| Mock 管线覆盖 | 开发期 Mock 管线演练覆盖全部 30 条（输入生成 → FP64 golden → 输出量化 → 混合容差全链路），golden 数值与独立参考实现（`tests/assets/golden.py` numpy FP64）对拍 20/20 通过 |
| NPU 执行 | Real 模式默认执行迭代一 20 条 fp16 子集；`--all` 执行 30 条。当前设备健康状态 **Alarm**（REQUIREMENTS §2.2），上板执行前须先处理 `issues/issue_20260902_npu-health-alarm_01.md` |

## 2. L0 用例清单（30 条）

`axis=[]` = 空 axis（不归约，`s = x²`）；`eps=default` = 属性整体省略（`axis={}`/`eps=1e-4`）。分支列为 TilingKey 路由（典型 UB 口径推断，CSV remark 留痕，实际路由由 Host 运行时判定）。

| # | testcase_name | 级别 | dtype | shape | axis | eps | 数据值域 | 分支（TilingKey） | is_enabled | iter1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | l2_normalize_L0_001 | L0 | fp16 | [5] | [0] | 0.0009428311949264 | (-0.001, 0) | 7000 AR_FULLLOAD R=5 | 1 | ✔ |
| 2 | l2_normalize_L0_002 | L0 | fp32 | [9267,2,2,9] | default（空） | 1e-4 | (-1, -0.01) | 1000 ELEWISE axis-empty（属性省略） | 1 | — |
| 3 | l2_normalize_L0_003 | L0 | fp16 | [16,21] | [0] | 0.0792695811887929 | (1, 2) | 7020 ARA_STRIDED R=16,C=24,rChunk=16,fullload | 1 | ✔ |
| 4 | l2_normalize_L0_004 | L0 | fp16 | [1,12,2] | [0] | 0.0001 | (-0.01, 0.01) | 7020 ARA_STRIDED R=1,C=24,rChunk=1,fullload | 1 | ✔ |
| 5 | l2_normalize_L0_005 | L0 | fp16 | [27,352,4,2,8] | [-1] | 0.8150320557548275 | (10, 1000) | 7000 AR_FULLLOAD R=8 | 1 | ✔ |
| 6 | l2_normalize_L0_006 | L0 | fp16 | [13,7,11,35,1,1,4] | [-1] | 0.0587170181741489 | (2, 10) | 7000 AR_FULLLOAD R=4 | 1 | ✔ |
| 7 | l2_normalize_L0_007 | L0 | fp16 | [3,2943,4,1,4,2,2,3] | [-1] | 0.0004145912183284 | (-2, -1) | 7000 AR_FULLLOAD R=3 | 1 | ✔ |
| 8 | l2_normalize_L0_008 | L0 | fp32 | [1,1,1,1,1,6] | [0] | 0.0001 | (-10, -2) | 7020 ARA_STRIDED R=1,C=8,rChunk=1,fullload | 1 | — |
| 9 | l2_normalize_L0_009 | L0 | fp16 | [125726] | [-1] | 0.0093325340071764 | (0.01, 1) | 7010 AR_SPLIT_D R=125726>thr20117 | 1 | ✔ |
| 10 | l2_normalize_L0_010 | L0 | fp16 | [5507199] | [-1] | 0.0921045610583052 | (-100, 100) | 7010 AR_SPLIT_D R=5507199>thr20117 | 1 | ✔ |
| 11 | l2_normalize_L0_011 | L0 | fp16 | [1,444] | [0] | 0.0001 | (-1, 1) | 7020 ARA_STRIDED R=1,C=448,rChunk=1,fullload | 1 | ✔ |
| 12 | l2_normalize_L0_012 | L0 | fp16 | [7852,8,55] | [0] | 0.0002206046740674 | (-0.01, -0.001) | 7020 ARA_STRIDED R=7852,C=440,rChunk=45,rowsplit | 1 | ✔ |
| 13 | l2_normalize_L0_013 | L0 | fp16 | [1,1,11] | [-1] | 0.0001 | (-1000, -10) | 7000 AR_FULLLOAD R=11 | 1 | ✔ |
| 14 | l2_normalize_L0_014 | L0 | fp16 | [1,1,3] | [0] | 0.0004552470630871 | (0, 0)（全零输入） | 7020 ARA_STRIDED R=1,C=8,rChunk=1,fullload | 1 | ✔ |
| 15 | l2_normalize_L0_015 | L0 | fp16 | [1069,3,17] | [-1] | 0.0009680551748704 | (0.001, 0.01) | 7000 AR_FULLLOAD R=17 | 1 | ✔ |
| 16 | l2_normalize_L0_tk_elewise_default_4096 | L0 | fp16 | [4096] | default（空） | 1e-4 | (-1, 1) | 1000 ELEWISE 默认属性 axis={}/eps=1e-4；PLAN probe1 | 1 | ✔ |
| 17 | l2_normalize_L0_tk_elewise_empty_2x3 | L0 | fp16 | [2,3] | []（显式空） | 1e-4 | (-1, 1) | 1000 ELEWISE 显式空 axis；spec bc1 形态 | 1 | ✔ |
| 18 | l2_normalize_L0_tk_elewise_4096_fp32 | L0 | fp32 | [4096] | []（显式空） | 1e-4 | (-1, 1) | 1000 ELEWISE fp32 axis-empty | 1 | — |
| 19 | l2_normalize_L0_tk_ar_full_128x768 | L0 | fp16 | [128,768] | [-1] | 1e-4 | (-1, 1) | 7000 AR_FULLLOAD R=768；**PLAN 迭代一主线** | 1 | ✔ |
| 20 | l2_normalize_L0_tk_ar_full_128x768_fp32 | L0 | fp32 | [128,768] | [-1] | 1e-4 | (-1, 1) | 7000 AR_FULLLOAD fp32 R=768；主线 fp32 | 1 | — |
| 21 | l2_normalize_L0_tk_ar_full_2048x256 | L0 | fp32 | [2048,256] | [1] | 1e-4 | (-1, 1) | 7000 AR_FULLLOAD fp32 R=256；多核+尾块 | 1 | — |
| 22 | l2_normalize_L0_tk_ar_split_8x65536 | L0 | fp16 | [8,65536] | [1] | 1e-4 | (-1, 1) | 7010 AR_SPLIT_D R=65536>thr20117；PLAN probe2 大 D | 1 | ✔ |
| 23 | l2_normalize_L0_tk_ar_split_8x65536_fp32 | L0 | fp32 | [8,65536] | [1] | 1e-4 | (-1, 1) | 7010 AR_SPLIT_D fp32 R=65536>thr12070 | 1 | — |
| 24 | l2_normalize_L0_tk_ara_4x64x128 | L0 | fp16 | [4,64,128] | [1] | 1e-4 | (-1, 1) | 7020 ARA_STRIDED R=64,C=128,rChunk=64,fullload；PLAN probe3 | 1 | ✔ |
| 25 | l2_normalize_L0_tk_ara_4x64x128_fp32 | L0 | fp32 | [4,64,128] | [1] | 1e-4 | (-1, 1) | 7020 ARA_STRIDED fp32 全载 | 1 | — |
| 26 | l2_normalize_L0_tk_mseg_2x3x4_ax02 | L0 | fp16 | [2,3,4] | [0,2] | 1e-4 | (-1, 1) | 7030 MULTI_SEG seg=2；PLAN probe4 / spec bc4 形态 | 1 | ✔ |
| 27 | l2_normalize_L0_tk_mseg_2x3x4_ax02_fp32 | L0 | fp32 | [2,3,4] | [0,2] | 1e-4 | (-1, 1) | 7030 MULTI_SEG fp32 seg=2 | 1 | — |
| 28 | l2_normalize_L0_tk_canndev_1x16x32_ax01 | L0 | fp32 | [1,16,32] | [0,1] | 1e-4 | (-1, 1) | 7020 ARA_STRIDED fp32；canndev ST 基线形态 | 1 | — |
| 29 | l2_normalize_L0_tk_canndev_16x16_ax1 | L0 | fp32 | [16,16] | [1] | 1e-4 | (-1, 1) | 7000 AR_FULLLOAD fp32 R=16；canndev ST 基线形态 | 1 | — |
| 30 | l2_normalize_L0_tk_ar_full_16x16_neg1 | L0 | fp16 | [16,16] | [-1] | 1e-4 | (-1, 1) | 7000 AR_FULLLOAD fp16 R=16；负轴全载 | 1 | ✔ |

**TilingKey 分支覆盖**（L0 30 条；EMPTY 分支仅探测集覆盖，见 §4）：

| 分支 | fp16 | fp32 | 合计 |
| --- | ---: | ---: | ---: |
| ELEWISE（1000） | 3（#1/16/17 中 #1 为 AR——按路由：#16/#17/#2/#18 共 4 条） | 2 | 4 |
| AR_FULLLOAD（7000） | 8 | 4 | 12 |
| AR_SPLIT_D（7010） | 3 | 2 | 5 |
| ARA_STRIDED（7020） | 5 | 4 | 9 |
| MULTI_SEG（7030） | 1 | 1 | 2 |

> 注：分支计数按 CSV remark 的典型 UB 口径推断；#1 路由为 AR_FULLLOAD（R=5），ELEWISE 为 #2/#16/#17/#18 共 4 条。dtype 组合（float16→float16、float32→float32）在每一分支均有用例（spec `dtype_policy.supported_combinations` 全覆盖）。

## 3. 精度验收标准（逐用例生效）

混合容差逐元素判定 + 双门槛（spec `numerical_tolerance.per_dtype` 真值源；C++ 测试 `CompareWithTolerance` 实现）：

```
|actual - golden| <= atol + rtol * |golden|   （逐元素）
且 matched_ratio >= 0.99
且 max_abs_error <= max_abs_error_limit
```

| 输出 dtype | rtol | atol | matched_ratio | max_abs_error_limit |
| --- | ---: | ---: | ---: | ---: |
| FLOAT16 | 2^-9 = 0.001953125 | 2^-9 = 0.001953125 | 0.99 | 0.1 |
| FLOAT32 | 2^-10 = 0.0009765625 | 2^-16 = 0.0000152587890625 | 0.99 | 0.01 |

**Golden**：FP64 canndev 公式 `y = x / sqrt(max(sum_axis(x², keepdims), eps))`，先 max 后 sqrt（eps 在 sqrt 内部）；空 axis 不归约（s = x²）；负轴按 rank 转正；多轴 keepdims 后内部广播。**严禁 PyTorch `F.normalize`**（其公式 `x/max(sqrt(Σx²),eps)` 的 eps 位置相反）。golden 数值已与独立参考实现（`tests/assets/golden.py` numpy FP64）对拍通过。

## 4. 非 L0 用例清单登记（不在本清单展开，仅指引）

| 分级 | 数量 | 文件 | 启用状态说明 |
| --- | --- | --- | --- |
| L1 功能 | 576 条 | `testcases/l2_normalize_l1_test_cases.csv` | 571 条启用；dyn_* 5 条 `is_enabled=0`（GEIR 动态模式启用）；迭代二执行 |
| L2 异常 | 14 条 | `testcases/l2_normalize_l2_test_cases.csv` | 错误断言模式启用（调用级失败 + 错误码）；迭代二执行 |
| 探测（pending_device_probe） | 9 条 | `testcases/l2_normalize_probe_test_cases.csv` | **全部 `is_enabled=0`，不生成 golden 断言，仅清单登记**：空 Tensor、x 含 NaN（全/混合）/±Inf、eps NaN/±Inf、零分母。`normative_result: unset`、`automatic_golden_generation: forbidden`（spec 治理红线）；仅设备实测并经 completion_gate 回写后方可增加断言（TEST.md §7） |

## 5. 工程文件与执行方式

```
tests/st/
├── test_geir_l2_normalize.cpp   # 测试入口（GE IR 构图 + registry invoke；Mock/Real 双模式）
├── CMakeLists.txt               # USE_MOCK 开关；Real 链接 libgraph/libge_runner
├── run.sh                       # --mock / --real / --all / --filter / --list
├── L0_CASES.md                  # 本清单
├── scripts/gen_l2n_fixture.py   # 独立参考 fixture 生成（numpy FP64）
├── results/iter1_dev_result.md  # 开发期执行结果（Mock 编译 + CPU Golden 自测记录）
└── testcases/                   # 用例真值源 CSV（L0/L1/L2/probe + 覆盖报告）
```

| 命令 | 说明 |
| --- | --- |
| `bash run.sh --mock` | 生成 fixture → 编译（无 NPU/CANN 依赖）→ golden 自测 + 对拍 + 比较器 + 30 条管线演练 |
| `bash run.sh --real` | GE IR 构图 + registry invoke（需 `source <CANN>/set_env.sh`、算子包部署、NPU 可用）；默认迭代一 20 条 fp16 |
| `bash run.sh --real --all` | Real 全量 30 条 |
| `bash run.sh --filter <子串>` | 用例名过滤（Mock/Real 通用） |
| `bash run.sh --list` | 打印 30 条 L0 用例清单 |
