# l2_normalize ST 用例黑盒执行清单（全量版本：L0/L1/L2/probe）

> **文档状态**：迭代二 B 轨道 ST 全量执行就位（2026-09-03）。
> **用例真值源**：`tests/st/testcases/`（L0 30 / L1 576 / L2 14 / probe 9，ascendc-st-design 交付 CSV；
> 经 `scripts/gen_st_cases_manifest.py` 装载为 `build-mock/st_cases_manifest.tsv`）。
> **测试对象**：`l2_normalize`（Ascend 950PR/DT，arch35/`ascend950`），GE IR / registry invoke 唯一调用方式（本算子**无 aclnn 接口**，REQUIREMENTS §5）。
> **执行入口**：`bash tests/st/run.sh --mock`（Mock 全量）/ `bash tests/st/direct_invoke/run.sh`（cannsim kernel 级）/ `bash tests/st/run.sh --real`（上板，NPU 恢复后）。

## 1. 执行口径（迭代二全量）

| 分级 | 数量 | 执行通道 | 迭代二执行状态 |
| --- | --- | --- | --- |
| **L0 门槛**（30 条） | 30（fp16 20 / fp32 10） | Mock 管线（[4]）+ fixture 对拍（[2]）+ cannsim kernel 级直调（direct_invoke） | ✅ Mock 30/30；✅ cannsim 30/30（详见 §5） |
| **L1 功能**（576 条） | 576（fp16 265 / fp32 311） | Mock/golden 链路（[5]：PRNG 输入 → FP64 golden → 输出量化 → 混合容差）+ 结构代表 fixture 对拍（[2]）+ det_* cannsim 双跑 | ✅ Mock golden 链路 576/576；✅ fixture 对拍 44/44（L1 结构代表）；✅ det_* cannsim 3/3 双跑 bitwise；dyn_* 5 条 GEIR 动态模式 **pending NPU**（Mock 链路已按 typical shape 覆盖 golden） |
| **L2 异常**（14 条） | 14 | Mock 负向断言（[6]：契约校验镜像 + 错误码断言 + 606 条正向对照） | ✅ 14/14 按预期错误码拒绝（attribute_value_out_of_range / shape_mismatch / dtype_not_supported）；GE 调用级失败断言 **pending NPU** |
| **探测**（9 条） | 9 | 治理登记（[7]：is_enabled=0，无 golden 断言） | ✅ 9/9 仅登记（`normative_result: unset`、`automatic_golden_generation: forbidden`）；探测战役（上板实测）**pending NPU Alarm 解除** |
| 机器可读证据 | — | `build-mock/iter2_mock_results.json`（703 条，Mock）/ `direct_invoke/results/iter2_kernel_results.json`（cannsim） | ✅ 逐 case_id 留痕 |

**迭代一回归口径**：float16 L0 子集 20/20 维持 PASS（Mock 管线 [4] 内独立统计）；AR_FULLLOAD 直调 8 条在迭代二统一 harness 下复测。

## 2. L0 用例清单（30 条，双 dtype）

`axis=[]` = 空 axis（不归约，`s = x²`）；`eps=default` = 属性整体省略（`axis={}`/`eps=1e-4`）。分支列为 TilingKey 路由（CSV remark 典型 UB 口径推断；cannsim 实测路由由 host 运行时判定，AR 家族 FULLLOAD/SPLIT_D 按运行时 UB 阈值二选一）。

| # | testcase_name | dtype | shape | axis | eps | 分支（TilingKey） | iter1 | 迭代二 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | l2_normalize_L0_001 | fp16 | [5] | [0] | 0.0009428311949264 | 7000 AR_FULLLOAD R=5 | ✔ | Mock+cannsim ✅ |
| 2 | l2_normalize_L0_002 | fp32 | [9267,2,2,9] | default（空） | 1e-4 | 1000 ELEWISE axis-empty（属性省略） | — | Mock+cannsim ✅ |
| 3 | l2_normalize_L0_003 | fp16 | [16,21] | [0] | 0.0792695811887929 | 7020 ARA_STRIDED R=16,C=24,fullload | ✔ | Mock+cannsim ✅ |
| 4 | l2_normalize_L0_004 | fp16 | [1,12,2] | [0] | 0.0001 | 7020 ARA_STRIDED R=1,C=24,rChunk=1 | ✔ | Mock+cannsim ✅ |
| 5 | l2_normalize_L0_005 | fp16 | [27,352,4,2,8] | [-1] | 0.8150320557548275 | 7000 AR_FULLLOAD R=8 | ✔ | Mock+cannsim ✅ |
| 6 | l2_normalize_L0_006 | fp16 | [13,7,11,35,1,1,4] | [-1] | 0.0587170181741489 | 7000 AR_FULLLOAD R=4 | ✔ | Mock+cannsim ✅ |
| 7 | l2_normalize_L0_007 | fp16 | [3,2943,4,1,4,2,2,3] | [-1] | 0.0004145912183284 | 7000 AR_FULLLOAD R=3 | ✔ | Mock+cannsim ✅ |
| 8 | l2_normalize_L0_008 | fp32 | [1,1,1,1,1,6] | [0] | 0.0001 | 7020 ARA_STRIDED R=1,C=8,rChunk=1 | — | Mock+cannsim ✅ |
| 9 | l2_normalize_L0_009 | fp16 | [125726] | [-1] | 0.0093325340071764 | 7010 AR_SPLIT_D R=125726 | ✔ | Mock+cannsim ✅（SPLIT_D 实测） |
| 10 | l2_normalize_L0_010 | fp16 | [5507199] | [-1] | 0.0921045610583052 | 7010 AR_SPLIT_D R=5507199 | ✔ | Mock ✅；cannsim ✅（SPLIT_D 实测 PASS，5.5M 元素） |
| 11 | l2_normalize_L0_011 | fp16 | [1,444] | [0] | 0.0001 | 7020 ARA_STRIDED R=1,C=448,rChunk=1 | ✔ | Mock+cannsim ✅ |
| 12 | l2_normalize_L0_012 | fp16 | [7852,8,55] | [0] | 0.0002206046740674 | 7020 ARA_STRIDED rChunk=45,rowsplit | ✔ | Mock+cannsim ✅ |
| 13 | l2_normalize_L0_013 | fp16 | [1,1,11] | [-1] | 0.0001 | 7000 AR_FULLLOAD R=11 | ✔ | Mock+cannsim ✅ |
| 14 | l2_normalize_L0_014 | fp16 | [1,1,3] | [0] | 0.0004552470630871 | 7020 ARA_STRIDED R=1,C=8（全零输入） | ✔ | Mock+cannsim ✅ |
| 15 | l2_normalize_L0_015 | fp16 | [1069,3,17] | [-1] | 0.0009680551748704 | 7000 AR_FULLLOAD R=17 | ✔ | Mock+cannsim ✅ |
| 16 | l2_normalize_L0_tk_elewise_default_4096 | fp16 | [4096] | default（空） | 1e-4 | 1000 ELEWISE 默认属性；PLAN probe1 | ✔ | Mock+cannsim ✅ |
| 17 | l2_normalize_L0_tk_elewise_empty_2x3 | fp16 | [2,3] | []（显式空） | 1e-4 | 1000 ELEWISE 显式空 axis；spec bc1 形态 | ✔ | Mock+cannsim ✅ |
| 18 | l2_normalize_L0_tk_elewise_4096_fp32 | fp32 | [4096] | []（显式空） | 1e-4 | 1000 ELEWISE fp32 | — | Mock+cannsim ✅ |
| 19 | l2_normalize_L0_tk_ar_full_128x768 | fp16 | [128,768] | [-1] | 1e-4 | 7000 AR_FULLLOAD；**PLAN 迭代一主线** | ✔ | Mock+cannsim ✅ |
| 20 | l2_normalize_L0_tk_ar_full_128x768_fp32 | fp32 | [128,768] | [-1] | 1e-4 | 7000 AR_FULLLOAD fp32；主线 fp32 | — | Mock+cannsim ✅ |
| 21 | l2_normalize_L0_tk_ar_full_2048x256 | fp32 | [2048,256] | [1] | 1e-4 | 7000 AR_FULLLOAD fp32 R=256 | — | Mock+cannsim ✅ |
| 22 | l2_normalize_L0_tk_ar_split_8x65536 | fp16 | [8,65536] | [1] | 1e-4 | 7010 AR_SPLIT_D R=65536；PLAN probe2 | ✔ | Mock+cannsim ✅（SPLIT_D 实测） |
| 23 | l2_normalize_L0_tk_ar_split_8x65536_fp32 | fp32 | [8,65536] | [1] | 1e-4 | 7010 AR_SPLIT_D fp32 | — | Mock+cannsim ✅（SPLIT_D 实测） |
| 24 | l2_normalize_L0_tk_ara_4x64x128 | fp16 | [4,64,128] | [1] | 1e-4 | 7020 ARA_STRIDED 全载；PLAN probe3 | ✔ | Mock+cannsim ✅ |
| 25 | l2_normalize_L0_tk_ara_4x64x128_fp32 | fp32 | [4,64,128] | [1] | 1e-4 | 7020 ARA_STRIDED fp32 全载 | — | Mock+cannsim ✅ |
| 26 | l2_normalize_L0_tk_mseg_2x3x4_ax02 | fp16 | [2,3,4] | [0,2] | 1e-4 | 7030 MULTI_SEG seg=2；PLAN probe4 / spec bc4 | ✔ | Mock+cannsim ✅ |
| 27 | l2_normalize_L0_tk_mseg_2x3x4_ax02_fp32 | fp32 | [2,3,4] | [0,2] | 1e-4 | 7030 MULTI_SEG fp32 seg=2 | — | Mock+cannsim ✅ |
| 28 | l2_normalize_L0_tk_canndev_1x16x32_ax01 | fp32 | [1,16,32] | [0,1] | 1e-4 | 7020 ARA_STRIDED fp32；canndev ST 基线 | — | Mock+cannsim ✅ |
| 29 | l2_normalize_L0_tk_canndev_16x16_ax1 | fp32 | [16,16] | [1] | 1e-4 | 7000 AR_FULLLOAD fp32 R=16；canndev 基线 | — | Mock+cannsim ✅ |
| 30 | l2_normalize_L0_tk_ar_full_16x16_neg1 | fp16 | [16,16] | [-1] | 1e-4 | 7000 AR_FULLLOAD fp16 R=16 负轴 | ✔ | Mock+cannsim ✅ |

**L0 分支 × dtype 矩阵**（dtype_policy.supported_combinations 全覆盖；EMPTY 经探测集）：

| 分支 | fp16 | fp32 |
| --- | ---: | ---: |
| ELEWISE（1000） | 2（#16/17） | 2（#2/18） |
| AR_FULLLOAD（7000） | 8 | 4 |
| AR_SPLIT_D（7010） | 3 | 1 |
| ARA_STRIDED（7020） | 6 | 3 |
| MULTI_SEG（7030） | 1 | 1 |

## 3. L1 功能用例（576 条）

分组构成与执行状态（真值源 `testcases/l2_normalize_l1_test_cases.csv`；Mock golden 链路 = C++ 测试 [5]）：

| 组 | 数量 | 内容 | Mock golden 链路 | 附加断言 |
| --- | ---: | --- | --- | --- |
| 脚本基线 | 500 | dtype × rank × 值域 × axis{-1,0} × eps 档 × 默认路径两两组合（99.07%+补齐） | ✅ 500/500 | — |
| spec_bc1-6 正向 | 12（双 dtype ×6） | 空 axis / 归约轴长 1 / 单负轴 / 多轴 keepdims 广播 / eps=0 / eps<0 | ✅ 12/12 | bc5/bc6 数据域 [0.1,1.0]（锁定域分母>0） |
| spec_xt1-4 极值 | 6 | 全零 / fp16 上溢 60000 / subnormal-only / min-max 交替（fallback 值域） | ✅ 6/6 | xt1：输出逐元素 == 0.0 独立断言（2/2）；xt2：FP32 上转后平方（fp16 半 ulp 精度自证） |
| fn_* 功能矩阵 | 50 | rank 1-8 全覆盖 / axis 模式（首/末/负边界/连续/全轴/乱序/多负）/ eps 档位 / 对齐变体 / AR_FULLLOAD R 域 / SPLIT_D / ARA 全载+分载 / MULTI_SEG 2-4 段 / ELEWISE | ✅ 50/50 | — |
| det_* 确定性 | 3 | [256,1000]（FULLLOAD）/ [2,3,4,5]×[1,3]（MSEG）/ [4,16384]（阈值邻域） | ✅ 3/3 | Mock 双跑 bitwise 3/3；**cannsim kernel 双跑 bitwise 3/3**（§5） |
| dyn_* 动态 shape | 5（is_enabled=0） | 已知 rank 动态维：(-1,2,4,16)/( -1,2)/(-1,300)/(1,16,-1)/(1,24,1,-1) | ✅ 5/5（typical shape 口径 golden） | GEIR 动态模式（shape range 一进一出传播）**pending NPU**；TTK GEIR 承担 |

**L1 分支覆盖**（CSV remark 典型口径）：ELEWISE 275 / AR_FULLLOAD 159 / ARA_STRIDED 109 / AR_SPLIT_D 23 / MULTI_SEG 10。

## 4. L2 异常用例（14 条，负向错误码断言）

Mock 断言语义 = 公开契约校验镜像（dtype → rank → axis 次序对齐主线 tiling；错误码 = spec `error_codes`），并附 **606 条 L0+L1 正向对照**（全部被接受，防镜像校验器误拒）：

| 用例 | 构造 | 期望错误码 | Mock 断言 | GE 调用级 |
| --- | --- | --- | --- | --- |
| neg_bc7_axis_oob_pos_2x3_{fp16,fp32} | [2,3], axis=[2] | attribute_value_out_of_range | ✅ 2/2 | pending NPU |
| neg_bc8_axis_oob_neg_2x3_{fp16,fp32} | [2,3], axis=[-3] | attribute_value_out_of_range | ✅ 2/2 | pending NPU |
| neg_bc9_rank0_scalar_{fp16,fp32} | shape=[]（0D） | shape_mismatch | ✅ 2/2 | pending NPU |
| neg_bc11_rank9_{fp16,fp32} | [1]×9 | shape_mismatch | ✅ 2/2 | pending NPU |
| neg_axis_oob_multi_2x3x4 | axis=[0,3]（多轴含越界） | attribute_value_out_of_range | ✅ 1/1 | pending NPU |
| neg_axis_eq_rank_2x3x4 | axis=[3]（= rank） | attribute_value_out_of_range | ✅ 1/1 | pending NPU |
| neg_axis_neg_rankm1_2x3x4 | axis=[-4]（= -(rank+1)） | attribute_value_out_of_range | ✅ 1/1 | pending NPU |
| neg_dtype_{bf16,fp64,int32}_16x16 | 不支持 dtype | dtype_not_supported | ✅ 3/3 | pending NPU |

> `null_input` 无法以 CSV 表达，由 op_host UT 覆盖（DESIGN §6），不在本表。

## 5. direct_invoke kernel 级证据（cannsim）

**形态**（迭代二全路由升级）：被测 kernel = **主线源码零拷贝**（`op_kernel/arch35/`，迭代二 a1_main 整合后正式实现）：
- AR_FULLLOAD → `l2n_arfullload{,_fp32}`（迭代一 harness 扩展 fp32）
- ELEWISE / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG → `l2n_st_routes{,_fp32}`（统一 harness，四入口；Host tiling = 主线 `l2_normalize_tiling.cpp` 公式零修改复刻，判定表 auto 路由 + FULLLOAD 阈值二次确认）
- 驱动：`scripts/run_st_kernel_level.py`（ST fixture → 判定表路由 → 逐用例仿真 → 混合容差比对 → det 双跑 bitwise → 机器可读 JSON）
- **迭代二 ST 发现并闭环 1 项 kernel 缺陷**：MULTI_SEG 内段行距 fp16 粒度硬编码（fp32 非对齐列错位；主线整合版已正确 dtype 感知，probe 侧修复对齐）——见 `issues/issue_20260903_mseg-fp32-rowstride_01.md`。

**执行结果（2026-09-03，cannsim/camodel，64 核 / UB 221184B 运行时查询）：33/33 PASS**

| 路由 | fp16 | fp32 | max_abs_error（fp16 / fp32） |
| --- | ---: | ---: | --- |
| AR（FULLLOAD） | 10（含 det 双跑 2） | 3 | 2.44e-04 / 7.94e-09 |
| AR_SPLIT_D | 3（含 L0_010 R=5.5M 实测） | 1 | 1.91e-06 / 6.21e-10 |
| ARA_STRIDED | 6 | 3 | 2.14e-04 / 3.80e-08 |
| MULTI_SEG | 2（含 det 双跑） | 1 | 2.33e-04 / 3.23e-08 |
| ELEWISE | 2 | 2 | 2.44e-04 / 1.19e-07 |

全部 matched_ratio = 1.000000（逐元素全匹配）；det_* 3 条双跑输出 **bitwise 一致**（spec determinism）。
非 AR 路由 fp16 12 条（迭代一遗留口径）+ fp32 各路由 ≥1 条全部补齐。逐 case 证据：
`direct_invoke/results/cannsim_iter2_full_run.log` + `results/iter2_kernel_results.json`（33 条，含路由/binary/ratio/maxAbs/det bitwise）。

## 6. 精度验收标准（逐用例生效）

混合容差逐元素判定 + 双门槛（spec `numerical_tolerance.per_dtype` 真值源；C++ `CompareWithTolerance` 与 direct_invoke 驱动同口径）：

```
|actual - golden| <= atol + rtol * |golden|   （逐元素）
且 matched_ratio >= 0.99
且 max_abs_error <= max_abs_error_limit
```

| 输出 dtype | rtol | atol | matched_ratio | max_abs_error_limit |
| --- | ---: | ---: | ---: | ---: |
| FLOAT16 | 2^-9 = 0.001953125 | 2^-9 = 0.001953125 | 0.99 | 0.1 |
| FLOAT32 | 2^-10 = 0.0009765625 | 2^-16 = 0.0000152587890625 | 0.99 | 0.01 |

**Golden**：FP64 canndev 公式 `y = x / sqrt(max(sum_axis(x², keepdims), eps))`，先 max 后 sqrt（eps 在 sqrt 内部）；空 axis 不归约（s = x²）；负轴按 rank 转正；多轴 keepdims 后内部广播。**严禁 PyTorch `F.normalize`**（eps 位置相反）。C++ golden 与独立参考实现（`tests/assets/golden.py` numpy FP64）fixture 对拍 74/74（L0 30 全 dtype + L1 结构代表 44）。

## 7. probe 治理登记（9 条，不生成 golden 断言）

`probe_cases/l2_normalize_probe_test_cases.csv` 全部 `is_enabled=0`；C++ 测试 [7] 逐条治理断言（enabled=0 且无错误断言）。

| 探查项 | 用例 | stimulus | 状态 |
| --- | --- | --- | --- |
| empty_tensor | probe_empty_tensor_0x4 | [0,4], axis=[1] | 登记（EMPTY 分支仅保护性兜底） |
| input_nan（全/混合） | probe_input_nan_4x64 / _mixed | 全 NaN / 混合 NaN | 登记 |
| input_pos_inf / neg_inf | probe_input_{pos,neg}_inf_4x64 | 全 ±Inf | 登记 |
| eps_nan / pos_inf / neg_inf | probe_eps_{nan,pos_inf,neg_inf}_4x64 | eps=NaN/±Inf | 登记 |
| eps_nonpositive_zero_denominator | probe_zero_denominator_4x64 | 全零 x + eps=0 | 登记 |

治理红线（spec `pending_device_probes.governance`）：`normative_result: unset`、`automatic_golden_generation: forbidden`；仅设备实测并经 completion_gate（结论回写 REQUIREMENTS + spec 复审）后方可增加断言。上板前置：`issues/issue_20260902_npu-health-alarm_01.md` 处理。

## 8. 工程文件与执行方式

```
tests/st/
├── test_geir_l2_normalize.cpp      # 测试入口（GE IR 构图 + registry invoke；Mock 七段式 [1]-[7]）
├── CMakeLists.txt                  # USE_MOCK 开关；Real 链接 libgraph/libge_runner
├── run.sh                          # --mock（清单→fixture→编译→全量执行）/ --real / --all / --filter / --list
├── L0_CASES.md                     # 本清单（全量版本）
├── scripts/
│   ├── gen_st_cases_manifest.py    # CSV → st_cases_manifest.tsv（L0/L1/L2/probe 统一清单）
│   └── gen_l2n_fixture.py          # 对拍 fixture（numpy FP64；L0 全 dtype + L1 结构代表/全量可选）
├── direct_invoke/                  # cannsim kernel 级（主线 kernel 零拷贝，全路由 × 双 dtype）
│   ├── op_host/l2n_arfullload.asc  #   AR_FULLLOAD harness（迭代一，扩展 fp32）
│   ├── op_host/l2n_st_routes.asc   #   四路由统一 harness（Host tiling = 主线公式复刻）
│   ├── op_kernel/*_entry.asc       #   直调入口（主线模板实例化）
│   ├── scripts/run_st_kernel_level.py  # 统一驱动（判定表路由 + det 双跑 + JSON 证据）
│   └── run.sh                      #   编译(-j16) + 全路由仿真（--ar-only 回归迭代一口径）
├── results/                        # 迭代执行结果记录
└── testcases/                      # 用例真值源 CSV（L0/L1/L2/probe + 覆盖报告）
```

| 命令 | 说明 |
| --- | --- |
| `bash run.sh --mock` | 清单生成 → fixture（74 条）→ 编译 → [1]-[7] 全量（606 正向 golden 链路 + 14 负向 + 9 登记）→ `build-mock/iter2_mock_results.json` |
| `bash direct_invoke/run.sh` | 编译全路由 binary → cannsim L0 30 + det 3 双跑 → `results/iter2_kernel_results.json` |
| `bash run.sh --real [--all]` | GE IR registry invoke（需算子包部署 + NPU；默认迭代一 20 条 fp16，`--all` 30 条）——**当前 NPU Alarm，pending** |
