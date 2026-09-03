# l2_normalize ST 测试工程 — 迭代二全量执行结果（B 轨道）

> **执行日期**：2026-09-03
> **任务**：迭代 2 C++ ST 测试工程开发（B 轨道：全量用例）；GE IR / registry invoke 调用方式（无 aclnn）
> **范围**（PLAN.md 迭代二 wave1.b）：全量 ST 用例 —— L1 全量 576（boundary bc1-6 + extreme xt1-4 + fn_* + dyn_* + det_*）→ Mock/golden 链路全覆盖；L2 14 条负向错误码断言；probe 9 条保持仅登记；direct_invoke cannsim 非 AR 路由 12 条 kernel 级补齐 + fp32 各路由覆盖
> **执行环境**：NPU Alarm 未解除 —— 全部证据为 host/Mock/cannsim 级，NPU 列如实标注 pending

## 1. 执行环境

| 项目 | 值 |
| --- | --- |
| 编译器 | g++ 13.3.0 x86_64（Mock）/ ccec ASC 工具链 dav-3510（direct_invoke） |
| CMake | 3.20.5 |
| Python | 3.12.9 + numpy 1.26.4（清单/fixture/驱动） |
| CANN | 9.2.0（`/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0`） |
| cannsim | camodel `tools/simulator/Ascend950PR_9599`（ESL 仿真；平台查询 vectorCoreNum=64、ubSize=221184B） |
| NPU | Ascend950PR_9579 × 1，健康状态 **Alarm**（未执行任何 NPU 运行；Real/GEIR/e2e 列 pending） |
| 编译并行度 | -j16（上限约束） |

## 2. 交付物清单（迭代二增量）

| 文件 | 说明 |
| --- | --- |
| `tests/st/scripts/gen_st_cases_manifest.py` | 【新】L0/L1/L2/probe 四级 CSV → 统一清单 TSV（629 行；probe 治理红线自检内置） |
| `tests/st/scripts/gen_l2n_fixture.py` | 【扩展】fp32 支持（dtype 后缀 bin）+ L1 分级/子集（curated 结构代表 44 / all 全量）+ dyn typical shape |
| `tests/st/test_geir_l2_normalize.cpp` | 【扩展】七段式 Mock：[1] golden 自测 / [2] fixture 对拍（74）/ [3] 比较器 / [4] L0 管线（30）/ [5] L1 全量 golden 链路（576，det 双跑 + xt1 零断言 + dyn typical）/ [6] L2 负向（14 + 606 正向对照）/ [7] probe 治理登记（9）；`--json-out` 机器可读证据 |
| `tests/st/run.sh` | 【扩展】--mock 四步（清单 → fixture → 编译 → 全量执行） |
| `tests/st/direct_invoke/op_host/l2n_st_routes.asc` | 【新】四路由统一 harness（ELEWISE/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG；主线 kernel 零拷贝 + 主线 tiling 公式复刻 + 判定表 auto 路由） |
| `tests/st/direct_invoke/op_kernel/l2n_st_routes_entry.asc` | 【新】四直调入口（主线模板实例化，GM→栈逐字段 tiling 搬运） |
| `tests/st/direct_invoke/op_host/l2n_arfullload.asc` + entry | 【扩展】fp32 变体（L2N_ST_FP32 宏；es/inputBytes dtype 感知） |
| `tests/st/direct_invoke/scripts/run_st_kernel_level.py` | 【新】统一驱动：判定表路由（AR FULLLOAD 优先 + exit2 回落 SPLIT_D）→ 逐用例仿真 → 混合容差 → det 双跑 bitwise → JSON 证据 |
| `tests/st/direct_invoke/CMakeLists.txt` / `run.sh` | 【扩展】4 target（全路由 × 双 dtype）；`--ar-only` 保留迭代一回归口径 |
| `tests/st/L0_CASES.md` | 【更新】全量版本黑盒清单（L0/L1/L2/probe 执行状态 + cannsim 证据索引） |
| `issues/issue_20260903_mseg-fp32-rowstride_01.md` | 【新】ST 发现缺陷：MULTI_SEG 内段行距 fp16 粒度硬编码（fp32 非 16 倍数列错位） |
| `probe/probe_multi_seg/op_kernel/l2_normalize_multi_seg_kernel.asc` | 【修复】`MsXRowStride<T>` dtype 感知行距（fp16 逐值等价，见 issue） |
| `tests/st/results/iter2_dev_result.md` | 本文档 |

## 3. 执行记录

### 3.1 用例统一清单（gen_st_cases_manifest.py）

```
分级: l0=30, l1=576, l2=14, probe=9（共 629）
L1 禁用行（dyn_* GEIR 动态模式）: 5 条
probe 治理自检: 全部 is_enabled=0 且无错误断言 [PASS]
```

### 3.2 fixture 生成（gen_l2n_fixture.py，numpy FP64 独立参考实现）

```
共生成 74 条用例 fixture（dyn typical 5 条）；数据总量 166.9 MB
  L0 30（fp16 20 + fp32 10）+ L1 curated 44（spec_bc 12 / spec_xt 6 / det 3 / fn 18 / dyn 5）
```

### 3.3 Mock 编译 + 全量执行（bash run.sh --mock，exit 0）

| 阶段 | 结果 |
| --- | --- |
| [1] CPU Golden 正确性自测 | 10 组全 PASS（含 eps 位置红线判别式、负轴转正 bitwise、fp16 全量位型往返） |
| [2] 独立参考对拍（numpy FP64 fixture） | **74/74 PASS**（L0 静态表 + st_cases_manifest 双侧元数据漂移核对通过） |
| [3] 比较器健全性 | 4/4 PASS |
| [4] L0 Mock 管线 | **30/30 PASS**（迭代一 float16 子集 20/20 维持） |
| [5] L1 全量 golden 链路 | **576/576 PASS**；det_* 双跑 bitwise 3/3；xt1 输出==0 断言 2/2；dyn typical 5 条 |
| [6] L2 负向断言 | **14/14 按预期错误码拒绝**；正向对照 606/606 全部接受（防误拒） |
| [7] probe 治理登记 | **9/9 仅登记**（is_enabled=0、无 golden 断言） |
| 机器可读证据 | `build-mock/iter2_mock_results.json`：**703 条**（fixture 对拍 104 + 管线 606 + L2 14 + probe 9 注册） |

Mock 全量执行耗时 ~16s（486M 元素 golden 链路 + 双跑）。

### 3.4 direct_invoke cannsim kernel 级（bash direct_invoke/run.sh）

被测 kernel = **主线源码零拷贝**（迭代二 a1_main 已整合：`l2_normalize_regbase_{elewise,ar_split_d,ara_strided,multi_seg}.h`）；
Host tiling = 主线 `l2_normalize_tiling.cpp` 公式零修改复刻；平台资源运行时查询（vectorCoreNum=64 / ubSize=221184B）。

**结果：33/33 PASS**（L0 全量 30 + L1 det_* 3；matched_ratio 全部 1.000000）

| 路由 | fp16 | fp32 | max_abs_error（fp16 / fp32） |
| --- | ---: | ---: | --- |
| AR（FULLLOAD，主线 kernel） | 10（含 det 双跑 2） | 3 | 2.44e-04 / 7.94e-09 |
| AR_SPLIT_D | 3（含 **L0_010 R=5507199 实测**） | 1 | 1.91e-06 / 6.21e-10 |
| ARA_STRIDED | 6 | 3 | 2.14e-04 / 3.80e-08 |
| MULTI_SEG | 2（含 det 双跑） | 1 | 2.33e-04 / 3.23e-08 |
| ELEWISE | 2 | 2 | 2.44e-04 / 1.19e-07 |

要点：
- **非 AR 路由 fp16 12 条**（迭代一遗留：ELEWISE 2 / SPLIT_D 3 / ARA 6 / MSEG 1）全部补齐 —— 迭代一被
  "主线模板为桩" 阻塞的 9 条 + 被 FULLLOAD harness 阈值 SKIP 的 3 条 SPLIT_D 均实际执行；
- **fp32 各路由 ≥1 条**（ELEWISE 2 / SPLIT_D 1 / ARA 3 / MSEG 1 / AR 3）；
- **det_* 3 条双跑输出 bitwise 一致**（spec determinism.bitwise_reproducible=true）；
- AR 家族 FULLLOAD/SPLIT_D 由 host 运行时阈值判定（FULLLOAD 优先，exit 2 回落统一 harness 的 SPLIT_D），
  与主线判定表一致；
- 逐 case 机器可读证据：`direct_invoke/results/iter2_kernel_results.json`（33 条，
  含 route/binary/matched_ratio/max_abs_error/determinism 位点）。

**ST 发现缺陷 1 项（已闭环）**：MULTI_SEG 内段行距 fp16 粒度硬编码 —— fp32 非对齐列宽（非 16 倍数）时
kernel 读写行距与 DataCopyPad 32B 目的侧口径错位，输出错行（复现：[2,3,4]×[0,2] fp32 ratio=0.667）。
发现载体为 probe 版 mseg harness（fp32 首测即暴露）；主线整合版（a1_main）经核实已独立采用等价的
dtype 感知行距（`xNumBlock`），probe 侧以 `MsXRowStride<T>` 对齐修复（fp16 逐值等价证明 + 8 形态
回归 PASS）。详见 `issues/issue_20260903_mseg-fp32-rowstride_01.md`。

### 3.5 Real 模式编译验证

Mock 侧扩展后 Real 模式重新编译通过（libgraph/libge_runner 链接；仅 CANN 自带 array_ops.h 废弃告警，与迭代一一致）。**未执行任何 NPU 运行**（设备 Alarm）。

## 4. 验收标准逐项核对

| # | 验收项 | 判据 | 结果 |
| --- | --- | --- | --- |
| 1 | L0+L1 全量用例已实现（606 条正向 golden 链路） | Mock 管线 [4]+[5] | ✅ L0 30/30 + L1 576/576（含 dyn typical 5、det 双跑 3、xt1 零断言 2）；fixture 对拍 74/74（numpy 独立实现交叉验证） |
| 2 | Mock 编译 + CPU Golden 自测通过 | 零 CANN 依赖编译 + [1] 自测 | ✅ 0 错误 0 告警；自测 10 组全 PASS（含 eps 位置红线判别式、fp16 全量位型往返、_Float16 交叉验证） |
| 3 | L2 14 条负向断言通过 | 错误码断言（attribute_value_out_of_range / shape_mismatch / dtype_not_supported） | ✅ 14/14 按预期错误码拒绝（契约校验镜像，对齐主线 tiling 校验次序）+ 606 条正向对照全接受 |
| 4 | direct_invoke 非 AR 路由 kernel 级补齐 + fp32 覆盖 | cannsim 仿真 + 混合容差 | ✅ 非 AR fp16 12/12；fp32 各路由 ≥1（共 10 条）；33/33 PASS；det 3/3 bitwise |
| 5 | 机器证据覆盖累计必需用例（可执行 case_id 留痕） | 机器可读日志 | ✅ Mock 703 条（`build-mock/iter2_mock_results.json`）+ cannsim 33 条（`direct_invoke/results/iter2_kernel_results.json`） |
| 6 | probe 9 条不生成 golden 断言 | is_enabled=0、无断言 | ✅ 9/9 仅登记（[7] 治理断言 + fixture 生成按 is_enabled 排除 + 无任何 golden/错误断言输出） |
| 7 | 日志摘要已输出 | 响应末尾（含运行环境字段） | ✅ 见任务响应末尾 |
| 8 | L0_CASES.md 更新为全量版本 | L0/L1/L2/probe 执行状态 | ✅ 全量黑盒清单（四分级状态 + 分支矩阵 + cannsim 证据索引） |

## 5. 遗留与下一步

| 项 | 说明 |
| --- | --- |
| NPU Real 执行 | 设备 Alarm 解除后：`bash run.sh --real --all`（L0 30 条 GE IR registry invoke）；执行前按 `ascendc-ttk-devops` 流程部署算子包。L2 GE 调用级失败断言与 L1 Real 执行同批补齐 |
| GEIR 动态维 5 条（dyn_*） | TTK GEIR 模式执行（typical/shape_range 一进一出传播验证）；Mock golden 链路已按 typical shape 覆盖 |
| 探测战役 9 条（probe） | NPU 恢复后手动启用（is_enabled 0→1），仅记录实测行为；结论按 completion_gate 回写 REQUIREMENTS/spec 后方可增加断言 |
| TTK kernel 模式跑批 | `tests/st/arch35/ttk_kernel_l2_normalize_st.csv`（629 行）+ `tests/assets/golden.py` 插件（`__spec__`/`__golden__` 已就位）——A 轨道部署算子包后执行 |
| L1 全量 fixture 交叉验证 | `gen_l2n_fixture.py --subset all`（606 条全量 numpy 对拍）已支持未执行（默认 curated 44 条结构代表已覆盖全部结构变体；全量口径 ~5.5GB 数据） |
| fp32 缺陷模式推广排查 | 本迭代发现的行距粒度类缺陷（fp16 硬编码）已确认仅 probe mseg 存在（主线 + ARA 均已 dtype 感知）；issue 已留档供后续同类搬运排查 |
