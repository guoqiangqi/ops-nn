# l2_normalize ST 测试工程 — 迭代一开发期执行结果（B 轨道）

> **执行日期**：2026-09-03
> **任务**：迭代 1 C++ ST 测试工程开发（GE IR 构图 + registry invoke，无 aclnn）
> **范围**（PLAN.md 迭代一）：L0 基础用例（float16 核心 shape，FP64 golden 混合容差）；**本任务只做 Mock 编译 + CPU Golden 自测，不做 NPU 运行**（设备健康状态 Alarm，`issues/issue_20260902_npu-health-alarm_01.md`）

## 1. 执行环境

| 项目 | 值 |
| --- | --- |
| 编译器 | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0，x86_64 |
| CMake | 3.20.5 |
| Python | 3.12.9 + numpy 1.26.4（fixture 生成 / 独立参考实现） |
| CANN | 9.2.0（`/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0`，仅 Real 模式编译验证使用） |
| NPU | Ascend950PR_9579 × 1，健康状态 **Alarm**（未执行任何 NPU 运行） |
| 编译并行度 | -j16（上限约束） |

## 2. 交付物清单（全部落盘）

| 文件 | 说明 |
| --- | --- |
| `tests/st/test_geir_l2_normalize.cpp` | 测试入口：GE IR 构图（`op::Data → op::L2Normalize`）+ registry invoke（`ge::Session::RunGraph`）；Mock/Real 双模式；内置 30 条 L0 用例表、FP64 canndev golden、混合容差比对（双门槛）、fp16 转换（自带 RNE 实现 + 全量位型往返自检） |
| `tests/st/CMakeLists.txt` | `USE_MOCK` 开关；Mock 零 CANN 依赖；Real 链接 `libgraph.so`/`libge_runner.so`，include GE 头 + 算子自带 `op_graph/l2_normalize_proto.h` |
| `tests/st/run.sh` | `--mock` / `--real` / `--all` / `--filter` / `--list`；`--mock` 自动执行 fixture 生成 → 编译 → 测试 |
| `tests/st/scripts/gen_l2n_fixture.py` | 对拍 fixture 生成：从 L0 CSV（真值源）筛选迭代一 fp16 子集，PCG64（sha256(用例名) 派生种子）生成输入，numpy FP64 golden 落盘 + manifest（供 C++ 侧核对防表漂移） |
| `tests/st/L0_CASES.md` | 黑盒执行清单：30 条 L0（分级/启用状态/迭代一子集标注）+ 分支覆盖 + 非 L0 清单登记（probe `is_enabled=0` 无 golden 断言） |
| `tests/st/results/iter1_dev_result.md` | 本文档（开发期执行结果记录） |
| `tests/assets/golden.py` | TTK golden 插件（`__spec__`/`__golden__`，对齐同族 `l2_normalize_grad` 先例形态）+ 独立参考实现 `compute_golden_fp64`（numpy FP64，canndev 公式直译） |

## 3. 执行记录

### 3.1 Python 独立参考实现（tests/assets/golden.py）手算锚点校验

```bash
cd tests/assets && python3 -c "… 8 组锚点断言 …"
# 输出: golden.py 手算锚点校验: 全部 PASS（8 组）
```

覆盖：基础归约 [3,4]×[0]→[0.6,0.8]；空 axis 不归约 [2,-3,0]×[]→[1,-1,0]；**eps 位于 sqrt 内部判别式** [0.001]×[] eps=1e-4→0.1（PyTorch `F.normalize` 语义会给 1.0，证明未混用）；负轴转正（[-1]≡[2]、[-3]≡[0] bitwise）；多轴 keepdims (2,2,2)×[0,2] 手算（sqrt(66)/sqrt(138)）；eps=0 非零和；全零输入；fp16 输入 60000 上转 FP64 计算（xt2 语义）。

### 3.2 对拍 fixture 生成（gen_l2n_fixture.py）

```bash
python3 tests/st/scripts/gen_l2n_fixture.py --out tests/st/build-mock/fixtures --dtypes float16
# 共生成 20 条用例 fixture；manifest: manifest.tsv；数据总量 116.8 MB
```

20 条 = 迭代一 fp16 子集（脚本基线 13 + 规格分支直通 7），逐条打印 shape/axis/eps/numel/max|golden|；全部 golden 有限值（锁定 Golden 域内）。种子 = sha256(testcase_name) 前 8 字节（固定可复现，与行序无关）。

### 3.3 Mock 编译（验收项）

```bash
cd tests/st/build-mock && cmake .. -DUSE_MOCK=ON && make -j16
# -- Building with MOCK - CPU golden + fixture cross-check, no NPU/CANN needed
# [100%] Built target test_geir_l2_normalize        → 0 error / 0 warning
```

**结果：Mock 编译通过（0 错误、0 告警）。**

### 3.4 CPU Golden 自测 + 独立参考对拍 + 比较器 + 管线演练（验收项）

命令：`./build-mock/test_geir_l2_normalize --fixtures ./build-mock/fixtures`（exit 0）

**[1] CPU Golden 正确性自测 — 全部 PASS**

| 组 | 校验点 | 结果 |
| --- | --- | --- |
| (1) | 基础单轴归约 [3,4]×[0] → [0.6, 0.8]（FP64 精确） | PASS |
| (2) | 空 axis 不归约（s=x²）[2,-3,0]×[] → [1,-1,0] | PASS |
| (3) | **eps 位置红线**：[0.001,0]×[] eps=1e-4 → [0.1, 0]（先 max 后 sqrt；PyTorch 式会得 [1.0, 0]，证明公式未混用） | PASS |
| (4a)(4b) | 负轴转正：axis=[-1]≡[2]、axis=[-3]≡[0]（24 元素 bitwise 一致） | PASS |
| (5) | 多轴 keepdims 广播 (2,2,2)×[0,2]（手算 sqrt(66)/sqrt(138) 六点位） | PASS |
| (6a) | eps 下限生效（eps=1.0 > 平方和 → den=1，y=x） | PASS |
| (6b) | eps=0 非零和（无值域拦截，bc5 语义） | PASS |
| (7) | 全零输入 + eps=1e-4 → 输出全零（xt1 语义） | PASS |
| (8) | fp16 转换锚点 12 项（含 65504 上限、min/max subnormal、Inf、60000 上溢边界、0.1 RNE） | PASS |
| (9) | fp16 全量有限位型往返（31744 位型 × 正负，decode→encode 逐位还原） | PASS |
| (10) | 与编译器内建 `_Float16` 转换交叉验证（984 项抽样，0 不一致） | PASS |

**[2] 独立参考实现对拍（numpy FP64 fixture，20 条 fp16 迭代一子集）— 20/20 PASS**

```
对拍汇总: 20/20 通过
```

C++ FP64 golden 与 `tests/assets/golden.py` numpy FP64 golden 逐用例对拍：18 条 **bitwise 一致**（max\|cpp-py\|=0.000e+00），2 条最大差 2.359e-16 / 4.337e-18（L0_010 n=5507199、tk_ar_split_8x65536 n=524288，大长度顺序累加 vs numpy 成对累加的 FP64 舍入次序差），全部远低于对拍阈值 1e-12（留 100 倍裕量）与 fp16 验收容差 1.953125e-3。manifest 元数据（dtype/rank/shape/axis/eps/值域/元素数）与 C++ 用例表逐项核对通过（无表漂移）。

**[3] 比较器健全性（防"永真"比较器）— 4/4 PASS**

| 项 | 预期 | 实测 |
| --- | --- | --- |
| (a) identical → pass | ratio=1.0, maxAbs=0 | PASS（ratio=1.0000） |
| (b) fp16 输出量化误差（≤半 ulp 4.88e-4）→ pass | 容差口径自证 | PASS（maxAbs=2.436e-04） |
| (c) 全量偏移 +0.01 → matched_ratio 门限拒绝 | ratio < 0.99 | PASS（ratio=0.0000） |
| (d) 少数元素大偏移（2/1000, ±0.5）→ max_abs 门限拒绝 | ratio≥0.99 但 maxAbs>0.1 | PASS（ratio=0.9980，maxAbs=5.000e-01） |

**[4] Mock 管线演练（30 条 L0 全量）— 30/30 PASS，迭代一子集 20/20 PASS**

```
管线汇总: 30 通过 / 0 失败；迭代一验收子集（float16）: 20/20 通过
```

逐条执行：确定性 PRNG 输入（值域/shape/axis/eps 取自用例表）→ FP64 golden → 输出 dtype 量化（模拟被测算子输出侧 cast）→ 混合容差比对。全部 ratio=1.000000；fp16 maxAbs ≤ 2.441e-04（≤ 半 ulp，≤ limit 0.1）；fp32 maxAbs ≤ 3.725e-09（≤ limit 0.01）。TilingKey 分支直通矩阵全覆盖（ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG × fp16/fp32）。

### 3.5 Real 模式编译验证（额外项，未运行）

```bash
source Ascend/cann-9.2.0/set_env.sh
cd tests/st/build-real && cmake .. && make -j16
# -- Building with REAL - GE IR graph + registry invoke on NPU
# libgraph: …/cann-9.2.0/lib64/libgraph.so；libge_runner: …/lib64/libge_runner.so
# [100%] Built target test_geir_l2_normalize
```

**结果：Real 模式编译通过**（0 错误；仅 1 条 CANN 自带 `array_ops.h` 的 `#warning`——2026-12 废弃预告，属 CANN 内部通知，替代头 `ops_proto_legacy.h` 为全量聚合头会与算子自带 proto 重复声明 `REG_OP(L2Normalize)`，故保留现用头）。GE IR 构图代码（`op::Data → op::L2Normalize`、`set_attr_axis`/`set_attr_eps`、`Session::AddGraph/RunGraph/RemoveGraph`）与非 deprecated `AscendString` 重载全部编译验证通过。**未执行任何 NPU 运行**（设备 Alarm）。

### 3.6 run.sh 端到端验证

```bash
bash tests/st/run.sh --mock     # exit 0：fixture 生成(20) → 编译(0 err/0 warn) → 测试 ALL PASS
bash tests/st/run.sh --list     # 30 条 L0 用例清单正常输出
```

## 4. 验收标准逐项核对

| # | 验收项 | 判据 | 结果 |
| --- | --- | --- | --- |
| 1 | L0 标准用例已实现 | 30 条 L0 工程就位，迭代一执行子集 = 20 条 fp16 | ✅ 30 条用例表内置（`--list` 可查）；Mock 管线 30/30、迭代一 fp16 子集 20/20；L0_CASES.md 清单落盘 |
| 2 | Mock 编译通过 | C++ 测试工程编译无错 | ✅ 0 错误 / 0 告警（§3.3）；Real 模式编译额外通过（§3.5） |
| 3 | CPU Golden 自测通过 | FP64 canndev 公式（先 max 后 sqrt、空 axis s=x²、负轴转正、多轴 keepdims）；严禁 F.normalize；与独立参考实现对拍 | ✅ 自测 10 组全 PASS（§3.4[1]，含 PyTorch 公式判别式）；对拍 20/20（18 条 bitwise 一致，最大差 2.4e-16 ≪ 1e-12） |
| 4 | 日志摘要已输出 | 响应末尾 | ✅ 见任务响应末尾 |

## 5. 遗留与下一步

| 项 | 说明 |
| --- | --- |
| NPU Real 执行 | 设备 Alarm 处理后执行 `bash run.sh --real`（默认迭代一 20 条 fp16 子集）；执行前需按 `ascendc-ttk-devops` 流程将算子包部署进 CANN |
| PyTorch 接入测试 | 本任务只开发 C++ 测试；PyTorch 测试由后续独立任务完成 |
| 迭代二扩展 | fp32 双 binary 10 条 L0 + L1（576）/L2（14）全量；GEIR 动态维 5 条（`dyn_*`，TTK GEIR 模式）；探测战役 9 条（`is_enabled=0`，无 golden 断言，实测后按 completion_gate 回写） |
| TTK golden 插件 | `tests/assets/golden.py` 已就位（`__spec__`/`__golden__`）；TTK kernel 模式跑批时经 `--plugin` 挂载，CSV 容差列已按 spec 填充 |
