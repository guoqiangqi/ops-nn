# softmax_grad_ext ara 场景性能采集框架（备跑）

> **备跑：本环境无 NPU，上板后执行。**
> 本框架在无 NPU 环境落盘，须在上板环境（arch35：ascend950 / ascend350，
> CANN 已安装并 source）执行。执行前请先完成算子编译安装与单用例执行载体确认。

## 1. 文件组成

| 文件 | 位置 | 用途 |
|------|------|------|
| `ttk_kernel_softmax_grad_ext_perf.csv` | `../st/arch35/` | 采集用例表（18 条，ara_full_load / ara_recompute 两条路由的代表性 shape/dtype；schema 与引号格式——元组及 attributes 字段均带双引号——与既有 `ttk_kernel_softmax_grad_ext_st.csv` 逐字对齐，标准 csv 解析 17 列不错位，命名对齐仓内 `ttk_kernel_<op>_perf.csv` 先例） |
| `run_perf_ara.sh` | 本目录 | **备跑执行入口**：环境预检（python3 / msprof / NPU 设备）+ 委托 `perf_ara.py` |
| `perf_ara.py` | 本目录 | 采集编排（多轮 msprof）+ 结果分析（中位数/离散度 + 瓶颈维度分解 + Bound 判定） |
| `output/` | 本目录（运行时生成） | 采集产物与分析报告（已 gitignore，勿提交） |

## 2. 采集口径（对齐 ops-profiling skill 的 msprof 标准模式）

1. 正式采集前 **warm-up N 次**（默认 3，规避 DVFS）；
2. 每轮按序采集 **7 组 aic-metrics**：PipeUtilization / ArithmeticUtilization /
   Memory / MemoryL0 / MemoryUB / L2Cache / ResourceConflictRatio，
   命令行：`msprof --output=<dir> --ai-core=on --aic-metrics=<M> --task-time=on --ascendcl=on -- <app>`；
3. 每轮追加 **1 组 sample-based**（`--aic-mode=sample-based --aic-freq=100`，
   `aicore.db` 保留于 `PROF_Sample/`，可供 ops-profiling 的
   `msprof_perf_summary.py` 做逐核负载均衡深度分析）；
4. **多轮采集**（默认 5 轮），每轮一个 `PROF_GROUP_<ts>` 目录；
5. 统计 Task Duration 的**中位数与离散度**（P90 / CV / 极差，跨轮）；
6. **瓶颈维度分解**：计算（Vector，`aiv_vec`）/ 搬入（MTE2，GM→UB，`aiv_mte2`）/
   搬出（MTE3，UB→GM，`aiv_mte3`）/ 标量（Scalar，`aiv_scalar`）各自耗时与
   占比（跨轮中位数 + 范围）；另附 Cube / FixPipe / MTE1 / ScalarLdst 参考值、
   带宽与搬运量（Memory 组）、bank conflict（ResourceConflictRatio 组）；
7. 主 Bound 判定按 ops-profiling 优先级表：MTE2 > CUBE > VEC > FIXP > MTE3 >
   SCALAR（单指标 >80% 成立；MTE2/CUBE 另有「占比最大且 >70%」分支）。

> ratio 归一化说明：op_summary 中 ratio 值 ≤1 视为小数（×100 → 百分比），>1 视为
> 已是百分数；原始值同时保留在 `perf_result.json`。

## 3. 用例表（18 条）与路由说明

ext 侧 A5 分界（3 输入 in-queue UB 计量）：float32 full_load R≤119 / recompute
R≥120；float16、bfloat16 full_load R≤95 / recompute R≥96。

| 用例 | shape | axes | dtype | x2 | 合轴 (a1,r,a0) | 预期路由 |
|------|-------|------|-------|----|----------------|----------|
| Perf_ara_full_load_fp32_205x76x204 | (205,76,204) | 1 | fp32 | 同 shape | (205,76,204) | ara_full_load |
| Perf_ara_full_load_fp16_354x42x354 | (354,42,354) | 1 | fp16 | 同 shape | (354,42,354) | ara_full_load |
| Perf_ara_full_load_bf16_84x43682 | (84,43682) | 0 | bf16 | 同 shape | (1,84,43682) | ara_full_load |
| Perf_ara_full_load_fp16_r95_95x300 | (95,300) | 0 | fp16 | 同 shape | (1,95,300) | ara_full_load（分界上侧） |
| Perf_ara_full_load_fp32_r119_119x300 | (119,300) | 0 | fp32 | 同 shape | (1,119,300) | ara_full_load（分界上侧） |
| Perf_ara_full_load_fp32_205x76x204_scalar | (205,76,204) | 1 | fp32 | (1,) | (205,76,204) | ara_full_load（标量广播） |
| Perf_ara_full_load_fp16_354x42x354_scalar | (354,42,354) | 1 | fp16 | (1,) | (354,42,354) | ara_full_load（标量广播） |
| Perf_ara_recompute_fp32_1395x87 | (1395,87) | 0 | fp32 | 同 shape | (1,1395,87) | ara_recompute |
| Perf_ara_recompute_fp32_125x45454 | (125,45454) | 0 | fp32 | 同 shape | (1,125,45454) | ara_recompute（参照 full_load 大 R 漂移） |
| Perf_ara_recompute_fp32_22x2945x58 | (22,2945,58) | 1 | fp32 | 同 shape | (22,2945,58) | ara_recompute（binAdd 尾块 1） |
| Perf_ara_recompute_fp16_1970x69 | (1970,69) | 0 | fp16 | 同 shape | (1,1970,69) | ara_recompute |
| Perf_ara_recompute_fp16_14x768x99 | (14,768,99) | 1 | fp16 | 同 shape | (14,768,99) | ara_recompute |
| Perf_ara_recompute_bf16_1396x194 | (1396,194) | 0 | bf16 | 同 shape | (1,1396,194) | ara_recompute |
| Perf_ara_recompute_bf16_1580x69 | (1580,69) | 0 | bf16 | 同 shape | (1,1580,69) | ara_recompute |
| Perf_ara_recompute_fp16_r96_96x300 | (96,300) | 0 | fp16 | 同 shape | (1,96,300) | ara_recompute（分界下侧） |
| Perf_ara_recompute_fp32_r120_120x300 | (120,300) | 0 | fp32 | 同 shape | (1,120,300) | ara_recompute（分界下侧） |
| Perf_ara_recompute_fp32_22x2945x58_scalar | (22,2945,58) | 1 | fp32 | (1,) | (22,2945,58) | ara_recompute（标量广播） |
| Perf_ara_recompute_fp16_14x768x99_scalar | (14,768,99) | 1 | fp16 | (1,) | (14,768,99) | ara_recompute（标量广播） |

> **边界对 axes 取值说明**：kernel `GetShapeAttrsInfo` 语义为「axes 指向的维为
> R、其后维乘积为 A0」。测试方案 §4.2 B1 中边界对写作 `(R,300) axes=1`，按该
> 语义 R=300、A0=1，不触发 ara 路由，与其自身 R=95/96/119/120 的 factorMax 推导
> 矛盾；本表按 kernel 语义与方案 R 值意图取 **axes=0**（R 为首维、A0=300）。
> `perf_ara.py cases` 会在合轴 a0==1 且 r!=1 时告警防呆。

## 4. 备跑执行步骤（上板环境）

```bash
cd activation/softmax_grad_ext/tests/perf

# 0) 环境预检通过（run_perf_ara.sh 对 collect/all 自动检查 msprof 与 NPU 设备）
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按 CANN 实际安装路径

# 1) 查看用例与预期路由（无需 NPU）
bash run_perf_ara.sh cases

# 2) 确认单用例执行载体并接线 runner（--runner 必填）
#    runner 为「执行一条用例」的命令模板，占位符：
#      {case} 用例名 | {csv} 用例表路径 | {shape} shape（逗号连，如 205,76,204）
#      {axes} | {dtype} | {x2}（scalar / same_shape） | {route}
#    示例（ttk 单用例形态，按上板环境实际 CLI 调整）：
RUNNER='ttk-run --csv {csv} --case {case}'
#    示例（自定义直调可执行形态）：
RUNNER='./build/softmax_grad_ext_perf_case {shape} {axes} {dtype} {x2}'

# 3) 冒烟（quick：单用例、仅 1 组 PipeUtilization，验证 runner 接线）
bash run_perf_ara.sh collect --runner "$RUNNER" --cases 'Perf_ara_full_load_fp32_205x76x204' \
     --quick --output ./output_smoke

# 4) 正式采集（全部用例 × 5 轮 × 7 metrics + sample）
bash run_perf_ara.sh all --runner "$RUNNER" --rounds 5 --warmup 3 --device 0

#    仅补分析（采集完成后可重复执行，不重采集）
bash run_perf_ara.sh analyze
```

## 5. 输出说明

```
output/
├── collection_manifest.json            # 采集配置与逐轮状态（runner/轮数/warmup/设备）
├── perf_report.md                      # 性能报告（汇总表 + 分用例：中位数/离散度/
│                                       #   瓶颈维度分解/Bound 判定/带宽/冲突）
├── perf_result.json                    # 结构化结果（含逐轮原始值）
└── <case>/
    ├── collection_manifest.json        # 该用例参数与逐轮 metric 状态
    └── round_NNN/
        └── PROF_GROUP_<ts>/
            ├── PROF_PipeUtilization/   # 瓶颈维度分解数据源（op_summary_*.csv）
            ├── PROF_ArithmeticUtilization/ ...（共 7 组）
            └── PROF_Sample/            # sample-based（aicore.db，逐核分析用）
```

- 每轮 `PROF_GROUP` 结构与 ops-profiling skill 一致，任一轮可单独交给
  `msprof_perf_summary.py <PROF_GROUP 目录>` 做深度归档与逐核负载均衡分析；
- `output/` 已 gitignore（msprof 原始数据体积大），仅回传 `perf_report.md` /
  `perf_result.json`。

## 6. 注意事项

1. **runner 必填**：本仓 ST/perf csv 由外部 ttk（ops-test-kit）框架消费，
   单用例 CLI 以其上板环境实际为准；框架本身只负责 msprof 包裹与统计分析，
   不绑定具体执行载体。
2. warm-up 首次失败即判该用例失败（默认中止，`--keep-going` 可跳过继续）；
   msprof 单组失败记录于 manifest 并继续，分析时按缺失处理。
3. 重复 collect 到同一 `--output` 会因用例目录已存在而拒绝，避免混轮；
   换新 `--output` 或先清理。
4. 关注指标判定参考（repo-test-develop）：Task Duration 实际 vs 理论差距 <20%、
   核间耗时差异 <10%、bank conflict <5%、头开销 <10%。
5. MC² 说明：本算子为单卡 AIV 矢量算子，无多 rank 通信，不适用 MC² 采集分支。
