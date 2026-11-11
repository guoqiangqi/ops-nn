# UnionSparseGen ATK 交付件

本工程以 CPU 独立集合标杆检查三个完整 int32 输出，精度标准为 `equal`：逐元素完全一致，包含 idx 的 -1 padding、mask 的 0 padding 和有符号 bit31。不是浮点容差标准。

最新修复结果见 [A5 Y128修复报告](a5_y128_fix_report.md)；两端完整小算子拼接基线见 [Y128重点验证报告](validation_report.md)。

当前M01～M03接口使用可选cuQ及整数mask_type=1，见[逐项整改记录](../../docs/review/M01_M05_implementation_checklist.md)。本轮仅迁移接口字段，保留原200项几何/seed和Y/W/排序/尾部组合；M06的规格收口及新200项集合暂缓。历史报告不是本轮新ABI的完整200项设备验收。

## 文件和入口

| 文件 | 用途 |
|---|---|
| `union_sparse_gen.yaml` | ATK 输入 schema，注册 generator；输入为真实六路张量及属性，不使用 marker |
| `gen_atk_union_sparse_gen.py` | 注册 `generator_union_sparse_gen`；冻结前200项，继续增大 `-dt` 时扩展种子/几何 |
| `atk_union_sparse_gen.json` | 200项精度矩阵，166项 Y128 |
| `atk_union_sparse_gen_perf.json` | 同一200项性能矩阵 |
| `atk_union_sparse_gen_mss_a2.json`、`_mss_a5.json` | 每架构每个实际 tilingkey 恰好一项，共5项；确定性和内存共用 |
| `atk_union_sparse_gen_specs.json` | 人可读的存储/有效长度、模式、seed 清单，由 generator 同源生成 |
| `executor_union_sparse_gen.py` | CPU 独立 golden、正式 NPU launcher、全 NPU 小算子角色 |
| `union_sparse_gen_data.py` | 固定 seed 构造输入；所有生成和 H2D 都在计时外 |
| `npu_small_ops.py` | 全 NPU 等价小算子实现，无 Union 调用、`.cpu()`、`.item()` 或同步 |
| `scripts/benchmark_union_sparse_gen.py` | 完整链路正反窗 A/B，保存所有组样本、输入输出 SHA、二进制 SHA |
| `scripts/run_atk.sh` | 生成、精度、确定性、内存、性能入口 |
| `test_case_design_report.md` | 场景设计、覆盖和性能口径 |

ATK可能重排生成的JSON并重编号；`case_id`属性是稳定的矩阵编号，executor按它选择输入构造并校验实际配置的shape/属性一致，不能使用报告行号替代它。

CPU 标杆位于上一级 `golden.py`，随该算子的 tests 目录一起交付。先加载匹配硬件的 CANN 环境、torch/torch_npu、ATK 及本算子 Torch 扩展和 OPP 包；不依赖 FLA 的框架或 ABI。

```bash
export PYTHONPATH=/path/to/torch_install:$PYTHONPATH
export USM_EXPECTED_VENDOR=/path/to/install/vendors/custom_nn_nn
export ASCEND_CUSTOM_OPP_PATH=$USM_EXPECTED_VENDOR
export LD_LIBRARY_PATH=$USM_EXPECTED_VENDOR/op_api/lib:$LD_LIBRARY_PATH
# 参数1 a2/a5，参数2物理卡号。测试前检查卡健康、无其他作业。
bash scripts/run_atk.sh a2 7 gen
bash scripts/run_atk.sh a2 7 accuracy
bash scripts/run_atk.sh a2 7 determinism
bash scripts/run_atk.sh a2 7 performance
bash scripts/run_atk.sh a2 7 model
# 内存检查必须改用同一源码构建的 sanitizer 插桩包及其 Torch 路径/JIT目录。
bash scripts/run_atk.sh a2 7 memory
```

A5 将第一个参数改为 `a5` 并指定健康空卡。确定性默认50次；内存为 memcheck。返回码为0不能单独证明测试通过，须审阅 ATK 汇总、case 结果及 sanitizer 的实际 kernel 检查条目。通过主机 info 日志中的 `plan/key` 或 profiler 的 tilingkey 核实覆盖。

## 性能对照的边界

被测融合路径使用正式 native launcher，metadata 已在 NPU，G/Lmax 由入口既有 CPU 元数据计算。小算子路径的过滤、可见性判断、补尾、去重、并集、membership 和 exactMask 全部在 NPU 上执行，绝不调用 Union。两者只共享输入和输出契约。

分别测排序压紧与有界稠密 occupancy 两种小算子方案（定轴 index_select 取代通用高级索引）；报告按两窗合并中位数选较快的完整链路，并保留两方案原始计时。稠密工作区超过16MiB时不运行稠密方案。A2 使用范围已证明可精确表示的 FP32 编码键排序，A5 使用 int32 排序；范围超限明确报错，不做静默近似。

常量索引和位掩码查找表在计时外创建；基于实际长度的运行逻辑全部计时。B=1 利用存储形状确定 query 位置，B>1 使用 NPU 前缀和及 searchsorted 定位请求，不读取设备长度回 CPU。SDK 不支持的张量左移已替换为 NPU 常量表索引，禁止接受含 CPU fallback 的计时。

每窗 warmup5、repeat50、3组，先融合→小算子，再反向小算子→融合。计时包含中间张量和输出分配、所有小算子调度与执行；数据构造、H2D、CPU 标杆及输出校验不计时。NPU Event 测的是整条调用区间，包含 host 发射空隙；同时保存 wall time，不把它称作单 kernel 时间。正式验收需配套记录设备占用和 PID 身份；共享服务器被外部作业插入的窗口作废保留。

输入为合成数据，不是模型 dump，也不代表 attention 端到端性能；额外 `model` 集合提供10个 Y128 同规模合成用例。

最新A5 Y128慢例修复及最终回归结果见 [修复报告](a5_y128_fix_report.md)；历史200项完整拼接基线见 [原验证报告](validation_report.md)。
