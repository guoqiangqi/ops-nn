# upsample_linear1d TTK 全量上板测试结果报告（第7轮）

## 1. 测试概览

| 测试类型 | 总用例数 | 通过 | 失败 | 通过率 | 平均BIN_PERF(ms) |
| -------- | -------- | ---- | ---- | ------ | ----------------- |
| 黑盒测试 | 109 | 109 | 0 | 100.0% | 3.04 |
| 白盒测试 | 135 | 135 | 0 | 100.0% | 2.09 |
| 网络测试 | 20 | 20 | 0 | 100.0% | 10.53 |
| **合计** | **264** | **264** | **0** | **100.0%** | **3.12** |

## 2. 失败用例列表

全部通过，无失败用例。

## 3. 精度分析（按dtype x 测试类型统计）

| dtype | 测试类型 | 测试数 | 通过数 | 失败数 | 通过率 |
| ----- | -------- | ------ | ------ | ------ | ------ |
| float32 | blackbox | 48 | 48 | 0 | 100.0% |
| float32 | whitebox | 48 | 48 | 0 | 100.0% |
| float32 | network | 10 | 10 | 0 | 100.0% |
| float16 | blackbox | 33 | 33 | 0 | 100.0% |
| float16 | whitebox | 44 | 44 | 0 | 100.0% |
| float16 | network | 6 | 6 | 0 | 100.0% |
| bfloat16 | blackbox | 28 | 28 | 0 | 100.0% |
| bfloat16 | whitebox | 43 | 43 | 0 | 100.0% |
| bfloat16 | network | 4 | 4 | 0 | 100.0% |

| dtype | 合计测试数 | 合计通过数 | 合计失败数 | 合计通过率 |
| ----- | ---------- | ---------- | ---------- | ---------- |
| float32 | 106 | 106 | 0 | 100.0% |
| float16 | 83 | 83 | 0 | 100.0% |
| bfloat16 | 75 | 75 | 0 | 100.0% |

## 4. 关键路径覆盖验证表

| 关键路径 | 覆盖状态 | 验证用例 | 结果 |
| -------- | -------- | -------- | ---- |
| float32 标准上采样 | 已覆盖 | 黑盒 ti=0 (1,1,3→1,1,5) | BIN_GOLD=100.0%, BIN_PERF=1.768ms |
| float16 标准上采样 | 已覆盖 | 黑盒 ti=20 (1,1,3→1,1,5) | BIN_GOLD=100.0%, BIN_PERF=1.776ms |
| bfloat16 标准上采样 | 已覆盖 | 黑盒 ti=34 (1,1,3→1,1,5) | BIN_GOLD=100.0%, BIN_PERF=1.761ms |
| float32 大shape上采样 | 已覆盖 | 黑盒 (1,512,100→1,512,200) | BIN_GOLD=100.0%, BIN_PERF=3.094ms |
| float32 动态编译+执行 | 已覆盖 | 黑盒 DYN/CST验证 | DYN_GOLD=100.0%, CST_GOLD=100.0% |
| float16 动态编译+执行 | 已覆盖 | 黑盒 DYN/CST验证 | DYN_GOLD=100.0%, CST_GOLD=100.0% |
| bfloat16 动态编译+执行 | 已覆盖 | 黑盒 DYN/CST验证 | DYN_GOLD=100.0%, CST_GOLD=100.0% |
| 白盒边界分支 | 已覆盖 | 白盒全量135条 | BIN_GOLD=100.0% |
| 网络典型shape | 已覆盖 | 网络全量20条 | BIN_GOLD=100.0% |
| 特殊值域(nan/inf/零值) | 已覆盖 | 黑盒+白盒多条 | BIN_GOLD=100.0% |

## 5. 算子包信息

- 目标 SoC: ascend950 (Ascend950PR_958b)
- 算子代码 commit: 726ff83
- 产物路径: /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run
- 安装路径: /home/zhongheng/cann/cann-9.0.0/opp/built-in/
- 安装状态: 已安装
- 算子二进制产物: UpsampleLinear1d_xxx_high_performance.o (3个dtype变体: fp32/fp16/bf16)
- 算子tiling动态实现: upsample_linear1d_apt.py
- op-info配置: aic-ascend950-ops-info-math.json

## 6. 测试执行详情

### 执行策略
- **串行执行**: 使用 --proc-no-reuse 参数，逐一串行执行所有264条用例，避免并发锁竞争导致 rtSetDevice 超时
- **三阶段渐进验证**: 阶段1a(二进制冒烟) → 1b(动态+静态冒烟) → 2a(二进制dtype) → 2b(动态+静态dtype) → 3(全量)
- **精度容差**: float32 rtol=1e-5/atol=1e-5, float16 rtol=0.001/atol=0.001, bfloat16 rtol=0.005/atol=0.005

### 门禁测试结果
| 阶段 | 测试类型 | 结果 |
| ---- | -------- | ---- |
| 1a-黑盒二进制冒烟 | blackbox BIN_GOLD | 100.0% (BIN_PERF=1.768ms) |
| 1b-黑盒动态+静态冒烟 | blackbox DYN/CST_GOLD | 100.0%/100.0% (DYN_PERF=1.671ms, CST_PERF=1.494ms) |
| 2a-黑盒二进制分dtype | blackbox 3dtypes BIN_GOLD | 100.0% (fp32:1.406ms, fp16:1.776ms, bf16:1.761ms) |
| 2b-黑盒动态+静态分dtype | blackbox 3dtypes DYN/CST_GOLD | 100.0%/100.0% |
| 3-黑盒全量109条 | blackbox BIN_GOLD | 100.0% (avg BIN_PERF=3.04ms) |
| 1a-网络二进制冒烟 | network BIN_GOLD | 100.0% (BIN_PERF=31.348ms) |
| 1b-网络动态+静态冒烟 | network DYN/CST_GOLD | 100.0%/100.0% (DYN_PERF=31.448ms, CST_PERF=30.995ms) |
| 2a-网络二进制分dtype | network 3dtypes BIN_GOLD | 100.0% |
| 2b-网络动态+静态分dtype | network 3dtypes DYN/CST_GOLD | 100.0%/100.0% |
| 3-网络全量20条 | network BIN_GOLD | 100.0% (avg BIN_PERF=10.53ms) |
| 1a-白盒二进制冒烟 | whitebox BIN_GOLD | 100.0% (BIN_PERF=1.951ms) |
| 1b-白盒动态+静态冒烟 | whitebox DYN/CST_GOLD | 100.0%/100.0% |
| 2a-白盒二进制分dtype | whitebox 3dtypes BIN_GOLD | 100.0% |
| 2b-白盒动态+静态分dtype | whitebox 3dtypes DYN/CST_GOLD | 100.0%/100.0% |
| 3-白盒全量135条 | whitebox BIN_GOLD | 100.0% (avg BIN_PERF=2.09ms) |

### 环境变量
- source /home/zhongheng/cann/cann-9.0.0/set_env.sh
- export TTK_FULL_SOC_VERSION=Ascend950PR_958b
- export TORCH_DEVICE_BACKEND_AUTOLOAD=0

### 测试日志路径
- 黑盒: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/05_upsample_linear1d_blackbox_test_result.log
- 白盒: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/05_upsample_linear1d_whitebox_test_result.log
- 网络: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/05_upsample_linear1d_network_test_result.log

### CSV结果文件
- 黑盒: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/test_case/03_upsample_linear1d_blackbox_tse_result.csv
- 白盒: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/test_case/03_upsample_linear1d_whitebox_tse_result.csv
- 网络: /home/zhongheng/code/gen_simt_code/outputs/upsample_linear1d/test_case/03_upsample_linear1d_network_tse_result.csv

## 7. 总结

- 整体通过率: **100.0%**
- 黑盒通过率: **100.0%** (109/109条)
- 白盒通过率: **100.0%** (135/135条)
- 网络通过率: **100.0%** (20/20条)
- 测试结论: **全部通过**
- 执行方式: 串行逐一执行(--proc-no-reuse)，无并发锁竞争，无rtSetDevice超时
- 264条用例全部 BIN_GOLD=100.0%，精度验证完全通过
