# stride_add 算子开发总结报告

## 1. 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | stride_add |
| 规范化算子名 | stride_add |
| 开发日期 | 2026-06-08 ~ 2026-06-10 |
| 芯片版本 | ascend950 |
| CANN版本 | 9.0.0 |
| 流程模式 | 完整模式（审查+可视化+网络用例+性能优化+TTK+完整交付） |

## 2. 算子概述

StrideAdd 是 NC1HWC0 格式 5D 张量的局部逐元素加法算子。从 x1 和 x2 的 C1 维度指定偏移位置开始，取出 c1_len 个 C1 块数据进行加法运算。

计算公式：`y[n, c, h, w, c0] = x1[n, x1_c1_offset + c, h, w, c0] + x2[n, x2_c1_offset + c, h, w, c0]`

## 3. 各阶段交付件清单

### 3.1 需求分析 (SE)

| 交付件 | 路径 | 状态 |
|--------|------|------|
| SE文档v2.1 | `outputs/stride_add/01_stride_add_se.md` | ✅ 通过（经2轮用户审查修复15+6个问题，v2.1修正aclnn接口签名） |
| Ascend分析 | `outputs/stride_add/01_stride_add_ascend_analysis.md` | ✅ |
| 竞品分析 | `outputs/stride_add/01_stride_add_competitor_analysis.md` | ✅ |

### 3.2 详细设计 (MDE)

| 交付件 | 路径 | 状态 |
|--------|------|------|
| MDE文档 | `outputs/stride_add/02_stride_add_mde.md` | ✅ 通过（经4轮代码审查同步修复5处内部矛盾） |

关键设计决策：
- INDEX_SIZE_T 模板化：uint32_t路径1024线程，uint64_t路径512线程
- UintDiv 快除替代 VF 内除法
- bf16 类型提升策略（bf16→fp32→add→bf16）
- 空 tensor fast return（totalElements=0时needCoreNum=1, perCoreElements=0）

### 3.3 测试用例 (TSE)

| 交付件 | 路径 | 状态 |
|--------|------|------|
| 黑盒用例128条 | `outputs/stride_add/test_case/03_stride_add_blackbox_tse.csv` | ✅ |
| 网络用例13条 | `outputs/stride_add/test_case/03_stride_add_network_tse.csv` | ✅ |
| 白盒用例35条 | `outputs/stride_add/test_case/03_stride_add_whitebox_tse.csv` | ✅ |
| aclnn用例15条 | `outputs/stride_add/test_case/03_stride_add_aclnnStrideAdd_aclnn_tse.csv` | ✅ |
| 分支覆盖报告 | `outputs/stride_add/test_case/03_stride_add_branch_coverage.md` | ✅ |
| Golden脚本 | `outputs/stride_add/golden/golden.py` | ✅ |
| hooks.py | `outputs/stride_add/test_case/hooks.py` | ✅ |
| operator_spec.yaml | `outputs/stride_add/test_case/operator_spec.yaml` | ✅ |
| shapes.json | `outputs/stride_add/test_case/shapes.json` | ✅ |

### 3.4 设计审查

| 交付件 | 路径 | 状态 |
|--------|------|------|
| 设计审查R1 | `logs/stride_add/reviews/04_stride_add_design_review_v1.md` | FAIL → 修复 |
| 设计审查R2 | `logs/stride_add/reviews/04_stride_add_design_review_v2.md` | ✅ PASS |

### 3.5 算子开发 + 编译 + 性能优化

| 交付件 | 路径 | 状态 |
|--------|------|------|
| 算子入口 | `ops_math_skeleton/custom/stride_add/op_kernel/stride_add_apt.cpp` | ✅ |
| SIMT Kernel | `ops_math_skeleton/custom/stride_add/op_kernel/arch35/stride_add_simt.h` | ✅ |
| Tiling实现 | `ops_math_skeleton/custom/stride_add/op_host/arch35/stride_add_tiling.cpp` | ✅ |
| 算子定义 | `ops_math_skeleton/custom/stride_add/op_host/stride_add_def.cpp` | ✅ |
| Shape推导 | `ops_math_skeleton/custom/stride_add/op_host/stride_add_infershape.cpp` | ✅ |
| Tiling数据结构 | `ops_math_skeleton/custom/stride_add/op_kernel/arch35/stride_add_tiling_data.h` | ✅ |
| Tiling Key | `ops_math_skeleton/custom/stride_add/op_kernel/arch35/stride_add_tiling_key.h` | ✅ |
| CMakeLists.txt | `ops_math_skeleton/custom/stride_add/CMakeLists.txt` | ✅ |
| 算子README | `ops_math_skeleton/custom/stride_add/README.md` | ✅ |
| .run包 | `ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run` | ✅ 881KB（ACLNNTYPE aclnn） |

性能优化措施：
- 阶段1：INDEX_SIZE_T模板化 + UintDiv快除 + __launch_bounds__模板化（已应用并验证）

### 3.6 代码审查

| 交付件 | 路径 | 状态 |
|--------|------|------|
| 代码审查R1 | `logs/stride_add/reviews/04_stride_add_code_review_v1.md` | FAIL → 修复 |
| 代码审查R2 | `logs/stride_add/reviews/04_stride_add_code_review_v2.md` | FAIL → 修复 |
| 代码审查R3 | `logs/stride_add/reviews/04_stride_add_code_review_v3.md` | FAIL → MDE同步修复 |
| 代码审查R4 | `logs/stride_add/reviews/04_stride_add_code_review_v4.md` | ✅ PASS（3个信息性备注） |

R3→R4修复内容：
- apt.cpp dispatch扩展6个VF索引参数的use32Bit判断
- 删除死代码StrideAddTilingKey enum
- MDE §5.1/5.2/5.3/2.2/8.2全部同步更新

### 3.7 TTK上板测试

| 交付件 | 路径 | 状态 |
|--------|------|------|
| 测试报告v1 | `outputs/stride_add/05_stride_add_test_report_v1.md` | 107+13+46=166通过（1条白盒shape越界FAIL） |
| 测试报告v2 | `outputs/stride_add/05_stride_add_test_report_v2.md` | 阻塞（黑盒CSV nan/inf崩溃+ASCEND_OPP_PATH不一致） |
| 测试报告v3 | `outputs/stride_add/05_stride_add_test_report_v3.md` | 阻塞（ASCEND_OPP_PATH不一致→DynProfiling超时） |
| 测试报告v4 | `outputs/stride_add/05_stride_add_test_report_v4.md` | ✅ **176/176 全部通过 100%** |
| 测试报告v5 | `outputs/stride_add/05_stride_add_test_report_v5.md` | ✅ **176/176 全部通过 100%（v5新包实测，非v4引用）** |

v4成功关键：.run包安装路径与ASCEND_OPP_PATH一致 + 环境设置顺序严格 + SIMT模式-b=false -d=true -c=true
v5重测原因：ACLNNTYPE从aclnn_exclude改为aclnn后重新编译.run包，需用新包全量验证。v5所有176条均为新包实测（黑盒128+网络13+白盒35），未引用v4数据。

### 3.8 资源消耗统计

| 交付件 | 路径 | 状态 |
|--------|------|------|
| 资源统计 | `outputs/stride_add/06_stride_add_resource_stats.md` | ✅ |

关键数据：
- 总耗时：20.8h
- 总LLM调用：1013次
- 总Input Tokens：11.6M
- 费用最高子代理：op_test（3.5h, 10.1M tokens）、op_dev（1.1h, 26.7M tokens）

## 4. 支持的数据类型与格式

| 输入x1 | 输入x2 | 输出y | 格式 |
|--------|--------|-------|------|
| FLOAT32 | FLOAT32 | FLOAT32 | NC1HWC0 |
| FLOAT16 | FLOAT16 | FLOAT16 | NC1HWC0 |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | NC1HWC0 |

约束：x1和x2 dtype必须一致；C0=16；c1_len>0；x1_c1_offset≥0, x2_c1_offset≥0。

## 5. 代码目录结构

```
ops_math_skeleton/custom/stride_add/
├── CMakeLists.txt
├── README.md
├── examples/test_geir_stride_add.cpp
├── examples/test_aclnn_stride_add_st.cpp
├── examples/test_aclnn_stride_add_sim_mini.cpp
├── op_graph/stride_add_graph_infer.cpp
├── op_graph/stride_add_proto.h
├── op_host/
│   ├── arch35/stride_add_tiling.cpp
│   ├── config/ascend950/stride_add_simplified_key.ini
│   ├── stride_add_def.cpp
│   └── stride_add_infershape.cpp
├── op_kernel/
│   ├── arch35/stride_add_simt.h
│   ├── arch35/stride_add_tiling_data.h
│   ├── arch35/stride_add_tiling_key.h
│   └── stride_add_apt.cpp
└── tests/
    ├── assets/golden.py
    └── ut/
        ├── op_host/
        │   ├── arch35/test_stride_add_tiling.cpp
        │   └── test_stride_add_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt
            ├── stride_add_data/compare_data.py
            ├── stride_add_data/gen_data.py
            ├── stride_add_tiling.h
            └── test_stride_add.cpp
```

## 6. 交付件总目录

```
outputs/stride_add/
├── 00_checkpoint_stride_add.json
├── 01_stride_add_se.md
├── 01_stride_add_ascend_analysis.md
├── 01_stride_add_competitor_analysis.md
├── 02_stride_add_mde.md
├── 04_stride_add_summary.md
├── 05_stride_add_test_report_v1.md
├── 05_stride_add_test_report_v2.md
├── 05_stride_add_test_report_v3.md
├── 05_stride_add_test_report_v4.md
├── 05_stride_add_test_report_v5.md
├── 06_stride_add_resource_stats.md
├── golden/golden.py
├── test_case/
│   ├── 03_stride_add_blackbox_tse.csv
│   ├── 03_stride_add_network_tse.csv
│   ├── 03_stride_add_whitebox_tse.csv
│   ├── 03_stride_add_aclnnStrideAdd_aclnn_tse.csv
│   ├── 03_stride_add_branch_coverage.md
│   ├── hooks.py
│   ├── operator_spec.yaml
│   └── shapes.json
│   └── *_result.csv
└── pipeline_status.json
```

## 7. 关键修复历程

| 阶段 | 问题 | 修复 |
|------|------|------|
| SE v1→v2 | 15个问题（NC1HWC0物理shape、bf16 Golden策略等） | 用户审查后修复 |
| SE v2→v2.1 | 6个追加问题（空tensor fast return等） | 用户审查后修复 |
| 设计审查R1→R2 | TSE-inf用例含-inf值域 | TSE修复为(-1,1)数值范围 |
| 代码审查R1→R4 | use32Bit只覆盖2个参数→6个、StrideAddTilingKey enum残留、MDE 5处内部矛盾 | apt.cpp扩展+删除enum+MDE全部同步 |
| TTK v1→v4 | 白盒shape越界、黑盒CSV nan/inf崩溃、ASCEND_OPP_PATH不一致 | CSV修复+路径一致+环境设置顺序 |
| 交付风险修复 | ACLNNTYPE aclnn_exclude→aclnn、缺2个aclnn调用样例、缺op_api | CMakeLists.txt改为aclnn + 补充test_aclnn_stride_add_st.cpp/sim_mini.cpp + 编译自动生成aclnn_stride_add.h/cpp |
| TTK v5重测 | ACLNNTYPE改为aclnn后需用新包全量验证 | v5: 176/176 PASS（黑盒128+网络13+白盒35全量实测，非v4引用） |
| SE v2.0→v2.1 | aclnn接口参数类型错误（aclScalar*→int64_t） | SE §5.6签名和参数说明表修正为与autogen aclnn_stride_add.h一致 |

## 8. 最终结论

stride_add 算子全流程开发已完成，所有交付件完整：

- ✅ SE文档v2.1（11/11章节完整，§5.6 aclnn接口签名与autogen一致）
- ✅ MDE文档（12/13章节完整，§2为切分策略而非数据流）
- ✅ 128黑盒 + 13网络 + 35白盒 + 15aclnn 测试用例
- ✅ 设计审查 R2 PASS
- ✅ 代码审查 R4 PASS（3个信息性备注不影响代码）
- ✅ 编译通过 + .run包生成
- ✅ aclnn接口对外暴露（ACLNNTYPE aclnn，自动生成aclnnStrideAdd.h/cpp）
- ✅ aclnn调用样例（test_aclnn_stride_add_st.cpp + test_aclnn_stride_add_sim_mini.cpp）
- ✅ TTK v5 176/176 全部通过 100%精度（v5新包实测，非v4引用）
- ✅ 资源消耗统计完成

算子代码已就绪，可进行生产级交付。