# stride_add 设计审查报告（第1轮）

**审查结果**: ❌ FAIL（共 2 个问题需修复）

## 问题清单

| # | 维度 | 严重级别 | 问题描述 | 涉及文档 | 参考章节 |
|---|------|----------|----------|----------|----------|
| 1 | TSE测试覆盖合规性 | HIGH | TSE黑盒用例缺少-inf值域，无法覆盖SE要求的+Inf + -Inf → NaN场景（当前inf相关用例x2均为(-1e+38,-1e+38)而非(-inf,-inf)） | 03_stride_add_blackbox_tse.csv | SE文档§3.3.5"组合场景特殊值I/O映射"、§7.2"精度对齐要求" |
| 2 | TSE测试覆盖合规性 | HIGH | Golden脚本文件缺失，outputs/stride_add/test_case/目录下无Golden脚本(.py)，无法执行Golden对比验证 | 03_stride_add_blackbox_tse.csv（配套交付件） | op_tse_skill Part1"Golden脚本生成"、SE文档§6"Golden计算" |

## PASS 项

| 维度 | 结果 |
|------|------|
| 原型规格一致性 | PASS |
| MDE设计规范合规性 | PASS |

### 原型规格一致性（PASS）详细检查结果

| 检查项 | 结果 | 说明 |
|--------|------|------|
| Input/Output名称/顺序/ParamType | PASS | x1/x2/y均为REQUIRED，与SE REG_OP一致 |
| DataType集合 | PASS | {DT_FLOAT, DT_FLOAT16, DT_BF16}与SE一致 |
| kernel入口参数顺序 | PASS | x1→x2→y顺序与SE INPUT顺序一致 |
| Shape推导规则 | PASS | Infershape dim[1]=c1_len(C1块数)，不是c1_len×C0 |
| Dtype推导规则 | PASS | y.dtype=x1.dtype |
| 数据类型支持范围 | PASS | fp16/fp32/bf16全覆盖 |
| TilingKey枚举 | PASS | 单模式+DTYPE_宏，不枚举dtype |
| TilingData包含ATTR参数 | PASS | x1C1Offset/x2C1Offset/c1Len与SE ATTR一致 |
| c1_len≥1约束 | PASS | Tiling和Infershape双重校验 |
| offset≥0约束 | PASS | x1_c1_offset/x2_c1_offset显式校验≥0 |
| 空tensor处理 | PASS | needCoreNum=1, perCoreElements=0, fast return |
| aclnn参数顺序 | PASS | inputs→attrs→output→workspace/executor |
| NC1HWC0物理shape语义 | PASS | MDE全局使用dim[1]=c1_len(C1块数)，与SE v2.0修复点一致 |

### MDE设计规范合规性（PASS）详细检查结果

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 模板10章节完整性 | PASS | 10个章节全部覆盖 |
| 线程数constexpr常量 | PASS | THREAD_NUM=1024 constexpr，LAUNCH_BOUND与dim3使用同一常量 |
| TilingData不含线程数 | PASS | 明确注释禁止添加threadNum等参数 |
| Dim3不使用tilingData变量 | PASS | dim3(THREAD_NUM)使用constexpr常量 |
| VF函数无数组/结构体指针 | PASS | 所有参数为标量或GM指针 |
| VF函数参数≤28×32bit | PASS | 28 words，在限制内 |
| 单核最少元素≥1024对齐32 | PASS | minPerCoreElements=1024，1024%32=0 |
| UB/DCache约束 | PASS | 不使用UB缓冲，DCache保持默认≥32KB |
| BF16类型提升策略 | PASS | bf16→fp32→add→bf16，与SE"类型提升而非累加器"一致 |
| 分核策略 | PASS | 按total elements/block粒度切分，不按N维分核 |
| 算法逻辑与SE数学公式一致 | PASS | 三级坐标分解+地址计算与SE元素级语义一致 |
| 精度对齐方案 | PASS | 容差fp32 1e-5/1e-6, fp16 1e-3/1e-3, bf16 1e-2/1e-2 |

### TSE测试覆盖合规性（FAIL）详细检查结果

| 检查项 | 结果 | 说明 |
|--------|------|------|
| dtype覆盖 | PASS | fp16/fp32/bf16全覆盖，共123个用例 |
| dtype组合一致性 | PASS | 所有用例x1/x2 dtype一致 |
| shape覆盖 | PASS | 小/中/大/最小/空tensor/不均匀/x1/x2 C1不同均覆盖 |
| 值域覆盖-正常值 | PASS | (-1.0, 1.0)正常值域覆盖 |
| 值域覆盖-极大值 | PASS | fp16边界65504, fp32边界3.4e+38, bf16边界3.39e+38 |
| 值域覆盖-nan | PASS | fp16/fp32/bf16均有nan用例(bb_100/106/113等) |
| 值域覆盖-inf | PASS | fp16/fp32/bf16均有inf用例(bb_102/108/115等) |
| 值域覆盖-+Inf+-Inf→NaN | ❌ FAIL | 无-inf值域，无法验证+Inf+-Inf→NaN |
| 属性覆盖 | PASS | offset=0/非0/c1_len=1/全取/尾部等多种组合 |
| 空tensor用例 | PASS | N=0(bb_119), H=0(bb_120), W=0(bb_121), NHW全0(bb_122) |
| 精度容差 | PASS | fp32 1e-5/1e-6, fp16 1e-3/1e-3, bf16 1e-2/1e-2 |
| Golden脚本存在 | ❌ FAIL | 无Golden脚本文件 |
| 用例数量 | PASS | 123个，中等复杂度算子合理范围 |
| output_shapes dim[1]语义 | PASS | 所有用例输出dim[1]=c1_len(C1块数)，与SE一致 |

审查时间: 2026-06-09 08:00:20