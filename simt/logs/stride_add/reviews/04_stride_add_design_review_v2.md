# stride_add 设计审查报告（第2轮）

**审查结果**: ✅ PASS

| 维度 | 结果 |
|------|------|
| 原型规格一致性 | PASS |
| MDE设计规范合规性 | PASS |
| TSE测试覆盖合规性 | PASS |

## R1修复确认

| # | R1问题 | 修复确认 | 说明 |
|---|--------|----------|------|
| 1 | 缺少-inf值域用例 | ✅ 已修复 | bb_123(fp16 +inf+-inf→NaN)、bb_124(fp16 -inf+-inf→-inf)、bb_125(fp32 -inf+-inf→-inf)、bb_126(bf16 +inf+-inf→NaN)、bb_127(bf16 -inf+-inf→-inf) |
| 2 | bb_112 x2值域从-1e+38改为-inf | ✅ 已修复 | bb_112现在为(('inf','inf'),('-inf','-inf')) |
| 3 | Golden ATTR注释"C0 blocks"→"C1 blocks" | ✅ 已修复 | golden.py: "unit: C1 blocks" |
| 4 | Golden ml_dtypes依赖声明 | ✅ 已修复 | golden.py: try/except导入ml_dtypes + uint16位级模拟fallback |

## 维度1：原型规格一致性（PASS）

| 检查项 | 结果 | 说明 |
|--------|------|------|
| Input/Output名称/顺序/ParamType | PASS | x1/x2/y均为REQUIRED，与SE REG_OP一致 |
| DataType集合 | PASS | {DT_FLOAT, DT_FLOAT16, DT_BF16}与SE一致 |
| kernel入口参数顺序 | PASS | x1→x2→y与SE INPUT顺序一致 |
| Shape推导规则 | PASS | Infershape dim[1]=c1_len(C1块数)，不是c1_len×C0 |
| Dtype推导规则 | PASS | y.dtype=x1.dtype |
| 数据类型支持范围 | PASS | fp16/fp32/bf16全覆盖 |
| TilingKey枚举 | PASS | 单模式+DTYPE_宏，不枚举dtype |
| TilingData包含ATTR参数 | PASS | x1C1Offset/x2C1Offset/c1Len与SE REQUIRED_ATTR一致 |
| 广播语义 | PASS | SE不支持广播，MDE未设计广播 |
| 空tensor处理 | PASS | needCoreNum=1, perCoreElements=0, fast return |
| NC1HWC0物理shape语义 | PASS | MDE全局使用dim[1]=c1_len(C1块数)，与SE一致 |

## 维度2：MDE设计规范合规性（PASS）

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 模板10章节完整性 | PASS | 10个章节全部覆盖 |
| 线程数constexpr常量 | PASS | THREAD_NUM=1024 constexpr，LAUNCH_BOUND与dim3使用同一常量 |
| TilingData不含线程数 | PASS | 明确注释禁止添加threadNum等参数 |
| Dim3不使用tilingData变量 | PASS | dim3(THREAD_NUM)使用constexpr |
| VF函数无数组/结构体指针 | PASS | 所有参数为标量或GM指针 |
| VF函数参数≤28×32bit | PASS | 28 words，在限制内 |
| 单核最少元素≥1024且对齐32 | PASS | minPerCoreElements=1024，1024%32=0 |
| UB/DCache约束 | PASS | 不使用UB缓冲，DCache保持默认≥32KB |
| BF16类型提升策略 | PASS | bf16→fp32→add→bf16，与SE §3.3.6一致 |
| 算法逻辑与SE数学公式一致 | PASS | 三级坐标分解+地址计算与SE §1.2元素级语义一致 |
| 精度对齐方案 | PASS | 容差与SE §7.1一致 |

## 维度3：TSE测试覆盖合规性（PASS）

| 检查项 | 结果 | 说明 |
|--------|------|------|
| dtype覆盖 | PASS | fp16/fp32/bf16全覆盖，共128个用例 |
| dtype组合一致性 | PASS | 所有用例x1/x2 dtype一致 |
| shape覆盖 | PASS | 小/中/大/最小/空tensor/不均匀/x1≠x2 C1均覆盖 |
| 值域覆盖-正常值 | PASS | (-1.0, 1.0)全覆盖 |
| 值域覆盖-极大值 | PASS | fp16:65504, fp32:3.4e+38, bf16:3.39e+38 |
| 值域覆盖-nan | PASS | fp16/fp32/bf16均有nan用例 |
| 值域覆盖-inf/+inf | PASS | fp16/fp32/bf16均有inf/-inf用例（R1修复后） |
| +Inf+-Inf→NaN | PASS | 3种dtype全覆盖(bb_112/123/126) |
| -Inf+-Inf→-inf | PASS | 3种dtype全覆盖(bb_124/125/127) |
| +Inf+有限值→+Inf | PASS | fp16/fp32/bf16均有(bb_102/108/115) |
| 属性覆盖 | PASS | offset/c1_len多种组合 |
| 空tensor用例 | PASS | N=0/H=0/W=0/NHW全0 |
| 精度容差 | PASS | 与SE §7.1一致 |
| Golden脚本存在 | PASS | golden/golden.py已存在（R1修复） |
| Golden框架选择 | PASS | numpy(kernel)+torch(aclnn)，与SE PyTorch路径一致 |
| Golden计算逻辑 | PASS | C1切片+逐元素加法，与SE §6一致 |
| Golden BF16处理 | PASS | ml_dtypes+uint16 fallback |
| Golden ATTR单位 | PASS | "C1 blocks"（R1修复） |
| CSV字段合法性 | PASS | 格式/值/属性均合法 |
| output_shapes语义 | PASS | dim[1]=c1_len(C1块数) |
| 用例数量 | PASS | 128例，中等复杂度合理 |

审查时间: 2026-06-09