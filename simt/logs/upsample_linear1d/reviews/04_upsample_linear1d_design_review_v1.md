# upsample_linear1d 设计审查报告（第1轮）

**审查结果**: ❌ FAIL（共 4 个问题需修复）

## 问题清单

| # | 维度 | 严重级别 | 问题描述 | 涉及文档 | 参考章节 |
|---|------|----------|----------|----------|----------|
| 1 | 原型规格一致性 | LOW | SE文档内部命名不一致：2.2/2.4/5.6/5.7使用参数名"scales"，但5.2 REG_OP定义使用ATTR名"scale" | 01_upsample_linear1d_se.md | SE文档第2.4节"算子属性"与第5.2节"REG_OP定义" |
| 2 | 原型规格一致性 | LOW | SE文档精度要求内部不一致：7.1要求"PyTorch CPU最大相对误差<1e-3"，7.2要求"float32最大相对误差<1e-6" | 01_upsample_linear1d_se.md | SE文档第7.1节"度标准"与第7.2节"精度对齐要求" |
| 3 | MDE设计规范合规性 | MEDIUM | MDE infershape仅直接使用outputSize ATTR值推导输出shape，缺少scales>0时重新计算outputSize=floor(L*scales)的逻辑分支 | 02_upsample_linear1d_mde.md | SE文档第1.2节"计算逻辑说明"与第5.4节"输出Shape推导规则" |
| 4 | TSE测试覆盖合规性 | MEDIUM | fp32用例精度容差rtol=1e-4，与SE要求（float32最大相对误差<1e-6）不一致，容差过于宽松 | 03_upsample_linear1d_blackbox_tse.csv | SE文档第7.2节"精度对齐要求"与op_tse_skill Part1"精度容差设置" |

## PASS 项

| 维度 | 检查项 | 结果 |
|------|--------|------|
| 原型规格一致性 | Input/Output名称/顺序/ParamType与SE REG_OP一致 | PASS |
| 原型规格一致性 | DataType支持范围（float16/float32/bfloat16）与SE一致 | PASS |
| 原型规格一致性 | kernel入口参数顺序与SE INPUT顺序一致 | PASS |
| 原型规格一致性 | Shape推导规则与SE一致（y=[N,C,outputSize[0]]） | PASS |
| 原型规格一致性 | Dtype推导规则与SE一致（y.dtype=x.dtype） | PASS |
| 原型规格一致性 | TilingKey未枚举dtype，使用DTYPE_宏自动实例化 | PASS |
| 原型规格一致性 | TilingData包含ATTR衍生参数（outputLength/rwidth/srcOffset） | PASS |
| MDE设计规范合规性 | 模板10章节结构完整 | PASS |
| MDE设计规范合规性 | 线程数声明为constexpr常量 | PASS |
| MDE设计规范合规性 | LAUNCH_BOUND与dim3使用同一constexpr常量 | PASS |
| MDE设计规范合规性 | TilingData不含线程数参数 | PASS |
| MDE设计规范合规性 | VF参数不含数组/结构体指针 | PASS |
| MDE设计规范合规性 | VF参数14 slots < 28×32bit上限 | PASS |
| MDE设计规范合规性 | 单核最少处理元素≥1024且对齐32 | PASS |
| MDE设计规范合规性 | UB不使用，DCache≥32KB约束满足 | PASS |
| MDE设计规范合规性 | 无多核数据交换需求，无需workspace/SyncAll | PASS |
| MDE设计规范合规性 | 算法逻辑与SE数学公式等价（srcOffset预计算消除分支） | PASS |
| MDE设计规范合规性 | 精度对齐方案与SE一致（float32中间精度，half/bf16提升后截断） | PASS |
| TSE测试覆盖合规性 | dtype覆盖：float32/float16/bfloat16全覆盖 | PASS |
| TSE测试覆盖合规性 | dtype组合：输出dtype与输入dtype一致 | PASS |
| TSE测试覆盖合规性 | shape覆盖：小/中/大/最小/同尺寸/多核/质数/下采样 | PASS |
| TSE测试覆盖合规性 | 值域覆盖：正常值/极大值/inf/nan/边界值/零值 | PASS |
| TSE测试覆盖合规性 | 属性覆盖：alignCorners True/False，scales多取值 | PASS |
| TSE测试覆盖合规性 | ATTR名"scale"/"output_size"/"align_corners"与REG_OP一致 | PASS |
| TSE测试覆盖合规性 | 用例数量100，在合理范围 | PASS |
| TSE测试覆盖合规性 | Golden脚本存在且使用PyTorch interpolate | PASS |
| TSE测试覆盖合规性 | Golden计算逻辑与SE算法描述一致 | PASS |
| TSE测试覆盖合规性 | fp16/bf16精度容差与SE要求一致 | PASS |

审查时间: 2026-06-08 22:30:00