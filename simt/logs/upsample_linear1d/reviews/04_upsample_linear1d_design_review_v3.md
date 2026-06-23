# upsample_linear1d 设计审查报告（第3轮）

**审查结果**: ❌ FAIL（共 1 个问题需修复）

## 问题清单

| # | 维度 | 严重级别 | 问题描述 | 涉及文档 | 参考章节 |
|---|------|----------|----------|----------|----------|
| 1 | TSE测试覆盖合规性 | MEDIUM | fp16 + alignCorners=True + scale≠1.0 组合用例（#104-#106）的容差设为(0.03,0.03)，远超SE要求的fp16最大绝对误差<1e-3(0.001)，偏差达30倍 | 03_upsample_linear1d_blackbox_tse.csv | SE文档第7.2节精度要求；op_tse_skill Part1"组合测试策略" |

## PASS 项

| 维度 | 结果 |
|------|------|
| 原型规格一致性 | PASS |
| MDE设计规范合规性 | PASS |
| TSE测试覆盖合规性（除容差问题外） | PASS |

## 详细审查说明

### 维度1：原型规格一致性 — PASS

- Input/Output名称(x/y)、ParamType(REQUIRED)、DataType(float32/float16/bfloat16)与SE REG_OP一致
- kernel入口参数顺序(x→y)与SE INPUT顺序一致，ATTR通过TilingData传递
- Shape推导(y=[N,C,outputSize[0]])与SE 5.4节一致
- Dtype推导(y.dtype=x.dtype)与SE 5.5节一致
- 数据类型支持范围(float32/float16/bfloat16)与SE 5.7节一致
- TilingKey仅编码场景模式(COPY/INTERP)，dtype由DTYPE_宏自动实例化，符合op_mde_skill规范
- TilingData包含ATTR参数的预计算结果(rwidth/srcOffset)，默认值与SE一致
- infershape含scales>0重算outputSize逻辑，与SE决策#5/#11一致

### 维度2：MDE设计规范合规性 — PASS

- 模板10个章节全部完整
- 线程数使用constexpr常量(THREAD_NUM_COPY=1024, THREAD_NUM_INTERP=512)，launch_bounds与dim3使用同一常量
- TilingData不含线程数参数，dim3不使用tilingData变量
- VF函数参数不传递数组/结构体指针，参数size=14×32bit < 28×32bit上限
- 单核最少处理元素≥1024且对齐32
- DCache≥32KB约束满足(248KB)
- 算法逻辑(源索引计算、clamp、w1p末端像素复制、线性插值)与SE数学公式一致
- 精度对齐方案(float32统一中间精度)与SE精度要求一致

### 维度3：TSE测试覆盖与合法性 — 除容差问题外PASS

**覆盖完整性**：
- dtype覆盖：3种dtype(float32/float16/bfloat16)全覆盖 ✅
- alignCorners：True/False均大量覆盖 ✅
- scale参数：0.0(默认)/2.0/0.5/1.0/3.0/1.5/-1.0全覆盖 ✅
- alignCorners=True + scale≠1.0组合：R3新增9条用例(#101-#109)覆盖 ✅（R2问题已修复）
- shape覆盖：小/中/大/最小/多核/质数/幂2长度等典型场景 ✅
- 值域覆盖：正常值/极大值/极小值/零值/nan/inf全覆盖 ✅
- 特殊场景：outputSize==1、L==outputSize直接复制、下采样 ✅
- 用例数量：109条，在Unary Normal多ATTR模式的合理范围内

**Golden脚本**：
- 使用PyTorch torch.nn.functional.interpolate作为参考实现 ✅
- 含scales>0重算outputSize逻辑 ✅
- 框架与SE第6章一致 ✅

**唯一问题**：用例#104-#106(fp16 + alignCorners=True + scale=2.0/0.5/3.0)的precision_tolerances设为(0.03, 0.03)，远宽于SE要求的fp16最大绝对误差<1e-3(0.001)。其他fp16用例容差均为(0.001, 0.001)，只有这3条R3新增用例容差异常偏宽。bf16新增用例(#107-#109)容差(0.01, 0.01)处于SE要求<1e-2的边界，风险较低，不标记为问题。

审查时间: 2026-06-08 02:30:00