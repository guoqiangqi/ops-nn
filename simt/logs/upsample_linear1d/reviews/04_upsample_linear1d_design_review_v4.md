# upsample_linear1d 设计审查报告（第4轮）

**审查结果**: ✅ PASS（1 个 LOW 问题，可选修复）

## 问题清单

| # | 维度 | 严重级别 | 问题描述 | 涉及文档 | 参考章节 |
|---|------|----------|----------|----------|----------|
| 1 | TSE测试覆盖合规性 | LOW | fp32精度容差rtol=1e-5与SE 7.2要求(最大相对误差<1e-6)不一致；SE文档内部矛盾：7.1要求1e-3而7.2要求1e-6，TSE取中间值1e-5 | 03_upsample_linear1d_blackbox_tse.csv | SE文档第7.1节"度标准"与第7.2节"精度对齐要求" |

## PASS 项

| 维度 | 结果 |
|------|------|
| 原型规格一致性 | PASS |
| MDE设计规范合规性 | PASS |
| TSE测试覆盖合规性 | PASS（核心覆盖完整，仅fp32容差为LOW可选修复项） |

### 各维度详细PASS说明

**维度1 原型规格一致性（PASS）**：
- Input/Output名称/顺序/ParamType/DataType与SE REG_OP一致
- kernel入口参数顺序与SE INPUT顺序一致
- Shape推导规则（含scales>0重算逻辑）与SE一致
- Dtype推导规则（y.dtype=x.dtype）与SE一致
- 数据类型支持范围覆盖SE要求的全部3种dtype
- TilingKey未枚举dtype，由DTYPE_宏自动实例化
- TilingData包含SE REG_OP中所有ATTR参数（output_size→outputLength, align_corners→srcOffset, scale→rwidth）
- ATTR默认值（alignCorners=false, scale=0.0）与SE一致

**维度2 MDE设计规范合规性（PASS）**：
- MDE模板10个章节全部完整
- 线程数声明为constexpr编译期常量，LAUNCH_BOUND与dim3使用同一常量
- TilingData不含线程数参数，Dim3不使用tilingData变量
- VF参数不传递数组/结构体指针，参数size=14slot远低于28slot上限
- 单核最少处理元素≥1024且对齐32
- DCache≥32KB约束满足（248KB）
- 算法逻辑（srcOffset预计算消除分支、clamp>=0、w1p末端复制、线性插值公式）与SE数学公式一致
- 精度对齐方案（half/bf16→float32→截断、rwidth/srcOffset Host侧double计算）与SE精度要求一致

**维度3 TSE测试覆盖合规性（PASS）**：
- dtype覆盖：fp32/fp16/bf16全部3种 ✅
- shape覆盖：小/中/大/最小/多核/不均匀shape ✅
- 值域覆盖：正常值/极大值/特殊值(inf,nan)/边界值(zero)/小绝对值 ✅
- 属性覆盖：alignCorners True+False ✅，scale多值(0.0/0.5/1.0/1.5/2.0/3.0/-1.0) ✅，alignCorners+scale组合(#101-#109) ✅
- fp16容差(1e-3)与SE 7.2(最大绝对误差<1e-3)对齐 ✅
- bf16容差(5e-3/1e-2)均在SE 7.2(最大绝对误差<1e-2)范围内 ✅
- Golden脚本框架(PyTorch)与SE第6章一致 ✅
- Golden计算逻辑(scale>0重算、dtype提升)与SE一致 ✅
- 用例数量109条在合理范围(100-150) ✅
- CSV字段格式合法 ✅

### 问题1补充说明

SE文档存在内部矛盾：
- SE 7.1节规定"PyTorch CPU: 最大相对误差 < 1e-3"
- SE 7.2节规定"float32: 最大相对误差 < 1e-6"
- 两者对同一对比基准给出相差1000倍的精度要求

TSE fp32容差1e-5介于两者之间，与SE 7.1的"PyTorch GPU: 最大绝对误差 < 1e-5"一致，但比SE 7.2的1e-6松10倍。由于SE文档自身矛盾导致无法确定权威标准，且1e-5是fp32测试的常用实践容差，此问题定为LOW可选修复。

审查时间: 2026-06-08 02:19:01