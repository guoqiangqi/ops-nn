# changwei 算子交付件

每个算子一个独立目录，交付件固定五类：

```
<OpName>/
├── 01_requirement.md       # 算子需求:功能/输入输出/dtype/shape/attr/约束(对齐A2支持范围)
├── 02_design.md            # arch35 实现设计:范式选型(regbase/SIMT)、tiling切分、调度、量化/归约细节、参照模板
├── 03_spec.yaml            # 算子 spec 定义
├── 04_golden/              # golden 标杆(用竞品/参考接口生成,非纯公式)
└── 05_test_result/
    ├── generalization/     # 功能+泛化验证结果 xlsx
    ├── precision/          # 新精度验证结果 xlsx
    └── performance/        # 性能摸底结果 xlsx
```

## 01_requirement.md 固定格式(六节骨架,所有算子统一)

模板:`changwei-op-dev/templates/01_requirement.template.md`(随 skill 分发)。文件名固定 `01_requirement.md`。

1. **功能概述** — 一段话:做什么/输入输出/核心模式
2. **算法描述** — 精确语义:计算·遍历·排布、属性对语义影响、infershape 结论
3. **A2 支持范围清单** — 客观事实基线(canndev 源码核实):原型表 / shape·dtype 约束 / 通路逐条 / 产品
4. **A5 支持范围清单** — 纯"支持面",对齐 A2 用对齐表逐行标"相对A2";🆕 新增单列重点写。**实现细节(arch35/regbase/tiling/kernel)不进本节,归 02**
5. **目标架构** — Ascend950 / DAV_3510 / arch35 / regbase(或 SIMT)
6. **附属说明** — 标题通用,每条用【A2】/【A5】前缀声明适用对象(A2 不自洽处、workspace、待确认项)

关键约定:①"新增"节只写 A2 完全没有的能力,非新增不进;② arch35 等是**实现细节**非支持范围;③ §6 各条必须标【A2】/【A5】。

## 02_design.md 固定格式(九节骨架,所有算子统一)

模板:`changwei-op-dev/templates/02_design.template.md`(随 skill 分发)。文件名固定 `02_design.md`。权威定义:`changwei-op-dev/references/handover-deliverables.md §3`。

1. 范式与模板选型 2. 算法到 arch35 的映射 3. 调度结构与 TilingKey 4. Tiling 设计
5. Kernel 实现要点/改造点 6. 支持范围(对齐A2,含 **6.x DFX/边界与异常输入支持声明**)
7. 交付物(arch35) 8. 风险与已解决 9. 测试与精度验证建议

关键约定:① §6 只写"支持面+行为契约",实现细节归 §2-5;② §6.x DFX 声明确定性/空tensor/inf-nan/非连续(与自验证报告列对应);③ §2 不规则/压缩类算子必须详写算法→硬件映射。

算子清单(10 个)：
- A 类(ops-nn 已有 A2,补 arch35 regbase)：GemmaRmsNorm(已完成,仅验证)、GroupNormSiluQuant、MSELossV2、MultiAddRmsNormDynamicQuant、MultilabelMarginLoss
- B 类(仅 canndev TBE 参考,新写)：InstanceNormGrad、INTrainingUpdateGrad、L2NormalizeGrad、NonZeroWithValue、PoissonNllLoss

约束:纯 A5(arch35/Ascend950),regbase 或 SIMT 实现,禁止照抄 A2。
