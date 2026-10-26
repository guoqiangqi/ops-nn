# SP/SM 历史 issue 复核（2026-10-25）

本次以当前交付策略和最新交付包为准。原始 issue、附件、guide CSV、日志和失败证据保留；未修改远端 issue 状态。

## 结论与未闭环项

| 问题 | 当前结论 | 证据和处理 |
| --- | --- | --- |
| [SP #111](https://gitcode.com/wangyueting/changwei_liuyi/issues/111) | 已闭环：007原始比较通过；006用户批准1 ULP专项验收通过 | 原始附件2条在最新包重跑。006原始TTK FAIL，RMSE比值7.840949601801027。6个输出全部有限，相对最终舍入到FP32的cpu-golden最大1 ULP；相对gpu-三方5个元素相同、1个相差1 ULP。2026-10-26用户批准按1 ULP专项验收通过归档；未改golden、阈值或原始TTK FAIL。 |
| [SP #138](https://gitcode.com/wangyueting/changwei_liuyi/issues/138) | 旧CANN广播InferShape问题本环境已解决 | 附件13条原始用例，当前CANN 9.3.0（20261021）＋最终交付包：静态13/13 PASS，动态13/13 PASS；沿用原始dyn_input_shapes，含-1/-2。不是仅靠修改预期关闭。 |
| [SP #124](https://gitcode.com/wangyueting/changwei_liuyi/issues/124) | 参数绑定缺口已修复；原始2条按当前API规格拒绝 | 适配器显式接收ACLNN张量参数self，并使用不同的Python实例接收者名称，支持self_t/features等别名。实际TTK bind_params可复现旧IndexError，修复后12/12绑定检查通过；单元测试覆盖3种dtype及别名/位置调用；修复后上板正控PASS。原始159混合dtype、167包含FP64输入，分别被当前交付API明确拒绝，不按旧版本可执行行为放宽接口。 |
| SM guide/sm_l2_issue_cases.md/.csv | 已完成19条政策复核；旧“19条都要补接口错误码”结论不成立 | 原始表是GEIR，不可套用ACLNN混合dtype策略或强制ACLNN错误码。缩小shape的19条结构诊断：6条不支持输入dtype被EZ3002拒绝，1条缺失必选输入被E13025拒绝；其余12条可经图框架转换执行，已有Cast图证据，关闭比较时记录SKIP，绝不记精度PASS。原始19条大shape未全部重验，不能宣称19条原始用例均通过。 |

2026-10-26用户确认：SP #111的006按1 ULP专项验收通过归档。本次历史issue复核不再有待用户决策项；原始TTK FAIL和逐元素证据继续保留，专项通过不等于TTK原始比较通过。

## #124修复范围

只修改SP gpu-三方适配器的输入绑定，不修改cpu-golden计算、自动升精度、公式、ATen接口、精度阈值、NPU内核或ACLNN实现。AST对比确认仅_TorchSoftplusV2Grad定义变化。operator-artifacts中的golden与代码仓tests/assets/golden.py字节一致。

直接调用成功不代表按框架名字绑定成功：旧适配器可直接调用，但TTK未消费的self不会自动进入剩余参数，因此原实现可能丢失张量。当前服务端的兼容路径下旧正控本身也通过；本次修复同时消除已在实际本地绑定器中复现的结构缺口，未把服务端兼容路径当成接口契约。

## SM旧报告需要纠正的地方

- 003/006/009/012同时包含混合dtype、格式或输出声明差异，不能只归因于NZ；保留“不新增NZ拦截”的策略。
- 011声明complex128输出，却被旧报告称为有效用例，结论矛盾。010声明bool输出，同样不应当作正常精度比较输入。
- 013/014同时改了输出shape和dtype，不能用其错误日志独立证明某一个校验缺失。
- 016—019的shape维度是正数，不能据此新增维度或元素数拦截；017还是约10亿元素，不能靠缩小shape证明其原始容量能力。
- 图框架会推导输出dtype/shape，CSV声明不一定成为算子实际收到的描述。抓取图中已有自动Cast节点；算子本体的同dtype签名与上层图转换后的兼容执行应分开。
- 结构诊断首轮误用了只登记原交付case ID的SM输出dtype元数据，因此新诊断ID产生GOLDEN_FAILURE；这不是算子精度证据。原日志保留，随后关闭参考比较重跑，仅判断图是否执行/拒绝，保持SKIP，不写成PASS。未修改生产golden或TTK。

## 输入范围与可复现性

用户提供的6张SP表合计1769条：GEIR L0 38、L1 693、L2 15；ACLNN L0 69、L1 940、L2 14。已保存逐条清点及原文件SHA256。本次按issue附件和点名用例精确复验，不宣称这1769条都已完成新全量回归。#111附件中的coverage_range_006/007不在这6张表内，因此额外保留附件作为复验输入。

证据根目录：/home/s00947152/LongTail/ops-self-check/board-exec/delivery-audit-20261023-v1/legacy-issue-review-20261025。

- results/sp-111-static.csv、issue-111-006-elements.csv：#111结果及6元素三方数据。
- results/sp-138-static.csv、results/sp-138-dynamic.csv：#138共26次通过。
- issue-124-actual-ttk-binding.json、results/fixed-sp-124-positive-control.csv、results/fixed-sp-124-two-originals.csv：绑定修复及API边界证据。
- sm-19-reviewed-policy.csv、results/no-reference-sm-19-metadata-probes-static.csv、graph-cast-evidence-index.json：SM逐条政策、结构诊断及Cast图索引。
- legacy-six-table-inventory.csv：1769条历史表清点，非执行结果。

## 对正在执行任务和交付包的影响

此次未改两个算子的op_host/op_kernel/op_api/op_graph，既有最终交付包继续有效，不需要因适配器修改重新编译NPU包。1087条全量回归继续使用冻结的参考插件；不在运行中替换。此次修复后的补验另存独立证据，不覆盖冻结回归结果；最终汇总需标明参考版本差异。静态/ST仍使用Cannbot已登记DeepSeek通路，不能仅因检查节点进程结束就宣称审查通过。
