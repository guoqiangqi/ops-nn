# M01～M05接口整改与验证

> 本页记录7057d588d的M01～M05历史验收；M06现已接续实施，当前范围/名称以[M06报告](m06_validation.md)为准。


基线：`dbb58307b96dadd6d975571d1eb2cecff0677e41`。本轮只实施前五项；[逐项实施清单](review/M01_M05_implementation_checklist.md)逐项给出意图、文件、边界和验收。

## 实际交付行为

|项目|结果|
|---|---|
|M01|有规定的实际长度输入时，max的INT64数值完全忽略；缺实际长度仍拒绝，不新增max-only回退|
|M02|cuQ条件可选。前缀模式用cu寻址；固定模式两侧seqUsed必传，B取seqUsedQ.shape，Sq=T/B，qBase=b×Sq，不能用cumsum(seqUsedQ)|
|M03|全链路改成整数maskType/mask_type，默认且仅支持1；不保留旧具名参数别名|
|M04|ACLNN、Torch评审、Excel与接入文档同步，表格模板及产品表保留|
|M05|独立内部实现说明：三张计算图、六部分附录、实际IR；不与公开API模板混合|

固定模式兼容cuKV时仅检查描述符，内容忽略。G按有效Q逐请求求和；B=0要求T=G=0。causal、padding、bit31及三个INT32输出格式不变；没有新增Device→Host长度回读。

**M06未实施。** 保留Y4/8/16/128、W8/16/32、排序/无序及尾部0/1能力、blockY默认8和numQUnionGroups名称。新清单M04/M05中的默认Y128、G更名及收口规格依赖M06，本轮未提前改入文档。现有200项ATK只迁移mask_type=1；几何、seed和其他属性逐项与基线一致。

## 构建与正确性

|检查|A2|A5|
|---|---|---|
|隔离普通包、Torch扩展及SAN包构建|通过|通过|
|CPU独立集合参考及手工边界|共同43通过，1历史快照检查跳过|同左，非重复计数|
|新包Meta/Fake（含旧关键字拒绝）|52通过|52通过|
|直接ACLNN负向调用，返回码及参数消息|59通过|59通过|
|设备完整输出|24项＋公共入口通过|24项＋公共入口通过|
|确定性|24项各50次，三个完整输出相同|同左|
|memcheck|覆盖key 0/8/108/1/2，无错误|覆盖key 0/16/32/1/2，无错误|
|ATK真实注册generator→executor冒烟|1项精度通过|1项精度通过|
|128请求metadata窗口边界|B129，固定/前缀均与手工全输出一致；init/sync各两次启动无错误|本轮未新增同类init/sync验收|
|文档C++示例|前缀＋固定模式在A5 SDK执行语法编译通过|共用签名检查|

设备24项覆盖各key的前缀/固定等价、固定模式忽略cuKV内容、多请求padding与空请求、五组max数值及B0/B2空T。memcheck每端23次kernel启动包含公共入口；G=0两项不启动kernel，不能把24项都计作sanitizer启动。精度比较均为三个完整INT32输出逐位一致，包含padding。两套CPU集合算法独立于kernel，新增小用例还直接断言手工idx/count/mask，避免只依赖参考间互比。

ATK冒烟确认了YAML、注册generator和executor在新接口下可运行，**未重跑本期新的200项ATK**。此前200项结果属于旧ABI，不能计入本轮。Host新增gtest断言随源码交付，未单独启动整仓UT构建；实际ACLNN和两端设备调用已使用新Host。

## 性能回归

这次比较的是旧融合算子与新接口融合算子，**不是重新比较NPU小算子拼接或下游attention整网**。两项均为合成Y128/W8、有序mode0、H1/B2等容量槽位，输入各行count=K：

|case|T/K|每请求有效KV|每请求有效Q|G/Lmax/U|
|---|---|---|---|---|
|0|16384/16|16384|8190、8191|2048/128/128|
|1|2048/129|262144|1022、1023|256/2048/1032|

固定seed为20261111/20261112，先核对跨版本、跨设备的输入SHA及三个完整输出SHA。旧版使用等价前缀调用；新版分别测前缀和无cuQ固定槽位，H2D及数据构造不计时。三个版本独立进程预加载后交替计时，每版warmup5、repeat50、3组，正反两个完整窗口。下表是每窗三组NPU事件计时的中位数，单位µs；百分比负数表示耗时降低。

|设备|case|窗口|旧前缀|新前缀|新固定|新前缀/旧版变化|固定/新前缀变化|
|---|---|---|---:|---:|---:|---:|---:|
|A2|0|正向|512.171|511.326|510.442|-0.16%|-0.17%|
|A2|0|反向|513.106|513.019|511.214|-0.02%|-0.35%|
|A2|1|正向|283.838|280.556|279.104|-1.16%|-0.52%|
|A2|1|反向|283.658|281.622|278.392|-0.72%|-1.15%|
|A5|0|正向|92.358|89.084|89.619|-3.54%|+0.60%|
|A5|0|反向|92.901|89.002|89.041|-4.20%|+0.04%|
|A5|1|正向|410.240|410.000|409.926|-0.06%|-0.02%|
|A5|1|反向|410.326|410.104|409.742|-0.05%|-0.09%|

两项两个方向均未出现超过5%的新增回退。数值仅覆盖这两个代表规格，不宣称全规格加速；本轮未改变算法偏好、UB预算、tilingkey、同步策略或前一提交的A5大输出writer修复。固定模式的轻微波动不作为新优化收益。

首次A5在223的计时被外部进程插入，整窗作废；有效A5数据来自228卡7。A2来自166卡5。原始事件样本、SHA及各测量前后设备占用记录随结果保留。早期DFX缺设备context和ATK可见卡映射错误属于测试启动问题，已修复后完整重跑，不计作精度通过，也不从已完成测试中挑选样本。

## 证据与复现身份

提交内的[结果目录](../tests/results/m01_m05_20261111/)保存两端24项输入/输出身份、50次确定性记录、内存记录、12条性能记录及占用检查、源码SHA与静态审计；[SHA256清单](../tests/results/m01_m05_20261111/SHA256SUMS.json)可核对文件。

- A2隔离根：`/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102/results/full_validation_20261105/qwen_contract_20261109/contract_m01_m05_20261111`；CANN 9.2.0，aarch64。
- A5普通/SAN验证根：`/home/bartonfang/union_sparse_meta_a2_optimization_regression_20261102/full_validation_20261105/qwen_contract_20261109/contract_m01_m05_20261111`；CANN 9.2.0-beta.2，x86_64。
- A5有效性能根：`/home/bartonfang/union_sparse_meta_qwen_20261109_228/contract_m01_m05_20261111`；使用同一候选运行包。
- 隔离根保留build_contract.sh、build_contract_san.sh、run_contract.sh、check_contract_device.py与bench_contract.py及完整日志。A2旧包为operator_review_20261110/candidate，A5旧包为a5_slow_fix_20261111/exit_sync_v6，避免错用早期writer。

两端已构建核心源码SHA一致；最终公开头文件仅移动了契约注释，去注释后的声明与构建输入一致。后续仅更新测试元数据和交付文档，未修改设备执行代码。原始日志另存于本地本轮outputs的a2/a5 evidence.tgz；失效尝试留在隔离根，不混入有效性能JSON。

## 评审交付与限制

[ACLNN文档](aclnnUnionSparseGen.md)、[Torch评审](torchapi_union_sparse_gen.md)、[接口表Excel](review/UnionSparseGen_算子接口评审表.xlsx)、[ACLNN内部说明](review/aclnnUnionSparseGen_implementation_internal.md)。Excel仅改九个目标单元格；原11列表头、顺序、合并、行列尺寸及styles.xml保持，已渲染核对。I14从bool默认值改整数1是接口要求。

整数maskType属于ABI变更，普通包、插桩包、Torch及ACLNN调用方必须同步重编译。低层仍由调用方提供正确G/Lmax并保证Device长度内容契约；Host不读取全部Device内容。本轮没有新增A3实机、TorchAir或下游GBSA端到端结论。内部说明用于PR评审，正式合入/对外发布前按仓库规范清理。
