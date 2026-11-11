# UnionSparseGen 本期ATK交付

固定交付X1/Y128/W8/mask1/layout4/sorted=true/residual0，默认Y128；G名为totalq_union_num。
其他属性组合拒绝。旧全量Y/W、无序和补尾结果仅是历史背景，不计入本轮200项通过数。
精度采用equal：三个完整INT32输出逐位一致，包含idx=-1、mask=0 padding，不用浮点容差。

## 交付文件

|文件|用途|
|---|---|
|union_sparse_gen.yaml|本期输入和属性schema，注册generator_union_sparse_gen|
|gen_atk_union_sparse_gen.py|稳定200项的唯一配置源；case_id范围[0,200)，不隐式扩展全量属性|
|atk_union_sparse_gen.json / _perf.json|同一200项精度/性能配置|
|atk_union_sparse_gen_specs.json|七类shape、实际长度、存储模式和seed清单|
|atk_union_sparse_gen_mss_a2.json / _mss_a5.json|每个本期可达key一个代表例，均两项|
|rejected_specs.json|10组拒绝属性，CPU/Fake/ACLNN专项另验，不计入200正例|
|union_sparse_gen_data.py|输入构造和G/Lmax/U推导；实际非降序前缀、count在[0,K]、padding=-1|
|executor_union_sparse_gen.py|ATK CPU集合参考、正式融合DUT及NPU小算子角色；case_id稳定绑定|
|npu_small_ops.py|完整NPU排序压紧和有界dense occupancy两方案；不调用Union或CPU参考|
|scripts/run_atk.sh|gen/accuracy/determinism/memory/performance入口|
|scripts/benchmark_union_sparse_gen.py|warmup5/repeat50/3组、正反窗、完整输出与SHA、占用检查|
|test_case_design_report.md|七类覆盖及内存/性能口径|

CPU独立参考位于../golden.py。ATK可重排报告行号，executor以case_id属性选择固定配置，并检查实际shape/属性，
不能用报告行号代替矩阵编号。generator、executor、数据构造沿用原交付体系，没有第二套同名执行框架。

## 200项组成

|类别|数量|矩阵ID|
|---|---:|---|
|单请求基础|40|0–39|
|多请求前缀|32|40–71|
|固定槽位及等价前缀|32|72–103，16组严格成对|
|K/count边界|48|104–151|
|重叠与重复ID|16|152–167|
|空请求/partial group|16|168–183|
|资源/长逻辑域|16|184–199|

不通过改变被忽略的max凑数。K覆盖1～1024，count覆盖0及16/32/128/129/256/512附近。
mode0仍可选择不完整KV末块，causal后全零块仍保留。固定槽位padding不参与，cu存储位置与seqUsed有效长度分开。

## 构建、运行

先按[构建指南](../../docs/model_integration_and_build.md)加载匹配设备的CANN、torch/torch_npu、ATK与新OPP/Torch包，
设置USM_EXPECTED_VENDOR、ASCEND_CUSTOM_OPP_PATH、LD_LIBRARY_PATH、PYTHONPATH与独立TORCH_EXTENSIONS_DIR。
普通与SAN包不可混装。无需FLA的框架或ABI。

```bash
# 参数2为健康空闲物理卡号；以下5仅为示例。
cd index/union_sparse_gen/tests/atk
bash scripts/run_atk.sh a2 5 gen
bash scripts/run_atk.sh a2 5 accuracy
bash scripts/run_atk.sh a2 5 determinism
# 同源码SAN包：
bash scripts/run_atk.sh a2 5 memory
# 正常包、稳定空卡：
export USM_DEVICE=5
bash scripts/run_atk.sh a2 5 performance
```

A5改为a5。gen按YAML注册机制生成200项，冻结交付JSON也可用
`python gen_atk_union_sparse_gen.py --output-dir /tmp/usg_cases`独立再生并核对。
退出码0不能单独证明通过，脚本检查ATK总数/精度及实际sanitizer kernel条目；完整身份与结果见[本轮报告](../../docs/m06_validation.md)。

## 每key确定性与内存

A2：case72固定槽位命中OrderedMerge/key0，case1前缀命中OrderedVector256/key8。
A5：case72命中WarpMerge/key0，case125命中PackedMembership/key1。
A5有序输入也可在工作组不足且输出较大时走保留的cooperative Packed路径，不能只凭sorted=true推断key0。
本期A2的108及membership keys、A5的W16/W32及Radix key不可达，不为命中它们开放范围。
确定性默认50次，三个完整输出逐次比对；memcheck以同源码SAN包运行，覆盖前缀与空cuQ定位。

## 性能对照边界

正式融合与小算子使用相同NPU输入。过滤、实际长度定位、去重、并集、membership及causal mask都由NPU小算子完成，
不调用Union，不在计时内执行.cpu()/item()/CPU参考。固定槽位的请求起点也在NPU表达式中计算。
数据生成、H2D、常量表与CPU正确性参考不计时；所有基于实际长度的运行逻辑、中间/输出分配和调度均计时。

排序压紧与有界dense occupancy均先比对三个输出。dense超过16MiB时跳过该方案；不执行无关大内存压力。
A2编码键仅在精确FP32整数范围内排序，A5使用原生int32排序；范围超限拒绝近似。
按两窗合并样本的中位数选更快的完整小算子链路，不逐窗挑方案或挑快样本；保留两方案所有原始组。

每窗warmup5/repeat50/3组，先融合→小算子，再反向。保存NPU事件与wall time，事件区间包括Host发射间隙，
不能称作纯kernel时间。每窗前后检查物理卡PID；发现外部进程立即保留无效窗口并退出，换健康空卡确认。
输入是合成数据，不是模型dump，不等于attention端到端或整网性能。

历史完整范围的[ATK报告](validation_report.md)与[A5修复](a5_y128_fix_report.md)仅供追溯；当前以M06报告为准。
