# UnionSparseGen系统测试

当前属性固定block_shape=[1,128]/W8/mask0/1/layout4/sorted=true/residual0，默认block_shape=[1,128]。精度为equal：
三个完整INT32输出及padding逐位一致，不采用浮点容差。支持范围见[ACLNN](../../../docs/aclnnUnionSparseGen.md)。

## 交付与用例

|文件|用途|
|---|---|
|union_sparse_gen.yaml|本期schema及ATK generator注册|
|gen_atk_union_sparse_gen.py|200项唯一配置源，固定seed、shape、实际长度和模式|
|atk_union_sparse_gen.json|冻结200项主清单，精度与性能共用，不重复提交perf副本|
|executor_union_sparse_gen.py|CPU集合标杆、正式NPU DUT及小算子角色|
|union_sparse_gen_data.py|构造非降序有效前缀、正确count与-1 padding；推导G/Lmax/U|
|npu_small_ops.py|全NPU sort/dense等价拼接，不调用Union或回CPU计算|
|scripts/|生成、精度、确定性、内存、完整链路性能及结果检查入口|
|validation_report.md|当前验收摘要、例外及固定历史证据入口|

共享CPU参考位于`../../golden.py`。ATK报告可能重编号，executor以case_id绑定真实输入，不用报告行号取配置。
每key子集、可读spec、拒绝属性JSON和运行结果按需生成到atk_output，不作为源码重复交付。

|族|数量|ID / 重点|
|---|---:|---|
|基础|40|0–39；H/Q/KV/K及部分KV块|
|多请求前缀|32|40–71；cu定位、独立有效长度及跨请求分组边界|
|固定槽位/等价前缀|32|72–103；16组严格成对，padding不参与|
|K/count边界|48|104–151；16/32/128/129/256/512附近，K513/1024|
|重叠/重复|16|152–167；低/高重叠、同行重复|
|空请求/partial group|16|168–183；B0/T0、有效Q0、KV0、小于8行|
|资源/长域|16|184–199；L65536、Q16384/K16及Q2048/K512|

所有正例保持相同支持集合，不通过改变被忽略max凑数。count在[0,K]内，前缀非降序，padding=-1。
residual_block_mode=0仍可显式选择不完整末块，causal全零块仍保留。负向属性另验，不计入200项。

## 运行

先按[构建接入指南](../../../docs/model_integration_and_build.md)加载CANN、torch/torch_npu、ATK及匹配OPP/Torch包，
设置vendor、库路径和独立JIT目录。普通与SAN包不可混装；选择健康空闲物理卡，以下5仅为示例。

```bash
cd index/union_sparse_gen/tests/st/aclnnUnionSparseGen
bash scripts/run_atk.sh a2 5 gen
bash scripts/run_atk.sh a2 5 accuracy
bash scripts/run_atk.sh a2 5 determinism
# 同源码SAN包与对应Torch/JIT环境：
bash scripts/run_atk.sh a2 5 memory
# 切回正常包、稳定空卡：
bash scripts/run_atk.sh a2 5 performance
```

A5改a5；USG_ATK_OUTPUT可指定输出目录。gen同时检查YAML注册生成，其他入口使用相同generator派生运行配置。
独立再生：`python gen_atk_union_sparse_gen.py --output-dir /tmp/usg_cases`；可与提交的200项JSON比较。
脚本检查ATK总数/精度及实际sanitizer kernel条目，不能只凭退出码0判断通过。

确定性默认50次。每可达key一个代表：A2 case72/key0、case1/key8；A5 case72/key0、case125/key1。
A5有序输入也可按既有cooperative规则走Packed。不可达key不为测试而放开范围。
前缀和空cuQ定位均覆盖，三个完整输出重复比较，memcheck使用相同源码插桩包。

## 性能口径

融合与小算子使用同一NPU输入。过滤、实际长度定位、去重、并集、membership及causal mask全部在NPU执行，
不调用Union、不在计时内.cpu()/item()或执行CPU参考。固定槽位起点也在NPU计算。
数据构造、H2D和形状常量准备在计时外；所有实际长度逻辑、中间/输出分配及调度成本计时。

sort与16MiB预算内dense均先比较三个完整输出，按两窗合并样本中位数选择较快的完整方案，
不逐窗挑快样本。A2排序键只在精确FP32整数范围使用，A5采用int32排序，超范围不做近似。
每窗warmup5/repeat50/3组，先融合→小算子再反向，保存事件/wall time、输入/输出SHA及二进制身份。
每窗前后检查物理卡PID，外部进程插入则保留无效窗口退出。合成输入不等于模型dump或attention端到端。

当前冻结200项显式使用mask_type=1，保留旧causal迁移对照；mode0/1及新默认值另由每key目标用例和CPU手工边界验证。block_shape在ATK中使用原生attrs列表，每个元素单独配置，避免将[1,128]误解为整数随机区间。
