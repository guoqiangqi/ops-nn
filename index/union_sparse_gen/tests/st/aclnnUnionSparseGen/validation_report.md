# UnionSparseGen验证摘要

验证基线为`8e50ad40d4ae8baff178316f7e945581be6dd0ee`（当前X1/Y128/W8/mask1/layout4/有序/mode0契约）。
本次目录清理不改变算子代码、支持范围、算法门槛、UB或同步；目录迁移的检查另见PR说明。

目录迁移复核：200项配置再生后与清理前逐项相同，27个实现/接口/构建/样例文件SHA不变，
A5 pytest仍为304通过、1历史快照检查跳过；新路径下YAML注册生成及两个key代表的ATK executor冒烟通过。
这是交付目录检查，未把历史性能结果表述为重新测量。

|检查|A2|A5|
|---|---|---|
|独立正常包、Torch桥接、SAN包|通过|通过|
|ATK注册generator→executor|200/200完整输出逐位通过|200/200完整输出逐位通过|
|Fake / ACLNN负例|37 / 66通过|37 / 66通过|
|当前目录pytest|未重复整套|304通过，1历史快照检查跳过|
|每可达key确定性|case72/key0、case1/key8，各50次|case72/key0、case125/key1，各50次|
|memcheck|两项formal/public，共4次启动，key0/8无错误|同口径，key0/1无错误|

200项输入和三个完整INT32输出SHA跨设备一致，包含idx=-1、mask=0 padding；16组固定槽位/等价前缀通过。
CPU另外检查shape/容量，小输出与独立标量集合参考互比。不支持属性不计入200正例。

性能使用相同NPU输入，对照sort与16MiB预算内dense两种全NPU拼接方案中更快的完整链路。
数据构造/H2D/CPU参考在计时外，实际长度定位、去重、membership、mask及中间/输出分配均计时。
warmup5、repeat50、3组正反窗口，保留全部样本；窗口前后检查设备PID，外部进程插入的A5首窗作废后换机重测。
事件区间包含Host发射间隙，不称作纯kernel时间。

|平台|有效规格|相对较快NPU拼接的中位加速|拼接更快的例外|
|---|---:|---:|---|
|A2|200|30.80×|168/169/170，均G0|
|A5|200|10.45×|168/169/170，均G0；188非空|

空输出只有分配成本，融合仍有接口校验/空执行计划成本。A5 case188为H1/Q11/K128/KV8388607，
G2/L65536/U1024：融合421.98µs，对照394.79µs，约慢6.9%。它走key0，低于保留的cooperative门槛；
尚未profile定量归因。相对整改前融合包另做同输入正反窗为-0.07%/-0.11%，不是接口收口新引入。
两个Y128旧/新守护变化约±0.52%，未出现超过5%的新增回退；不据此承诺全规格加速。

本轮是合成前处理测试，不新增A3实机、TorchAir或下游attention端到端结论。
memcheck不冒充完整UB initcheck；Host不回读全部Device长度内容。

[完整验收与复现身份](https://gitcode.com/bartonfang/ops-nn/blob/8e50ad40d4ae8baff178316f7e945581be6dd0ee/index/union_sparse_gen/docs/m06_validation.md)、
[逐case数据及全部原始窗口](https://gitcode.com/bartonfang/ops-nn/blob/8e50ad40d4ae8baff178316f7e945581be6dd0ee/index/union_sparse_gen/tests/atk/results_m06_20261112/)
保存在固定历史提交，目录清理前另有SHA校验归档。当前源码只保留可复现用例与本摘要，
不重复提交PID、机器绝对路径、阶段清单或历史实验输出。
