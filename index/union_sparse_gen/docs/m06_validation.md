# M06支持范围、接口及ATK交付验证

基线：`7057d588d70d47025afddcc7a0d560b56e5f0e62`。日期2026-11-12。
本轮完成M06及M04/M05依赖项，见[独立逐项清单](review/M06_implementation_checklist.md)。

## 当前交付

正式入口仅支持**X1/Y128/W8/maskType1/layout4/sorted=true/residual0**，默认Y128。
G统一为ACLNN/C++的totalqUnionNum和GE/Torch的totalq_union_num，不保留旧关键字别名，属性序号5及实参位置不变。
G仍为Σceil(effectiveQ/8)，Lmax=max(1,max ceil(effectiveKV/128))，U=min(8K,Lmax)。不按T/8或存储容量分组。

支持集合在公共Python、低层lazy/native/Fake、ACLNN、InferShape及A2/A5 tiling均拦截；不按200个shape建白名单。
cuQ前缀/无cuQ固定槽位、实际长度优先级、max忽略和mask整数契约沿用前五项；不新增Device→Host回读或max-only回退。
内部宽规格算法保留，算法选择门槛、UB预算、writer及同步不改。A2本期可达key0/8；A5可达key0/1。
A5 key1来自保留的有序cooperative选择，不能简单认为有序输入只走WarpMerge。

ACLNN/Torch/Excel、模型接入与编译文档及独立内部实现说明同步。旧Qwen Y4无序隐式尾部不是本期能力，不再给出可直接执行的接入示例。
旧Y4穿刺脚本及宽规格测试由Git历史追溯；当前公共入口pytest复用同一200项矩阵，避免两套用例源。

## 构建、精度与安全

|检查|A2|A5|
|---|---|---|
|独立正常包、Torch与SAN构建|通过|通过|
|CPU shape/容量与参考|200项通过；16组固定/前缀等价；小输出另比标量集合参考|相同清单通过，不重复算新case|
|专项CPU接口测试|23通过，1历史快照检查跳过|相同结果|
|Fake/Meta含不支持属性及旧G关键字拒绝|37通过|37通过|
|直接ACLNN负向返回码/消息|66通过|66通过|
|真实ATK注册generator→executor精度|200/200通过|200/200通过|
|当前目录完整pytest（含公共入口200项）|未额外重复整套|304通过，1历史快照检查跳过|
|每可达key确定性|case72/key0、case1/key8，各50次|case72/key0、case125/key1，各50次|
|每可达key memcheck|2项，各formal＋public，共4次kernel启动，key0/8无错误|同口径，key0/1无错误|
|ACLNN文档及仓内C++示例|共用签名|A5 SDK语法编译通过|

精度均是三个完整INT32输出逐位相同，含idx=-1、mask=0 padding。正向200项固定同一属性集合，七类数量为
40基础、32多请求前缀、32固定槽位/等价前缀、48 K/count边界、16重叠重复、16空请求/partial group、16资源/长域。
不通过改变被忽略max凑数。count合法、有效前缀非降序、padding=-1。W32/bit31不是本期正向测试。

两端200项的输入和三个完整输出SHA全部一致；small_ops的sort及满足16MiB预算的dense输出亦逐位通过。
CPU构造/参考、正式ATK精度、公共入口、确定性、memcheck分别计数，不把一次普通精度通过重复算作sanitizer通过。
memcheck使用同源码插桩包；本轮不重复前五项已做的init/sync，不新增完整UB initcheck结论。

## 与全NPU小算子拼接的性能

小算子不调用Union，过滤、实际长度定位、去重、并集、membership和causal均在NPU执行。
固定槽位起点也是NPU表达式；空输出返回NPU空张量。数据构造/H2D/CPU参考及形状常量准备不计时，
基于真实长度的逻辑、中间与输出分配、全部小算子调度均计时。A2使用精确FP32编码键排序，A5使用int32排序。

每条链路每窗warmup5、repeat50、3组，正反两个完整窗口。sort与有界dense都保留原始样本，
按两窗合并样本中位数选较快的完整拼接方案，不逐窗选快样本。时间为NPU事件覆盖的完整调用区间，包含Host发射间隙；另存wall time。
融合与拼接均使用同一输入SHA，逐窗前后检查物理卡进程。A5首次223窗被外部PID插入，保留作废记录，换228完成整套200项；未混用无效样本。

下表加速比=较快小算子耗时/融合耗时，覆盖所有200项，包含空输出。

|设备|有效case|中位加速比|最小～最大|小算子更快项|
|---|---:|---:|---:|---:|
|A2|200|30.80×|0.24×～38.29×|3|
|A5|200|10.45×|0.57×～35.85×|4|

小算子更快的全部例外（单位µs）：

|设备|ID|规格名|融合|较快拼接|融合额外耗时|
|---|---:|---|---:|---:|---:|
|A2|168|empty_00_y128_w8_k1|64.153|18.807|+241.1%|
|A2|169|empty_01_y128_w8_k2|67.599|16.506|+309.5%|
|A2|170|empty_02_y128_w8_k7|74.857|18.140|+312.7%|
|A5|168|empty_00_y128_w8_k1|24.704|14.795|+67.0%|
|A5|169|empty_01_y128_w8_k2|25.426|14.613|+74.0%|
|A5|170|empty_02_y128_w8_k7|26.002|14.696|+76.9%|
|A5|188|resource_04_y128_w8_k128|421.977|394.789|+6.9%|

168～170为G0空输出：融合入口仍有native/ACLNN参数和执行计划开销，小算子只创建空输出，不能承诺这种情况下融合更快。
A5 case188为H1/Q11/K128/KV8388607，G2/L65536/U1024。静态检查确认它走WarpMerge/key0；
U×Y=131072低于保留的cooperative门槛262144，因此没有转Packed。这是少工作组与较大mask输出的已知成本形态，
尚未profile定量拆分归并/writer耗时，不能把静态判断写成已证实的唯一根因。本轮不借范围整改调整门槛。

## 与整改前融合算子的回归

另以7057正常包对照本次正常包，旧前缀→新前缀→新固定及反向窗口，独立进程、相同输入/完整输出SHA、warmup5/repeat50/3组，
测两个Y128/W8有序mode0守护：T16384/K16/KV16384，以及T2048/K129/KV262144，均B2带padding和独立有效Q。
这是接口整改回归，参考对象与上面的NPU拼接不同。

|设备|守护case|窗口|7057前缀µs|本次前缀µs|变化|
|---|---:|---|---:|---:|---:|
|A2|0|正|511.680|511.944|+0.05%|
|A2|0|反|510.639|513.266|+0.51%|
|A2|1|正|281.472|280.628|-0.30%|
|A2|1|反|280.590|279.338|-0.45%|
|A5|0|正|87.016|87.449|+0.50%|
|A5|0|反|87.269|87.424|+0.18%|
|A5|1|正|409.734|409.906|+0.04%|
|A5|1|反|410.036|409.932|-0.03%|

两个守护未出现超过5%的新增回退，变化范围约±0.52%；不据此宣称全规格相对旧版都更快。
对A5非空慢例188另外复用了同一矩阵输入做旧/新正反窗，变化为-0.07%/-0.11%，
确认该例相对小算子的劣势并非本次收口新引入。原始六条记录另存；没有用换参考对象掩盖小算子更快的事实。

## 身份、结果及复现

[结果目录](../tests/atk/results_m06_20261112/)包含逐case CSV、全部窗口样本和占用记录、输入/输出SHA、正常包二进制SHA、
每key确定性/mem记录、CPU shape/字节审计及源码身份；[文件SHA清单](../tests/atk/results_m06_20261112/SHA256SUMS.json)。
两端构建的core源码与最终本地源码SHA逐项相同；后续仅更新测试/文档、样例及删除benchmark的无用局部赋值，未改变已测设备代码。

- A2隔离根：`/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102/results/full_validation_20261105/qwen_contract_20261109/contract_m06_20261112`，CANN9.2.0、aarch64。
- A5构建/精度/内存根：`/home/bartonfang/union_sparse_meta_a2_optimization_regression_20261102/full_validation_20261105/qwen_contract_20261109/contract_m06_20261112`，CANN9.2.0-beta.2、x86_64。
- A5有效性能/旧新守护根：`/home/bartonfang/union_sparse_meta_qwen_20261109_228/contract_m06_20261112`；复制相同A5正常运行包。
- 原始日志、构建命令、普通/SAN包及失效尝试保留在隔离根，本地本轮outputs另存两端evidence.tgz；不得清理原脏实验harness。

完整复现命令及计时边界见[ATK交付](../tests/atk/README.md)和[模型接入与编译指南](model_integration_and_build.md)。
Excel仅增量改10格，表头11列、顺序、合并、行高/列宽及styles.xml保持，已渲染核对；审计随结果交付。

## 限制及PR交付

输入是合成规格，不是模型dump或整网测试。本轮不新增A3实机、TorchAir、A2/A5下游GBSA/attention联调结论。
scope收口不等于底层全量能力已删除；后续重新开放需独立验收，不能仅放宽一处判断。
Host不读取全部Device长度内容，调用方仍须保证实际长度/count/ID及G/Lmax契约。

本次实现、[逐项清单](review/M06_implementation_checklist.md)、[ACLNN](aclnnUnionSparseGen.md)、[Torch评审](torchapi_union_sparse_gen.md)、
[Excel](review/UnionSparseGen_算子接口评审表.xlsx)和[内部实现说明](review/aclnnUnionSparseGen_implementation_internal.md)随PR !14010源分支提交，
PR描述提供固定提交入口。内部说明仍仅用于评审，正式上库/对外发布前按仓库规范清理。
