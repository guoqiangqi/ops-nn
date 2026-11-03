# QSFA白盒100条功能用例

本QSFA测试目录的默认集合已替换为100条正常业务精度用例（不指全仓其它算子的用例），旧用例集合和旧CLI不再保留在测试目录。`pytest --collect-only`应只收集100条。第100条同时执行eager和ACLGraph捕获/3次回放，图测试包含在这100条基础用例之内。

## 运行

40021容器内可直接运行`bash test/kv_quant_sparse_flash_attention/run_whitebox100.sh`；从宿主机执行下列单条命令即可配置环境、排队获取设备并运行全部100条（含第100条ACLGraph）：

```sh
docker exec zwh_dsl bash /home/z00957671/qsfa_dsl_perf/cannbot-dsl_8/test/kv_quant_sparse_flash_attention/run_whitebox100.sh
```

在仓根目录、已配置CANN和`torch_npu`的环境也可以执行：

```sh
python -m pytest test/kv_quant_sparse_flash_attention --collect-only -q
python -m pytest test/kv_quant_sparse_flash_attention -q
python test/kv_quant_sparse_flash_attention/test_qsfa.py --output /tmp/qsfa_whitebox100.json
python test/kv_quant_sparse_flash_attention/test_qsfa.py --list --output /tmp/qsfa_whitebox100_manifest.json
python test/kv_quant_sparse_flash_attention/test_qsfa.py --aclgraph --output /tmp/qsfa_requested_graph.json
```

`--aclgraph`只选择第100条。小范围验证可指定`--case 1,9,17,100`；`--case`使用从1开始的编号。默认使用实际设备Cube核数生成分核边界，40021为28核，32核时也保持100条。

## 白盒覆盖

|编号|数量|真实分支与边界|
|---|---:|---|
|001–024|24|N64/96/128 × TND/BSND × BF16/FP16 Q × FP8/INT8 KV；mask0/3、None/zero/finite sinks、LSE开关交叉|
|025–042|18|每个N的K=1/127/128/129/640/2048；有效前缀0/1/K-1/K，整tile和尾tile；连续索引触发配对DMA条件，尾部重复地址触发单行路径条件|
|043–060|18|每个N的page=1/48/64/128/256/1024，随机物理页表、页尾；page128的stride0额外32B，非656整数倍，自动走标量地址|
|061–077|17|自动路由128行local与129行pipe；强制off/local/pipe；pipe长query范围复用；K2049自动回退off|
|078–089|12|TND原始累计结束值、空batch、mask前导无效行；BSND独立actualQ及无效存储行刷零；BSND省略actualQ；全空KV|
|090–095|6|每N在逻辑Cube组数C及C+1行处的ceil分核边界；N64单Cube、N96/N128相邻双Cube|
|096–099|4|B199/200、K2048触发256MiB的选中KV形状上界两侧，TND/BSND、每batch一个Q与最长Q=2的cache门控|
|100|1|B1、S1=8、S2=102912、K2048、page128、N96、mask3、finite sinks、LSE关闭；eager与ACLGraph捕获/3次回放|

case100必须满足8行有效K均为2048，总有效K=16384；每次检查全部393216个输出元素。捕获前预编译及预热，保留相同输入张量，3次回放都检查输入/输出地址稳定且分别与golden比较。

cache四条有效索引前缀均为1，其余为-1。它们验证的是源码的`min(rows*K, physical_rows)*656`形状上界门控，不代表实际读取256MiB数据。cache策略字段为依据已核对源码和真实输入形状的静态推断，不冒称直接观测到了DMA寄存器。单query命中大上界、超过39bit DMA stride的保护条件只做源码分析，未在100条中制造超常规内存压力。

## 精度原则

`qsfa_generalization_support.py`中的packing和独立online golden从正式代码保留，golden函数AST不变。公开入口的None sinks仍与零sinks语义对齐。比较直接调用`asc_source/result_compare_method.py`的原始`check_result`，完整保留got dtype，不修改阈值。BF16容差为rtol=0.0078125、atol=0.0001；FP16/FP32统计为rtol=0.005、atol=0.000025；通过比例阈值99.5%，并保留ASC原最大相对误差判定。

100条用例只保留正式版`reference_generalization_online`这一份golden。case100的eager及每次图回放均与同一份golden比较，使用ASC原始`check_result`判定。LSE关闭时严格要求两个统计输出为空；开启时检查FP32类型、形状、无效行maximum=-inf、total=0；所有无效Q/KV输出严格为零。

这100条不包含非法参数负例，也不宣称支持FD、其它N值、其它KV layout或量化模式、非默认pre_tokens/next_tokens、HIFLOAT8等当前主算子不支持的能力。

## 副本变化

主算子只将原metadata模块的`AIC_CORE_MAX_NUM=36`和等价硬件核心数查询内联，去掉对未复制metadata文件的导入依赖。kernel、流水、缓冲区、同步和数值计算保持正式代码原样。没有重新复制metadata调度实现，没有修改正式`cannbot-dsl`。

## 本次验证（2026-11-03）

40021实际28Cube/56Vec，完整100/100已通过正式online golden与ASC原始compare；N64/N96/N128分别33/34/33条。第100条eager与ACLGraph3次回放均通过同一份online golden，每次完整比较393216个输出元素。原100条结果保留于record46；本次单golden整理和格式整改后的复验记录位于`47_dsl8_precommit_commit`。

ASC比较器按原始SHA256固定保存；Ruff仅对该逐字比较器文件排除自动重写，其余pre-commit检查照常执行。其余算子及测试源码均执行Ruff检查与格式化。

格式整改及单golden整理后，代表用例1/9/17/100共4/4通过；第100条eager及ACLGraph的3次回放均通过同一份正式online golden。完整100条基线回归与本轮补测分别记录，pre-commit的全部适用检查通过。
