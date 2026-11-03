# QSFA DSL sample

公开入口为`kv_quant_sparse_flash_attention`，26个参数（7项必填，19项keyword-only），不包含topklen或metadata。kernel使用简单ceil分核，保留原CV流水、buffer复用及同步。N64使用单Cube；N96/N128使用相邻Cube，各处理48/64个真实head，每个Cube搬运完整KV。

|项目|支持范围|
|---|---|
|Q|BF16/FP16；TND `[T,N1,576]`、BSND `[B,S1,N1,576]`|
|N1 / N2|N1=64/96/128；N2=1|
|KV|真实FP8 E4M3FN/INT8；PA_BSND `[pages,page_size,1,656]`；page1..1024，支持仅0轴非连续|
|量化|key/value_quant_mode=2，quant_scale_repo_mode=1，inline FP32 group128，无offset|
|模式|attention_mode=2，sparse_block_size=1，tile_size=128，rope_head_dim=64，mask0/3|
|输出|out跟随Q dtype；开启LSE返回FP32 maximum和total，关闭时二者为空|

每行KV为512B量化nope、128B rope、16B四组FP32 scale。反量化在kernel中完成。TND actualQ传不带首0的累计结束值，例如`[3,8]`；BSND actualQ传各batch独立有效长度，例如`[3,5]`，省略表示完整S1。PA actualKV必须显式传入。None sinks与FP32零sinks语义一致。host不补0、不扫描实际长度值、不裁剪或补齐Q。

local/pipe向量地址预计算要求page64/128/256且物理页紧密排列，K<=2048；自动路由在存储行数<=128时选择local，更多行选择pipe。其它受支持的page/stride0或更大K走off标量地址路径。stride0无需是656的整数倍。编译缓存工厂键包含topk兼容状态、LSE、地址模式、N1、Q dtype、KV dtype及Q layout；shape和mask值按运行时处理。

本`cannbot-dsl_8`副本不含独立metadata实现。原metadata中的硬件查询定义已等价内联，attention不调用metadata调度。正式`cannbot-dsl`未改。

测试已整理为白盒100条，第100条为用户指定N96 decode并默认包含ACLGraph捕获/3次回放。完整白盒矩阵、golden/compare约束和运行命令见`test/kv_quant_sparse_flash_attention/README.md`。

```sh
python -m pytest test/kv_quant_sparse_flash_attention --collect-only -q
python -m pytest test/kv_quant_sparse_flash_attention -q
python test/kv_quant_sparse_flash_attention/test_qsfa.py --output /tmp/qsfa_whitebox100.json
python test/kv_quant_sparse_flash_attention/test_qsfa.py --aclgraph --output /tmp/qsfa_requested_graph.json
```

## 本次验证（2026-11-03）

40021实际28Cube/56Vec，完整100条均已通过正式online golden与ASC原始compare；N64/N96/N128分别33/34/33条。第100条eager与ACLGraph3次回放使用同一份正式online golden，每次完整比较393216个输出元素。原100条结果保留于record46；本次格式及单golden整理的复验记录位于`47_dsl8_precommit_commit`。

格式整改及单golden整理后，代表用例1/9/17/100共4/4通过；第100条eager及ACLGraph的3次回放均通过同一份正式online golden。完整100条基线回归与本轮补测分别记录，pre-commit的全部适用检查通过。
