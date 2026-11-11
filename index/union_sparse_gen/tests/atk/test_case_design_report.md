# UnionSparseGen M06用例设计

目标是泛化固定X1/Y128/W8/mask1/layout4/有序/mode0子集，不对属性做笛卡尔积，不按模型shape建白名单。
generator冻结200项；shape/seed/模式由spec_at唯一产生，ATK配置与人可读清单同源。

|族|数量|设计意图|
|---|---:|---|
|basic|40|H/Q/KV/K变化，Q=KV或Q<KV，短输入和部分KV块|
|prefix|32|多请求变长、空请求插入、cu与seqUsed独立有效长度，组不跨请求|
|fixed|32|16组无cuQ与等价cu的严格成对输入，同seed、有效内容及输出，padding不参与|
|count|48|K16/17、32/33、128/129、256/257、512/513、1024；每组行count在合法边界取值|
|duplicates|16|组内高/低重叠、同行重复，非降序有效前缀|
|empty|16|B0、T0、有效Q0、KV0、count0、少于8行、partial group|
|resource|16|两类有序资源、长逻辑域L65536、合成Q16384/K16及Q2048/K512|

count在[0,K]内；有效前缀均为合法逻辑块ID，剩余位置-1。不通过修改被忽略max重复凑数。
长度与容量预先算G/Lmax/U及输出字节量；只安排有界资源案例，不以巨大地址占用充数。
独立CPU集合参考保持数学语义，小规格另外与标量集合参考交叉验证；固定槽位成对比较全部输出。

所有输出均INT32。idx/count/mask连同padding完整逐位比较，不只比count、不采用浮点误差阈值。
mode0显式末块、causal全零块和partial group是正向语义，residual0不要求KV为128的整倍数。

负向属性10组单独列在rejected_specs.json，Fake/CPU/ACLNN拒绝检查另计；不算入200项正向通过。
默认Y128、G新名及旧关键字拒绝也单列接口检查。低层仍由已有CPU元数据传G/Lmax，不新增NPU→CPU同步。

每个可达key选择一个case，当前A2 {0,8}、A5 {0,1}。A5 key1由保留的有序cooperative规则触发，
以实际Host日志和sanitizer kernel名核实，不能从输入是否有序直接猜测。不可达key不作为本期正向验收。

性能先验证全NPU拼接三输出正确，比较sort与有界dense中更快的完整流水线。
固定seed与SHA；warmup5/repeat50/3组正反窗口；保存全部样本、输出字节量、设备占用及受干扰状态。
采用原有计时标准，不将源码/文档收口当作加速。结果和限制见[M06报告](../../docs/m06_validation.md)。
