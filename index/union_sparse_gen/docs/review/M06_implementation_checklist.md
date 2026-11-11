# M06独立整改执行记录

基线7057d588d，接续M01～M05。意图是只交付Y128/W8有序显式列表的shape泛化，并把正式契约、测试和文档统一；不是删除底层所有宽规格实现或新增模型shape分支。

## 接口与源码

- [x] `op_host/union_sparse_gen_contract.h`：SupportsSpec明确X1/Y128/W8/mask1/layout4/sorted/residual0，Capacity只接受本期W/R。
- [x] Python公共、schema、低层lazy、Fake及C++ native：默认Y128，拒绝其他属性；G统一totalq_union_num / totalqUnionNum，不保留旧关键字别名。
- [x] ACLNN：按参数名分别拒绝Y/W/sorted/residual等非法值；DFX数组同步，G诊断名迁移。
- [x] InferShape及A2/A5 tiling：使用完整支持集合拦截，保持属性序号5与G公式；没有Device长度回读。
- [x] OpDef/图原型：Y默认128，G属性更名；L0、Torch输出分配及调用位置同步。
- [x] Device tiling data核对：内部numGroups仍是同一G局部/传输字段，布局和数学意义不变；无须为公开更名改变二进制布局。
- [x] 保留算法选择门槛、UB、writer及同步。A2可达key0/8；A5保留有序cooperative选择，可达key0/1。

## 标杆与ATK

- [x] 两个独立CPU集合标杆默认Y128并拒绝本期之外属性；手工、缺长度、忽略max及固定槽位测试保留。
- [x] YAML/generator/executor沿用现有体系，稳定200项分为40/32/32/48/16/16/16；另列10组拒绝属性。
- [x] 输入有效前缀非降序、count合法、padding=-1；固定槽位和等价前缀16组成对；没有用max凑数。
- [x] NPU拼接不调用Union、不回CPU计算；接通固定槽位/空输出；完整输出比较后计时，保留sort/dense样本及设备占用检查。
- [x] 当前pytest正例迁移到本期集合；公共入口复用同一200项矩阵，旧宽规格测试由Git历史追溯，不保留两套交付矩阵。
- [x] 确定性与memcheck按实际可达key选例；prefix和None cuQ均覆盖，不为命中旧key开放其他属性。

## 文档与Excel

- [x] ACLNN公开模板、Torch背景/价值/实现结构保留；默认值、支持范围、G名和示例与源码同步。
- [x] 内部说明三图/附录/IR同步，独立评审用途不变；模型指南只保留本期可执行示例，原始Qwen Y4/无序补尾明确未交付。
- [x] Excel在M01～M05版增量改10格，11列表头/合并/行列尺寸/styles.xml保持，已渲染检查。
- [x] 旧接口/全范围报告明确为历史证据，不冒充本轮新200项。

本项不做：max-only回退、mask0、无序/补尾/Y4开放、内部算法删除、按shape加key、attention路由修改或A3实机承诺。
构建、CPU、设备、性能和内存的实际数量及PR交付状态以[M06验证报告](../m06_validation.md)为准，不把源码完成等同于实测通过。
