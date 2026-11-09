# IndexPutImpl

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √    |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

- 接口功能：根据索引indices将输入self对应坐标的数据与输入values进行替换或累加。
- 计算公式：

  - accumulate = False:

    $$
    self[indices] = values
    $$

  - accumulate = True:

    $$
    self[indices]  = self[indices]  + values
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出/属性</th>
        <th>描述</th>
        <th>数据类型</th>
        <th>数据格式</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>selfRef</td>
        <td>输入</td>
        <td>公式中的self。数据类型和values一致。</td>
        <td>FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>输入</td>
        <td>公式中的indices。</td>
        <td>INT32、INT64、BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>values</td>
        <td>输入</td>
        <td>公式中的values。</td>
        <td>和selfRef一致</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>accumulate</td>
        <td>输入</td>
        <td>累加或更新的操作类型标志位，Host侧的布尔值。<ul><li>accumulate为True时为累加；</li><li>accumulate为False时为更新。</li></ul></td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>unsafe</td>
        <td>输入</td>
        <td>是否跳过索引范围检查。<ul><li>unsafe为False时检查索引是否越界；</li><li>unsafe为True时由调用者保证索引合法。</li></ul></td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

  - <term>Atlas 200I/500 A2推理产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型不支持BFLOAT16。

## 约束说明

### 直接 IndexPutV2 / GEIR

- 首版仅在 Ascend950（DAV_3510）启用；确定性模板只接收连续、无内部重叠的 ND self/value/indices；self rank 为 1～8。
- `indexed_sizes` 是一维 int64 的 0/1 轴 mask，长度等于 self rank，1 的数量必须等于动态 indices 数量。`indexed_strides` 是兼容输入，不参与地址计算。
- 所有有效 indices 必须已广播、物化为相同 shape，类型统一为 int32 或 int64。values 必须已广播为完整逻辑更新 shape。本单算子不承担原始输入广播或非连续 view 物化。
- 相邻索引轴的 values shape 为「前置非索引维 + indices shape + 后置非索引维」；分离索引轴时为「indices shape + 所有非索引维」。
- 开启确定性（布尔开关或 deterministic level=1）时，FP16/BF16/FP32 累加和 INT64/INT32/FP32/FP16/BF16/INT8/UINT8/BOOL 替换优先进入全局排序模板。规划错误直接报错，不回退至原子模板。
- 标量索引按逻辑 rank=0 处理，兼容 ND 的物理 `[1]` 存储；M=0 时仍执行非原地 self 复制。
- 重复替换采用 **FIRST**：按 indices 广播后展平顺序，最早的更新获胜。替换保留原 dtype。
- 累加在核内按稳定排序位置依次做 FP32 加法；跨核段按固定 row 顺序合并 FP32 部分和，最后加一次原 self 并转换输出类型。只承诺固定平台、shape、版本和 tiling 下重复 bitwise 一致，不要求与不同分核计划或旧串行归约逐 bit 相同。
- 非原地 output 先复制 self；完全同址直接原地更新。调用者不得提交部分重叠 self/output。aclnn 在 API 层为重叠 values 创建真实 TensorMove 快照；GE 的 IndexPutV2AliasSnapshotPass 为同源及常见连续 view 链创建快照。不同 Data 节点的外部地址关系无法由图 pass 判断，调用者须保证这些输入不重叠或提前物化。直接 kernel 调用者也须提前保护重叠 values；kernel 不保留快照 workspace 或进行设备断言。
- 索引必须在对应维的 `[-D, D)` 内；负值加一次 D。aclnn 的 unsafe=false 接入 IndexCheck；直接单算子的调用者负责索引合法性。kernel 对非法 tuple 产生无效 key，避免越界寻址，这不替代接口合法性检查。
- 公共 planner 统一检查 SortLib、UB、行分区 Q 和 workspace；使用地址及 size_t 溢出上界，不设置经验性的 8 GiB 限额。实际分配失败由运行时返回错误。
- V2 的 Phase 3 仅按排序位置划分普通行块/尾行块，C 固定为 1；每核通过核内列 tile 遍历全部 A 列，使用 SIMD 列向量计算。key、position、value、FP32 sum 四块 UB 与 host 预算一致。跨 tile 保持重复段顺序，跨核合并使用 128B 对齐的 key/FP32 partial 槽。
- 同一局部重复段同时连接前后核时仅写 REAR；仅连接前核时写 FRONT。合并 owner 按 row 顺序先匹配 REAR，再匹配 FRONT，命中 FRONT 后终止该段。key=-1 仅表示该槽无 partial，不代表对应方向没有重复索引。
- 旧 IndexPutV2FusionPass 保留源码但不注册。别名规范化 pass 仅按需插入 TensorMove，保留一个 IndexPutV2 节点。运行时安装包的同名旧规则也须禁用，才能验证单次核心 IndexPutV2 launch。

### aclnnIndexPutImpl

- aclnn 先处理连续化、indices/values 广播，再调用上述模板，必要时 ViewCopy 回原 self。
- 目标整数索引场景在旧 AICPU shape 阈值之前分流；FP16/BF16 不在 API 层整体提升 self/value。
- 原始 bool mask、非目标 dtype/mode 继续使用既有受支持路径。框架已转换为整数 indices 的 mask 场景可进入新模板。
- 关闭确定性不改变已有模板选择，重复替换的胜者不作保证。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_index_put_v2](examples/arch35/test_aclnn_index_put_v2.cpp) | 通过[aclnnIndexPutImpl](./docs/aclnnIndexPutImpl.md)接口方式调用IndexPutImpl算子。 |
