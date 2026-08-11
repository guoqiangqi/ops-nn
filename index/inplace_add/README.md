# InplaceAdd

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×     |
| <term>Atlas 推理系列产品</term>                          |    ×     |
| <term>Atlas 训练系列产品</term>                          |    ×     |

## 功能说明

- 算子功能：根据`indices`指定的第0维位置，将`v`中的切片加到`x`的对应切片，并原地更新`x`。输出`y`与`x`共享存储。
- 使用场景：兼容TensorFlow的`InplaceAdd`图算子，用于按行执行索引更新；本算子不是普通的逐元素或Broadcast Add。
- 计算逻辑：设`x`的shape为`[N, ...tail]`，`indices`的shape为`[K]`，`v`的shape为`[K, ...tail]`。`y`的初始值与`x`一致。对每个`j`执行：

  ```text
  row = ((int64(indices[j]) % N) + N) % N
  y[row, ...] = y[row, ...] + v[j, ...]
  ```

  上述数值定义要求归一化后的目标行互不重复。如果多个索引归一化到同一行，输出内容未定义。

- 示例：

  ```text
  x       = [[1, 2, 3],
             [4, 5, 6],
             [7, 8, 9]]
  indices = [0, 2]
  v       = [[1, 1, 1],
             [2, 2, 2]]

  y       = [[2, 3, 4],
             [4, 5, 6],
             [9, 10, 11]]
  ```

## 参数说明

<table style="table-layout: fixed; width: 1460px"><colgroup>
  <col style="width: 90px">
  <col style="width: 140px">
  <col style="width: 280px">
  <col style="width: 350px">
  <col style="width: 480px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>Shape/支持维度</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>被原地更新的输入张量。</td>
      <td>[N, d1, ..., d(D-1)]，支持1～8维。</td>
      <td>FLOAT16、FLOAT、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX32、COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>指定x第0维上需要更新位置的索引张量。</td>
      <td>[K]，仅支持1维。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>输入</td>
      <td>更新值张量，数据类型必须与x相同。</td>
      <td>[K, d1, ..., d(D-1)]，支持1～8维，维度数必须与x相同。</td>
      <td>FLOAT16、FLOAT、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX32、COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>更新后的张量，数据类型与x相同，并与x共享存储。</td>
      <td>与x相同，支持1～8维。</td>
      <td>FLOAT16、FLOAT、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX32、COMPLEX64</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `x`、`v`、`y`支持1～8维，`indices`仅支持一维；`v`的维度数必须与`x`相同。
- `v.shape[0]`必须等于`indices.shape[0]`；`v.shape[1:]`必须等于`x.shape[1:]`。
- `x`、`v`、`y`的数据类型必须一致，`indices`的数据类型必须为INT32。
- 当`x.shape[0] > 0`时，索引先扩展为INT64，再按`x`的第0维大小进行数学模归一，因此支持负索引和超范围正索引。
- 当归一化后的索引存在重复值时，输出内容未定义，不保证累加顺序、确定性或具体数值。
- 当`indices`为空时，不执行更新，输出保持与`x`一致。
- 当`x.shape[0] == 0`时，`indices`和`v`的第0维必须同时为0。
- 当`x`的任一尾维为0时，输出为空，不执行索引取模或数据读写。
- 整数加法不提供饱和运算保证，调用方不应依赖整数溢出后的结果。
- 支持静态Shape、动态Shape和动态Rank；实际shape必须满足上述约束。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :------- | :------- | :--- |
| GE/IR图模式 | [完整样例](./examples/test_geir_inplace_add.cpp) | 通过[算子IR](./op_graph/inplace_add_proto.h)构图调用；样例使用INT64验证原生Ascend 950 binary。 |
| TensorFlow图导入 | [TensorFlow解析插件](./framework/inplace_add_tf_plugin.cpp) | 将TensorFlow的`InplaceAdd`节点映射为同名GE算子。 |

GE/IR构图片段：

```cpp
auto inplaceAdd = ge::op::InplaceAdd("inplace_add");
inplaceAdd.set_input_x(xData);
inplaceAdd.set_input_indices(indicesData);
inplaceAdd.set_input_v(vData);
```

本算子不提供与上述按索引行更新语义对应的aclnn直接调用接口。现有同名`aclnnInplaceAdd`执行的是逐元素或Broadcast计算`self += alpha * other`，与本算子语义不同，不能混用。因此本算子不提供`aclnnInplaceAdd.md`接口文档。

## 实现与验证

- Ascend 950原生实现采用SIMT直接访问GM，13种数据类型共用唯一`TilingKey=0`；不申请算子自有workspace、算法UB/L1 Buffer或double buffer。
- Host UT共51条，全部通过；新增用例逐轴覆盖尾轴1～7为0，验证“巨大前缀+末尾零维”不会被无效的中间乘积溢出拦截，并穿刺输出描述为空的防御分支。
- Ascend950PR预编译binary最终回归共500条，严格逐元素精度通过率100%，全部命中`BINARY_MATCH`并通过内存越界检查；覆盖1～8维、13种数据类型、多核、`R=2051`宽行、空Tensor和特殊浮点值。
- 重复归一化索引、模冲突及`K>N`另有13条安全用例，全部通过执行、内存、`TilingKey=0`和原地alias检查；该集合不为未定义的冲突行建立数值契约。
- GE/IR样例使用INT64阻止既有`TensorMove + ScatterAdd` Fusion Pass接管，真机验证原生InplaceAdd图调用成功，输出Shape、dtype和24个元素均符合预期。
- 默认`InplaceAdd -> TensorMove + ScatterAdd`共享Fusion Pass定向UT共11条，全部通过；本算子未修改该共享Pass。

## 修订记录

| 日期 | 版本 | 修改人 | 修改内容 |
| :--- | :--- | :----- | :------- |
| 2026-08-10 | V0.1 | Codex | 基于已确认的需求分析和`spec.yaml`生成开发前README评审稿。 |
| 2026-08-10 | V0.2 | Codex | 在参数说明中补充各张量的Shape及支持维度。 |
| 2026-08-10 | V0.3 | Codex | 将本期Ascend 950实现的维度范围冻结为x、v、y支持1～8维，indices仅支持一维。 |
| 2026-08-10 | V1.0 | Codex | 同步已完成的Ascend 950实现、图模式调用方式和最终验证证据。 |
| 2026-08-11 | V1.1 | Codex | 补充GE/IR完整样例、零尾轴边界修复及500条TTK回归证据。 |
| 2026-08-11 | V1.2 | Codex | 补充500条严格精度、13条冲突安全集及原生GE/IR图调用最终证据。 |
