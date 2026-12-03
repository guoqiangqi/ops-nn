# NonZeroWithValue

## 产品支持情况

下表仅说明本目录产物的产品支持范围。其他产品上 CANN 内置算子的支持情况以对应版本的产品资料为准。

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：找出2D输入`x`的非零元素，静态max-size一次返回`value`、`index`、`count`三个输出，有效长度由`count`给出。
- 计算说明：
  - `value`：非零元素的值。
  - `index`：非零元素坐标，坐标主序展平（`[2, numel]`，前半段为行号、后半段为列号）。
  - `count`：非零元素个数。
  - 非零判定遵循IEEE语义：nan、±inf计为非零，-0.0视为零；按行主序遍历，结果确定。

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
      <td>x</td>
      <td>输入</td>
      <td>待计算的目标张量，严格2D。</td>
      <td>DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输出</td>
      <td>非零元素的值，数据类型与x保持一致，静态max-size，shape为[row*col]。</td>
      <td>DOUBLE, FLOAT, FLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输出</td>
      <td>非零元素坐标，坐标主序展平，shape为[2*row*col]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>count</td>
      <td>输出</td>
      <td>非零元素个数，shape为[1]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>transpose</td>
      <td>可选属性</td>
      <td>指定 index 排布，默认 true，仅支持 true（坐标主序）。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>可选属性</td>
      <td>指定 index 输出数据类型，默认 INT32，仅支持 INT32。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 执行时输入 `x` 必须为二维。其元素总数 `row * col` 不得超过 `INT32_MAX`（2³¹−1），超限时由 Tiling 拒绝。
- GE 构图时，输入秩已知且为二维的情况下，`-1` 表示未知维度。只要有一维未知，`value` 和 `index` 的推导形状均为 `[-1]`，`count` 的推导形状为 `[1]`。输入形状 `[-2]` 表示秩未知，此时三个输出的推导形状均为 `[-2]`。
- 输入形状确定后，`value` 和 `index` 按最大容量分配，有效长度由 `count` 给出。
- 确定性计算：默认确定性实现。

以下校验在算子回调执行时返回 `ge::GRAPH_FAILED`。表中的 `EZ` 码用于定位算子诊断，外部调用的返回状态以 GE 接口为准。

| 拒绝条件 | 校验阶段 | 诊断码 |
| -------- | -------- | ------ |
| 输入秩已知且不为 2 | InferShape 或 Tiling | `EZ0012` |
| 已知输入形状无法安全推导输出容量，例如 `2 * row * col` 超出 INT64 范围 | InferShape | `EZ0015` |
| 输入元素总数超过 `INT32_MAX` | Tiling | `EZ0015` |
| `transpose=false` | Tiling | `EZ0026` |
| `dtype` 不是 INT32 | GEIR 的 InferDataType 或直接 Kernel 通路的 Tiling | `EZ0026` |

## 调用说明

| 调用方式   | 样例代码                                                     | 说明                                                         |
| ---------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 图模式调用 | [test_geir_non_zero_with_value](examples/test_geir_non_zero_with_value.cpp) | 通过[算子IR](op_graph/non_zero_with_value_proto.h)构图方式调用NonZeroWithValue算子。 |
| TensorFlow 图导入 | — | CANN 的 [TensorFlow 适配](framework/non_zero_with_value_tf_plugin.cpp)识别原始节点类型 `NonZeroWithValue`，并将 `output_type` 映射为 GE 的 `dtype` 属性。索引类型仅支持 INT32，`transpose` 只支持 `true`。 |

### 构建和运行 GE 样例

在有可用 Ascend 950PR 或 950DT 设备的 Linux 环境安装 CANN 开发套件和对应的算子包。样例使用开发套件中的 GE 头文件与动态库，以及算子包的内置原型头文件 `array_ops.h`。安装和图构建细节见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)。

从本目录执行以下命令。将 `CANN_INSTALL_PATH` 改为本机 CANN 安装路径，环境脚本会设置 `ASCEND_HOME_PATH`。

```bash
CANN_INSTALL_PATH=/usr/local/Ascend/cann
source "${CANN_INSTALL_PATH}/bin/setenv.bash"
c++ -std=c++17 \
  -I"${ASCEND_HOME_PATH}/include" \
  -I"${ASCEND_HOME_PATH}/include/ge" \
  -I"${ASCEND_HOME_PATH}/include/graph" \
  -I"${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc" \
  examples/test_geir_non_zero_with_value.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lge_runner -lgraph -lgraph_base \
  -o test_geir_non_zero_with_value
./test_geir_non_zero_with_value
```

示例使用设备 0，依次运行内置的 FLOAT、INT32 和 BOOL 输入，不需要准备数据文件。运行成功时会打印每组输出的类型、形状大小及图执行成功信息。
