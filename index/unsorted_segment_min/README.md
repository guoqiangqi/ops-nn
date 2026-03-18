# UnsortedSegmentMin

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                          |    √  |



## 功能说明

- 算子功能：分段计算输入tensor的最小值。
- 计算公式：
$$
output[i]={\min}_{j...}data[j...]
$$ 
*min* 返回元素 *j*... 中的最小值，其中 *segment_ids*[*j*...]==*i*。
- 用例：

  输入tensor $data = \begin{bmatrix} [1&2&3] \\ [4&5&6] \\ [4&2&1] \end{bmatrix}$,
  分段索引tensor $segment\_ ids = [0, 1, 1]$,
  $num\_ segments= 2$，
  
  输出tensor $output = \begin{bmatrix} [1&2&3] \\ [4&2&1] \end{bmatrix}$
  - `segment_ids`不需要排序；分段索引，指示当前分段的值加到哪个段上
  - `segment_ids`不需要覆盖整个有效范围内所有值
  - `segment_ids`如果给定ID i为空，则输出data类型的最大值
  - `segment_ids`如果给定ID i为负值，则改值将被删除并且不会添加到段结果中
  - `num_segments`是scalar，代表输出的分段个数，应该大于等于实际分段的个数，即大于等于segment_ids的最大值

## 参数说明

|类型| 名称 | 描述 |支持的数据类型 |
| --- | --- | --- | --- |
|输入|data|输入tensor|float32, float64, int32, uint8, int16, int8, int64, bfloat16, uint16, half, uint32, uint64.|
|输入|segment_ids|输入tensor|int32, int64|
|输入|num_segments| |int32, int64|
|输出|value|输出值信息|float32, float64, int32, uint8, int16, int8, int64,  bfloat16, uint16, half, uint32, uint64.

**data**​：
  * 必须与 segment_ids 形状兼容（data.dim_size(0) == segment_ids.NumElements()）。
  * 维度至少 1（rank >=1）。

​**segment_ids**​：
  * 必须是 int32 或 int64 类型。
  * 形状必须是 data.shape 的前缀（即 segment_ids.shape 是data.shape[:segment_ids.rank] 的子集）。
  * 值必须 >= 0 且 < num_segments（负值被忽略）。

**num_segments**​：
  * 必须是 int32 或 int64 类型，且 > 0。
  * 应等于或大于最大 segment_id + 1。