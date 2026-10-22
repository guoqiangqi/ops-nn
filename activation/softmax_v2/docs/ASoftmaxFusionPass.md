# ASoftmaxFusionPass

## 融合模式

该融合规则将ONNX opset 8-12导入的三维及以上SoftmaxV2算子融合为二维SoftmaxV2，前后各插入一个Reshape节点以保持输入输出shape不变。

- 场景一：输入为三维及以上，axis不在最后一维。

  ```
  x[2,3,4] → SoftmaxV2(axes={1}, need_fusion=1) → y[2,3,4]
  ```

  **融合为**

  ```
  x[2,3,4] → Reshape[2,12] → SoftmaxV2(axes={1}) → Reshape[2,3,4] → y[2,3,4]
  ```

ONNX opset 8-12的Softmax语义：当axis不在最后一维时，将[axis之前所有维, axis及之后所有维]各自flatten为二维，沿第二维做softmax。融合规则将该语义显式写入图中，使SoftmaxV2始终以高性能二维形态运行。

## 使用约束

- 输入维数必须大于等于3。
- `need_fusion`属性必须存在且不为0（由ONNX插件在opset 8-12时自动设置）。
- `axes`属性必须非空，且axis不在最后一维。
- 输入shape不能在白名单中（白名单shape为{1000,5,64,64}和{1000,12,48,48}，这些shape由其他专用融合规则处理）。
- 平台必须为regbase架构（NpuArch ∈ {3510, 5102}）。
- 输入数据类型支持FLOAT、FLOAT16、BFLOAT16。

## 融合后处理

- `half_to_float`属性从原节点读取并传递给新节点。
- 输出数据类型和格式从原节点的输出desc读取（`half_to_float=true`时输出为FLOAT而非FLOAT16）。
- 新建的SoftmaxV2节点axes设为{1}（二维沿最后一维）。

## 生效阶段

`kAfterBuiltinFusionPass`

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950系列MC62CM12A
<!-- end id2 -->
