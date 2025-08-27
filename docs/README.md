# 项目文档

## 产品文档

- [AOL算子加速库接口](https://hiascend.com/document/redirect/CannCommercialOplist)
- [图融合和UB融合规则参考](https://hiascend.com/document/redirect/CannCommercial-graphubfusionref)
- [应用开发（C&C++）> 单算子调用](https://hiascend.com/document/redirect/canncommercial-aclcppdevg)

## 基本概念
-   [两段式接口](./context/两段式接口.md)
-   [数据结构](./context/数据结构.md)
-   [数据类型](./context/数据类型.md)
-   [数据格式](./context/数据格式.md)
-   [非连续的Tensor](./context/非连续的Tensor.md)
-   [broadcast关系](./context/broadcast关系.md)
-   [互推导关系](./context/互推导关系.md)
-   [互转换关系](./context/互转换关系.md)
-   [量化介绍](./context/量化介绍.md)
-   [sparse模式介绍](./context/sparse_mode参数说明.md)

## 算子原型
| 算子分类    | 算子目录                                     | 算子IR            | 说明                             |
|---------|------------------------------------------|-------------------|---------------------------------|
|matmul      | gemm_v2                               |  [GemmV2](../matmul/gemm_v2/graph_plugin/gemm_v2_proto.h) |实现张量的矩阵乘运算|
|matmul      | mat_mul_v3                            |  [MatMulV3](../matmul/mat_mul_v3/graph_plugin/mat_mul_v3_proto.h) |实现张量的矩阵乘运算|
|xxxx        | xxxx                                  |  [XXXX](../XXX/XXX/XXX/XXX_proto.h)  |XXXX|

## 算子aclnn接口
| 接口名                                   | 说明          |
| ---------------------------------------- | ------------- |
| [aclnnAddmm](../matmul/mat_mul_v3/docs/aclnnAddmm&aclnnInplaceAddmm.md) |计算α 乘以mat1与mat2的乘积，再与β和self的乘积求和|
| [aclnnMatmul](../matmul/mat_mul_v3/docs/aclnnMatmul.md) |完成张量self与张量mat2的矩阵乘计算|
| [aclnnMatmulWeightNz](../matmul/mat_mul_v3/docs/aclnnMatmulWeightNz.md) |完成张量self与张量mat2的矩阵乘计算|
| [aclnnMm](../matmul/mat_mul_v3/docs/aclnnMm.md) |完成张量self与张量mat2的矩阵乘计算。|

## 融合规则
| 融合Pass                    | 说明   |
| --------------------------- | ------ |
| [xxPass](../matmul/xxx/xx.md) | xxxx。 |


## 算子开发示例
本章以`AddExample`算子为例，介绍算子的开发过程和对应的交付件。参考[算子开发样例](../example/add_example/README.md)。


`AddExample`算子实现了两个数据相加，返回相加结果的功能。对应的数学表达式为：

```
z = x + y
```

## 算子调用示例
本章以XXX算子为例，分别介绍单算子模式、图模式和主流AI框架（PyTorch）的调用，开发者请根据实际需要选择合适的调用方式。
- [单算子模式调用算子示例](../example/add_example/examples/eager_mode/README.md)
- [图模式调用算子示例](../example/add_example/examples/graph_mode/README.md)
- [PyTorch调用算子示例](context/PyTorch调用示例.md)
