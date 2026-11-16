# GatherElements

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

获取输入Tensor indices产生的索引，确定输入Tensor input的元素生成对应输入Tensor indices位置的输出Tensor output。

## 约束说明

无

## 同目录的其他独立接口

- [aclnnSelectTopK](docs/aclnnSelectTopK.md)：A2 扩展 TopK，含两段式参数说明和按场景区分的 L0 算子图；产品范围与上方 GatherElements 表分别定义。
- [Torch select_topk](torch_select_topk/README.md)：调用 aclnnSelectTopK 的自定义 Torch 接口，说明与 DeepSelect 的参数映射、构建和验证方法。
