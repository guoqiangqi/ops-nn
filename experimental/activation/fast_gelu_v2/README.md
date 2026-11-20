# FastGeluV2

本目录仅包含FastGeluV2算子对应的aclnn接口；如您想要贡献该算子的AscendC实现，请参考[贡献流程](../../../CONTRIBUTING.md)。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :------- | :------- | :--- |
| aclnn调用 | [test_aclnn_fast_gelu_v2.cpp](./examples/arch35/test_aclnn_fast_gelu_v2.cpp) | 通过[aclnnFastGeluV2](./docs/aclnnFastGeluV2.md) 接口方式调用FastGeluV2算子。 |
| 图模式 | [test_geir_fast_gelu_v2.cpp](./examples/arch35/test_geir_fast_gelu_v2.cpp) | 通过[算子IR](./op_graph/fast_gelu_v2_proto.h)以GE IR图模式方式调用FastGeluV2算子。 |
