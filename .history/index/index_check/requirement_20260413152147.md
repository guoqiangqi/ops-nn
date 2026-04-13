# 算子需求详情
aclnnIndex、aclnnIndexPut支持索引越界
# 需求描述：
当前aclnnIndex、aclnnIndexPut接口对越界索引静默处理，竞品会对越界索引主动报错。为对齐竞品功能，需新开发IndexCheck算子，并在aclnnIndex、aclnnIndexPut接口中调用该算子，对索引进行检查。
# 算子规格：
## 算子名：IndexCheck、index_check
## 输入：
- self：输入张量，shape为0-8维，支持的数据类型与aclnnIndex、aclnnIndexPut接口相同。实际不参与kernel计算，仅用于获取shape。
- indices：张量列表，张量维度为1，列表中每一个张量按顺序对应self的维度，张量元素为获取的元素在对应维度上的索引，支持的数据类型为int32_t、int64_t。
## 输出：
- 无
## 特殊说明
- 其他调用该算子的l0接口的aclnn接口，其indices列表中的tensor只需满足broadcast规则即可，shape不一定相同，且其中某些tensor可能是空指针。但是调用该算子l0接口时会做特殊处理，可以保证tensor list中的每个tensor非空指针，且形状完全一致。
- indices中可能是负数索引。
# 实现方案
## tiling
主要逻辑请按照skill实现，或者参考其他算子的tiling实现
补充说明：
获取self的shape，将每个维度的值编成array，写在tilingdata中，供kernel读取调用。该array固定长为8，若self的维度小于8，则array的后面部分值无效，不参与计算，可以初始化为0或者其他任意值。
将indices列表中的每一个tensor中所有元素尽可能均分给每一个core，若存在无法均分的情况，则遵循前多后少的原则，前面的core多处理一个元素。此时，每一个core会处理所有tensor的特定位置元素。
## kernel
主要逻辑请按照skill实现，或者参考其他算子的kernel实现
补充说明：
外层循环读取indices tensor list中的每个tensor。
初始方案，使用内层循环读取每个tensor中的此核心负责计算的元素。将元素值与tilingdata中传入的边界值比较上下界，若越界，则使用assert报错。
之后可能采用其他方案，因此在此处需做好模块解耦，方便可能的修改。
# 参考
- skill入口是“ascendc-operator-dev”，其中包含了一系列算子开发的流程，请严格按照skill中的要求进行开发，里面的子skill有详细的模板、参考接口等。开发过程中有任何不清晰的问题，请直接向我提问。
- 该算子l0接口已由其他agent生成，其工作记录在index/index_check/op_api/index_check_implementation_guide.md。生成的代码在index/index_check/op_api路径。如果你对这个仓的结构不太熟悉，可以参考它的工作记录，按照类似的步骤了解这个仓。
- 主要调用接口为aclnnIndex、aclnnIndexPut。它们的实现在index/index、index/index_put_v2路径。
- aclTensorList是存有多个tensor地址，及其他一些信息的类，传入kernel时只有这个输入的地址，从这个输入读取其中tensor的方法，可以参考index/index_check/reference/linear_index_v2/op_kernel/linear_index_v2.h。
- assert的使用，可以参考index/index_check/reference/gather_v3/gather_v3_base.h