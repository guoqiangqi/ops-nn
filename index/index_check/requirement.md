算子需求详情
aclnnIndex、aclnnIndexPut支持索引越界
# 需求描述：
当前aclnnIndex、aclnnIndexPut接口对越界索引静默处理，竞品会对越界索引主动报错。为对齐竞品功能，需新开发IndexCheck算子，并在aclnnIndex、aclnnIndexPut接口中调用该算子，对索引进行检查。
# 算子规格：
