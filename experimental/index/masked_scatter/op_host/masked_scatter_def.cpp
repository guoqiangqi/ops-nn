/**
 * MaskedScatter 算子原型定义
 *
 * 参数：
 *   x       - 待更新的输入张量
 *   mask    - 布尔掩码张量，shape 与 x 完全一致
 *   updates - 用于散布更新的张量，元素总数 = mask 中 True 的个数
 *   y       - 输出张量，shape/dtype 与 x 完全一致
 *
 * 支持数据类型：float / float16 / int8 / uint8 / int16 / int32 / bfloat16
 * 支持格式：ND
 * 支持维度：1-8 维
 *
 * 设计文档：https://gitcode.com/gcw_3bzf0JPe/MaskedScatter/blob/master/README.md
 */

#include "register/op_def_registry.h"
#include "register/op_def_factory.h"

namespace ops {

class MaskedScatter : public ge::OpDef {
public:
    explicit MaskedScatter(const char* name) : ge::OpDef(name) {
        this->Input("x");
        this->Input("mask");
        this->Input("updates");
        this->Output("y");
    }
};

}  // namespace ops

static ops::MaskedScatter g_masked_scatter("MaskedScatter");

OP_ADD(MaskedScatter);