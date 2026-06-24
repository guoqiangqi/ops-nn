/* ada_layer_norm_v3_def.cpp — OpDef 注册（Phase 6 developer 填实）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510）。手写 arch35，禁 ATVOSS/DAG。
 *
 * ⚠️ 硬约束（错则上板 561108 / kernel 查找失败）：
 *   - OP_ADD(AdaLayerNormV3) 的 OP_TYPE == op_kernel/CMakeLists 的 npu_op_kernel_sources OP_TYPE。
 *   - ExtendCfgInfo("opFile.value", "ada_layer_norm_v3") == snake(AdaLayerNormV3) == kernel __global__ 入口名。
 *
 * ⚠️ Input 顺序（载荷关键，禁改）：x / weightOptional / biasOptional / scale / shift
 *   —— 与 op_kernel/ada_layer_norm_v3.cpp 的 __global__ 入口 GM_ADDR 顺序
 *      (x, weight, bias, scale, shift, y, workspace, tiling) 及 kernel Init(x,weight,bias,scale,shift,y,td)
 *      **逐位对齐**。autogen launcher 按 OpDef Input 声明序透传 GM 地址到 kernel；顺序错位 → 副输入张冠李戴。
 *   名字（x/scale/shift/weightOptional/biasOptional/out）符 trap-019（aclnn in/out 名 == OpDef 名，phase-0 锁定）。
 *   注：aclnn 文档原型参数序为 (x,scale,shift,weight,bias,...)，本工程 autogen aclnn 走 OpDef 声明序
 *   (x,weight,bias,scale,shift,...)——名字集合与 trap-019 一致，位置序服从 kernel GM 载荷契约（载荷正确性优先）。
 *
 * 资源域硬约束落地：
 *   - K1 framework_infershape：仅 1 个 Output(0)=out（无 mean/rstd 外漏统计量输出）。
 *   - K2 opdef_dtype_list：逐 input 显式列 dtype 并集 {DT_FLOAT, DT_FLOAT16, DT_BF16}。
 *   - X5/J1 inplace：复合含 reduce 轴 → 恒禁 inplace（OpDef 不声明任何 inplace 复用对）。
 *   - DynamicRankSupportFlag(true) + DynamicShapeSupportFlag(true) 二者必同时 true（Phase1 G4 硬约束）。
 */
#include "register/op_def_registry.h"

namespace ops {
class AdaLayerNormV3 : public OpDef {
public:
    explicit AdaLayerNormV3(const char* name) : OpDef(name)
    {
        // ── 主输入 x（满载，无广播；归一化沿最后一维 H）──
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── weightOptional [H]：可选，空指针视为全 1（B,S 前缀广播）──
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── biasOptional [H]：可选，空指针视为全 0（B,S 前缀广播）──
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── scale [B,1,H]：必选，S 维广播（NDDMA srcStride=0，随 B 变化）──
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── shift [B,1,H]：必选，S 维广播 ──
        this->Input("shift")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── out [B,S,H]：shape-preserving（K1，out.shape == x.shape），唯一输出，无外漏统计量 ──
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ── attr epsilon（double 标量，加在 Var(x) 上后开方）──
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);

        // ── arch35（ascend950）唯一配置（NDDMA 限 A5）──
        OpAICoreConfig config_ascend950;
        config_ascend950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)        // 与 DynamicShapeSupportFlag 必同时 true（硬约束）
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            // PrecisionReduceFlag 默认 false：本算子全程 fp32 计算 + 回写 Cast，不主动降精度
            .ExtendCfgInfo("opFile.value", "ada_layer_norm_v3");   // == snake(AdaLayerNormV3)
        this->AICore().AddConfig("ascend950", config_ascend950);
    }
};
OP_ADD(AdaLayerNormV3);
} // namespace ops
