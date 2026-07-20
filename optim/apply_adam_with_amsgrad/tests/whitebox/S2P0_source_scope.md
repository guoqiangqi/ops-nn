# 源码读取范围

> 严格遵守，禁止自行添加其他文件

## tiling

- P0: op_host/arch35/apply_adam_with_amsgrad_tiling_arch35.cpp
- P1: op_kernel/arch35/apply_adam_with_amsgrad_tiling_data.h
- P1: op_kernel/arch35/apply_adam_with_amsgrad_tiling_key.h

## kernel

- P0: op_kernel/apply_adam_with_amsgrad.cpp  （arch35 入口，模板参数 schMode）
- P0: op_kernel/arch35/apply_adam_with_amsgrad_kernel.h  （计算实现）
- 总计 1 条 key（schMode=0 单值占位轴）

## 接口定义（Task B 用）

- op_host/apply_adam_with_amsgrad_def.cpp
- op_host/apply_adam_with_amsgrad_infershape.cpp
- op_graph/apply_adam_with_amsgrad_proto.h

## 排除（禁止读取）

- （无）

> 修正记录：scout_k.py 曾把 op_kernel/apply_adam_with_amsgrad.cpp 误判为 "Ascend910B 实现" 而排除，
> 依据仅是该文件不在 arch35/ 子目录下。实际该文件头注释明确为 "arch35 / DAV_3510"，且 include 的是
> arch35/apply_adam_with_amsgrad_kernel.h，是目标平台唯一 kernel 入口。已恢复为 P0。
