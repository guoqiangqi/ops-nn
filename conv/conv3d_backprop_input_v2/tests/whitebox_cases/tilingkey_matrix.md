# tilingkey / 模板覆盖矩阵（arch35 核间切K）

## 1. host 模板优先级（REGISTER_TILING_TEMPLATE）

| 优先级 | 模板 | 文件 | 切K相关性 | 状态 | 覆盖/说明 |
|---|---|---|---|---|---|
| 0 | Conv3DDXV2BasicBlockTiling | `op_host/op_tiling/arch22/conv3d_dx_v2_basic_block_tiling.cpp` | 非切K模板 | out-of-scope | arch22 基线模板，本特性仅 arch35 |
| 1 | Conv3DBackpropInputV2Tiling | `op_host/op_tiling/arch22/conv3d_backprop_input_v2_base_tiling.cpp` | 非切K模板 | out-of-scope | arch22 基线模板 |
| 2 | Conv3DDXV2VecTiling | `op_host/op_tiling/arch22/conv3d_dx_v2_vec_tiling.cpp` | 非切K模板 | out-of-scope | arch22 基线模板 |
| 96 | Conv3DDXV2SmallKernelTiling | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_kernel_tiling.cpp` | D3 互斥 | not-reachable | 无 ST 可达（需 Fuse SoC）；D3-SMALLKERNEL 已覆盖切K互斥 |
| 97 | Conv3DDXV2KernelSplitFullLoadTiling | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_fullLoad_tiling.cpp` | D3 互斥 | not-reachable | 无 ST 可达；D3-KERNELSPLITMODE 覆盖互斥 |
| 98 | Conv3DDXV2KernelSplitTiling | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.cpp` | D3 互斥 | onboard | L0-R-03/05/12/14/15 + L1-B-01；bit 门 + M-1 |
| 99 | Conv3DDXV2SmallShapeTiling | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_shape_tiling.cpp` | 非切K模板 | offline | WB-13（kValue=32256 -> 99）+ L0-R 9 条既有 |
| 100 | Conv3DDXV2FullLoadTiling | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_fullLoad_tiling.cpp` | D3 互斥 | not-reachable | 无 ST 可达；D3-FULLLOAD 覆盖互斥 |
| 101 | Conv3DDXV2InnerProductTiling | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` | 切K落点 | offline | 最终代码 all online shapes enable=0（AI 门）；切K设备侧覆盖由 §5.5 验证构建 VB-CG1-fp16/bf16、VB-CG1b、VB-U1B、VB-U2B 承担（INJ 仅 optional/deprecated） |

## 2. kernel tilingKey 五元组（GET_TPL_TILING_KEY）

- 声明域（DECL 笛卡尔积）：**288**；SEL 白名单：**16** 条
- `enableCoreKSplit` **不是** tilingKey 分量（脚本校验通过）→ 切K 不新增 key、不漂移基线 key

| # | loadB2Condition | kernelSplitMode | groupConvMode | isBasicBlockTiling | loadB1Condition |
|---|---|---|---|---|---|
| 0 | 2 | 0 | 1 | 1 | 0 |
| 1 | 0 | 0 | 1 | 1 | 0 |
| 2 | 1 | 0 | 0 | 1 | 0 |
| 3 | 2 | 0 | 0 | 1 | 0 |
| 4 | 3 | 0 | 0 | 1 | 0 |
| 5 | 2 | 1 | 0 | 1 | 0 |
| 6 | 2 | 2 | 0 | 1 | 0 |
| 7 | 0 | 0 | 0 | 1 | 1 |
| 8 | 0 | 0 | 0 | 1 | 0 |
| 9 | 1 | 0 | 0 | 1 | 2 |
| 10 | 2 | 0 | 0 | 1 | 2 |
| 11 | 1 | 0 | 0 | 1 | 3 |
| 12 | 2 | 0 | 0 | 1 | 3 |
| 13 | 2 | 0 | 0 | 1 | 4 |
| 14 | 0 | 0 | 0 | 1 | 4 |
| 15 | 1 | 0 | 0 | 1 | 5 |

## 3. 结论与待上板证据

- 已声明 key 全部落在 DECL 域内且无重复（无 orphan）；切K 无新增分量。
- 切K 生效时模板恒为 **101**（D3 已把 96/97/98/100 排除），`collect_path.py` 上板记录 `path_last` 与 `tilingKey` 后逐条复核。
- 待上板/证据：`TK-98` bit 门（L0-R-03/05/12/14/15、L1-B-01）+ 白盒 4 条（WB-04/06/07/13）的 `tilingKey` 实测值与基线同 shape 一致性；设备侧切K的 key 实测取 §5.5 **验证构建（VB-CG1-fp16/bf16、VB-CG1b、VB-U1B、VB-U2B）**，INJ 注入集仅 optional/deprecated（不作为证据）。
