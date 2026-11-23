# conv3d_backprop_input_v2 核间切K 分支覆盖说明（白盒，v2.1 锚点版）

> 2.1 v2.1 §6.7 (P-2)：按**函数名 / 语义锚点**重建，**不引用行号**；最终源码 = v1.4 单轮行段归约 + AI 门(D5'') + D5b。
> 分支总数 **99**：离线 **77**、静态 **7**、待上板 **6**、不可达 **3**、降级/可选 **6**。

**覆盖达标判定（CP3 默认全覆盖）**：声明的分支均有锚点证据或不可达证明；**设备侧切K证据由 §5.5 验证构建（VB-CG1-fp16/bf16、VB-CG1b、VB-U1B、VB-U2B）承接**；INJ 注入 harness 降级为 optional/deprecated，**不作为证据、不加门禁**（2.1 v1.9 §5.5.2）。

## D0-D2：默认值 / KB / SoC 门

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `D0-RESET` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `void Conv3DDXV2InnerProductTiling::Reset()` | Reset() 显式写 8 字段 + reservedK 默认值（buffer 被 memset 1） | offline | UT-U2.reset_writes_d0_defaults |
| `D0-SETTILING` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `void Conv3DDXV2InnerProductTiling::SetTilingData` | SetTilingData()/SetSingleShape 先写 D0 默认值 | offline | UT-U1.non_split_candidates_keep_defaults; UT-U2.tiling_data_prefix_and_new_segment |
| `D0-KB` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `void Conv3DDXV2InnerProductTiling::TranslateTilingData` | KB 命中在 TranslateTilingData/RunInfo 末尾显式写默认值 | offline | UT-U2.kb_translate_resets_defaults |
| `D1-KB` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `if (isGetTilingFromRepo)` | KB 命中 -> 恒不切 | offline | UT-U2.d1_kb_hit_never_splits |
| `D2-NPUARCH` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `compileInfo->npuArch != NpuArch::DAV_3510` | npuArch != DAV_3510 -> 不切（排除 960dt/960pr） | offline | UT-U3.soc_dual_condition |
| `D2-SHORTSOC` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `compileInfo->shortSocVersion != platform_ascendc::SocVersion::ASCEND950` | shortSocVersion != ASCEND950 -> 不切（排除 ascend350） | offline | UT-U3.soc_dual_condition |

## D3：路径与特性互斥

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `D3-VEC-ALONE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `enableVecTransFlag && !tilingRunInfo_.enableSplitK` | vecTrans 独立生效 -> 不切（条件互斥） | offline | WbD3.vectrans_alone_is_mutex |
| `D3-VEC-SPLITK` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `enableVecTransFlag && !tilingRunInfo_.enableSplitK` | vecTrans + splitK -> 允许（条件互斥的另一侧） | offline | WbD3.vectrans_with_splitk_is_allowed |
| `D3-FULLLOAD` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `tilingRunInfo_.enableFullLoadTiling` | fullLoad -> 不切 | offline | UT-U2.m1_to_m10_matrix |
| `D3-C04` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `tilingRunInfo_.enableC04Flag` | C04 -> 不切 | offline | WbD3.c04_mutex |
| `D3-SPLITKERNEL` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `tilingRunInfo_.enableSplitKernelFlag` | enableSplitKernelFlag -> 不切（M-1） | offline | UT-U2.m1_to_m10_matrix |
| `D3-KSMODE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `kernelSplitMode_ != TPL_NO_SPLIT_KERNEL` | kernelSplitMode != 0 -> 不切（M-1） | offline | UT-U2.m1_to_m10_matrix; L1-B-01 |
| `D3-FUSE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `IsSocVersionFuse(context_)` | Fuse SoC -> 不切 | offline | UT-U3.soc_dual_condition |
| `D3-OPTYPE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `opType_ != optiling::OpTypeV2::kConv3DBackpropInputV2` | 非 dx opType -> 不切 | offline | UT-U3.optype_gate |
| `D3-GROUPENL` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `groupConvMode_ != TILING_GROUP_MODE_ORIGIN` | ENLARGE group mode -> 不切（M-7） | offline | UT-U2.m1_to_m10_matrix |
| `D3-LOCALW` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `enableLocalWSplit_` | localW split -> 不切（M-10） | offline | UT-U2.m1_to_m10_matrix |
| `D3-SMALLKERNEL` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `loadB1Condition_ == ENABLE_SMALL_KERNEL` | small-kernel 模板 -> 不切（M-11） | offline | UT-U2.m1_to_m10_matrix |
| `D3-YNULL` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `yDesc == nullptr` | 输出 desc 缺失 -> 不切 | static | 源码防御分支；tiling 上下文恒有 y desc（防御分支） |
| `D3-INT8` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `yDesc->GetDataType() == ge::DT_INT8` | INT8 y -> 不切 | offline | WbD3.int8_output_mutex |
| `D3-BIAS` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `hasBiasFlag_` | bias -> 不切（epilogue 逐块一次） | offline | WbD3.bias_mutex |
| `D3-RELU` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `runInfo_.enRelu0 != 0 || runInfo_.enRelu1 != 0` | relu0/relu1 -> 不切 | offline | WbD3.relu1_mutex; UT-U2.m1_to_m10_matrix |

## GEO：几何与 group 门槛

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `GEO-ZERO` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `batch == 0 || group == 0 || din == 0` | 几何量任一为 0 -> 不切 | static | 源码防御；前序 shape 校验保证（防御分支） |
| `GEO-DIN` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `singleCoreDin != 1` | singleCoreDin != 1 -> 不切（M-12） | offline | WbGeo.single_core_din_not_one_rejected |
| `GEO-CIN` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `cinAll % cinG != 0` | group>1 && cin%cinG != 0 -> 不切（M-13） | offline | WbGroup.cin_not_divisible_rejected |
| `GEO-COUT` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `coutAll % group != 0` | group>1 && cout%group != 0 -> 不切（M-13） | offline | WbGroup.cout_not_divisible_rejected |
| `GEO-GROUPOK` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `coutAll % group != 0` | group>1 且可整除 -> 允许（M-6） | offline | WbGroup.group_divisible_is_allowed |
| `GEO-CORENUM` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `coreNum < 4` | coreNum < 4 -> 不切 | offline | WbGeo.core_num_lt4_rejected |

## D4-D6：类判定 / 切片 / UB / 代价模型

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `D4-U` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `totalCnt <= coreNum / 2` | U 类：kSplitReq=coreNum/totalCnt | offline | UT-U2.d4_class_boundary |
| `D4-T` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `r == 0 || coreNum / r < 2` | T 类结构门与 r 解码 | offline | UT-U2.d4_class_boundary |
| `D4-KSPLITREQ` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `kSplitReq < 2` | kSplitReq < 2 -> 不切 | unreachable | D4-U/D4-T 已保证 >=2（防御分支） |
| `D5-COUT` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `coutG / c0 < 2` | coutG/c0 < 2 -> 不切 | offline | UT-U2.d5_slice_legality |
| `D5-SLICE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `CeilAlign(Ops::Base::CeilDiv(coutG, kSplitReq)` | sliceCout c0 对齐 + kSplit=CeilDiv(coutG, sliceCout) | offline | UT-U2.d5_slice_legality |
| `D5-KSPLIT2` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `kSplit < 2` | kSplit < 2 -> 不切 | unreachable | D5-COUT 后 coutG>=2c0，对齐后 kSplit>=2（防御分支） |
| `UB-BUDGET` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `ub-budget reject` | AIV 归约 UB 预算校验（host 保守口径） | static | CoresplitKernelLayout.redseg_budget_and_nseg; VB-CG1-fp16（kernel 侧同式由 kernel-model 覆盖） |
| `D6-U` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `estGain < 0.13` | D6 estGain<0.13 -> 不切（U/T 共用） | offline | UT-U2.d6_estgain_threshold; WbMeasure.c_u6_estgain_model |

## D5B-D5P：D5b 物理核数 / D5' 语义门 / D5'' AI 门

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `D5B` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `d5b reject` | totalCnt*kSplit > coreNum -> 不切（barrier 跨波次） | offline | UT-U2.d4_class_boundary |
| `D5P-MODE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `v1.5：coreK 替代 splitK 只对 U 类开放` | mode != U -> 不切（T 类全部 reject=d5p） | offline | UT-U1.l2_16_boundary_measured; WbMeasure.round2_target_fields |
| `D5P-SLICEK` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `d5p reject` | sliceCout*hkWk > 32768 -> 不切 | offline | UT-U2.d4_class_boundary |
| `D5PP-AI` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `ai-gate reject` | AI=macs/flow < 282 -> 不切（全部现网 shape） | offline | UT-U1.u_class_matches_model; UT-U2.d4_class_boundary（AI 实测 5.2~56.9 < 282；26 条 U/部分 T 由该门拒） |

## D7-D8：workspace 双门 / 落值 / 回退

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `D7-WSPK` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `wspK > MAX_USR_WSP_BYTES` | wspK > 64MB -> 不切 | offline | UT-U2.d7_workspace_budget_gate; UT-U1.d7_budget_gate_reverts_on_mock_l0c |
| `D7-BASE` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `CalcUsrWorkspaceSizeWithoutCoreKSplit` | 64MB 门只约束新增 wspK；基线 Wv/Ws' 不计入 | offline | WbD7.base_usr_over_64mb_still_splits_when_wspk_small |
| `D7-TOTAL` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `totalCand > MAX_USR_WSP_TOTAL_BYTES` | usr 总申报 > 256MB -> gate2 回退 | offline | UT-U1.d7b_total_workspace_gate_reverts |
| `D7-ROLLBACK` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `void Conv3DDXV2InnerProductTiling::RollbackCoreKSplit` | 回退只清 8 字段 + wspOffset，不动 baseM/baseN/key | offline | UT-U1.d7b_total_workspace_gate_reverts |
| `D8` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `plan.enabled = true` | D8 落值 mode/kSplit/rounds=1/used/tail/slice/wspBytes | offline | UT-U2.d4_class_boundary; UT-U2.d5_slice_legality |

## WS：workspace 分区 / 启动

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `WS-U` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `skipSplitKRegion` | U 类跳过原 splitK 区（Ws'=0） | offline | WbWorkspace.u_class_skips_splitk_region_offset_zero |
| `WS-T` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `skipSplitKRegion` | T 类保留原 splitK 区 | offline | WbWorkspace.t_class_keeps_splitk_region |
| `WS-VEC` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `CalcSplitKUsrWorkspaceSize` | Wv 位于 K 切片区之前并计入 offset | offline | WbWorkspace.fp32_vectrans_offset_is_wv |
| `WS-OFFSET` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `tilingData_.set_coreKSplitWspOffset(offset)` | offset=CeilAlign(usrBase,512)，total=sys+offset+wspK | offline | WbWorkspace.*; UT-U1.d7b_total_workspace_gate_reverts |
| `WS-ABS` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `kSplitWspGm_.SetGlobalBuffer` | kSplitWspGm_ 取未偏移 usrWsp 作绝对基址 | kernel-model | CoresplitKernelLayout.slice_stride_and_base_are_4byte_aligned_and_disjoint |
| `BD` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `context_->SetBlockDim` | SetBlockDim=usedCore（切K）否则 coreNum | offline | WbBlockDim.blockdim_equals_usedcore_when_split |
| `MAIN-GUARD` | `op_kernel/arch35/conv3d_backprop_input_v2_arch35.h` :: `tilingData.enableCoreKSplit != 0` | 无 workspace 且切K开启 -> 入口直接 return | static | 入口防御；tiling 已申报 workspace |

## TK：tilingkey / 模板

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `TK-101` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2InnerProductTiling` | 切K唯一落点模板 101 | static | tilingkey_matrix.py; WbMeasure.inj_shape_keys |
| `TK-99` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_shape_tiling.cpp` :: `REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallShapeTiling` | kValue<=32768 -> 模板 99 接管，切K判定不执行 | offline | WB-13 |
| `TK-98` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.cpp` :: `REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2KernelSplitTiling` | 98 kernel_split（D3 互斥） | offline | L0-R-03/05/12/14/15; L1-B-01 |
| `TK-96-97-100` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_kernel_tiling.cpp` :: `REGISTER_TILING_TEMPLATE` | 96/97/100 模板（D3 互斥，无 ST 可达） | unreachable | D3-SMALLKERNEL/D3-SPLITKERNEL/D3-FULLLOAD（非覆盖缺口） |
| `TK-NOKEY` | `op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp` :: `GET_TPL_TILING_KEY(loadB2Condition_, 0, groupConvMode_, true, keyLoadB1)` | coreK 不是 tilingKey 分量（不新增/不漂移 key） | static | tilingkey_matrix.py |

## K-PHASE：U/T 相与尾轮调度

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `K-PHASE-U` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `coreKSplitMode_ == CORE_KSPLIT_MODE_U` | U 类只跑 CoreKSplitPhase，b=blockIdx/kSplit | kernel-model | CoresplitKernelPhase.u_phase_covers_every_block_exactly_once |
| `K-PHASE-T` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `laneActive = (t < static_cast<uint64_t>(this->coreKSplitTailBlocks_))` | T 类先主轮整K再尾轮切片相；t>=r 空闲 | kernel-model | CoresplitKernelPhase.t_phase_main_round_and_tail_partition_total |
| `K-TAILSUP` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `this->tailCnt_ = 0` | 切K抑制基线尾轮、重算 calRound | kernel-model | CoresplitKernelPhase.tailcnt_suppressed_and_usedcore_overridden |
| `K-TAILSLICE` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `ctx.isTailSlice_ = 1` | isTailSlice_ 仅 laneActive 分支置 1 | kernel-model | CoresplitKernelPhase.tail_slice_and_lane_active_combinations |
| `K-IDLE` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `args.idle = (!args.laneActive) || (args.rowCnt == 0U)` | 空闲 lane 不搬不算但仍执行唯一 barrier | kernel-model | CoresplitKernelPhase.tail_slice_and_lane_active_combinations; CoresplitReduceUt.barrier_count_per_lane |
| `K-HANDOFF` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_FIX>` | AIC 对每个 lane（含 idle）各发 2 次 mode4 handoff | kernel-model | CoresplitReduceUt.aic_handoff_independent_of_lane_active |
| `K-ITERGATE` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `enableCoreKSplit_ && self->ctx.isTailSlice_` | IterateAll 相门：切K且 isTailSlice_ -> CalcCoreKSplit_ | kernel-model | CoresplitKernelPhase.iterate_all_dispatch_gate |
| `K-DISPATCH` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `if (this->enableCoreKSplit_ != 0)` | CalBasicBlock：coreK off->基线；U->切片；T->主轮+切片 | kernel-model | CoresplitKernelPhase.calbasicblock_dispatch |

## K-RED：单轮行段归约 / barrier / 写 y

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `K-RED-AIV` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `if ASCEND_IS_AIV_SCALAR` | 归约仅 AIV scalar 进入（AIC 只 handoff） | kernel-model | CoresplitReduceUt.bounded_tree_covers_all_slices |
| `K-BARRIER` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `CoreKSplitBarrier<Intf>(self)` | v1.4：每次 launch 恒 1 次 mode0 全 AIV barrier（含 idle） | kernel-model | CoresplitReduceUt.barrier_count_per_lane |
| `K-ROWSEG` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `CoreKSplitReadRowSeg<Intf>` | laneIdx=kIdx*2+subBlock 行段认领，rowLo/rowCnt 推导 | kernel-model | CoresplitKernelLayout.read_write_seg_params_both_layouts |
| `K-ASCEND` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `for (uint32_t s = 0; s < kSplit; ++s)` | 片升序 0..kSplit-1 串行读 + fp32 Add（确定性加法次序） | kernel-model | CoresplitKernelLayout.read_write_seg_params_both_layouts; CoresplitReduceUt.bounded_tree_covers_all_slices |
| `K-WRITEY` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `CoreKSplitStoreRowSeg<Intf>` | Cast(CAST_RINT) 后各 lane 只写自己行段（唯一写者） | kernel-model | CoresplitKernelPhase.tail_slice_and_lane_active_combinations |
| `K-IDLE-SKIP` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `if (!args.idle)` | idle lane 跳过搬/算/写，只跑 barrier | kernel-model | CoresplitKernelPhase.tail_slice_and_lane_active_combinations |

## K-SPLIT：enableSplitK 0/1 子路径

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `K-SPLITK1` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `if (self->ctx.enableSplitK_)` | enableSplitK==1：按 kSegment 分段、首段直写其余 atomic | kernel-model | CoresplitKernelSplit.enable_splitk_subpath_segments_and_atomic |
| `K-SPLITK0` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `整片一段` | enableSplitK==0：整片一段、enAtomic=0 | kernel-model | CoresplitKernelSplit.no_splitk_single_segment_path; WB-04 |
| `K-ATOMIC` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c_dispatch.h` :: `self->ctx.enableCoreKSplit_` | enAtomic==1 -> SetAtomicAdd<float>（片内非首段） | kernel-model | CoresplitKernelSplit.enable_splitk_subpath_segments_and_atomic |

## K-EPI：epilogue 抑制与 AIV 早退

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `K-EPI-CAST` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_splitk_cast.h` :: `CastToDstType` | 切K抑制既有 splitK cast 链 | kernel-model | CoresplitKernelEpilogue.four_suppression_sites_when_corek |
| `K-EPI-UB` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_splitk_cast.h` :: `MoveFromUsrSpaceToUbCast` | 切K抑制 workspace->UB cast | kernel-model | CoresplitKernelEpilogue.four_suppression_sites_when_corek |
| `K-EPI-ACC` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_splitk_cast.h` :: `AccumulateSegmentOnWorkspace` | 切K抑制 workspace 累加链 | kernel-model | CoresplitKernelEpilogue.four_suppression_sites_when_corek |
| `K-EPI-WS` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `static __aicore__ inline void CalcInWorkspace` | CalcInWorkspace 切K early return | kernel-model | CoresplitKernelEpilogue.four_suppression_sites_when_corek |
| `K-EPI-VECPOST` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `useUbAccumForSplitK_ && !self->ctx.enableCoreKSplit_` | VecPostProcess 搬出链门 | kernel-model | CoresplitKernelEpilogue.four_suppression_sites_when_corek |
| `K-AIV-EXIT` | `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h` :: `!this->enableCoreKSplit_` | AIV 早退/子块门加入 !enableCoreKSplit_（两 subblock 存活） | kernel-model | CoresplitKernelEpilogue.aiv_early_exit_released_by_corek |
| `K-UBINIT` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_ub_init.h` :: `self->ctx.enableCoreKSplit_` | 切K时 acc/peer/store 按 chunkM 缩容 | kernel-model | CoresplitKernelLayout.redseg_budget_and_nseg |

## K-LAYOUT：切片布局（NCDHW/NDHWC）

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `K-LAYOUT-NCDHW` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c.h` :: `self->ctx.kSplitSliceM_` | NCDHW 切片 [n][m]：nStride=sliceM, mStride=1 | kernel-model | CoresplitKernelLayout.ncdhw_slice_offsets_are_bijective |
| `K-LAYOUT-NDHWC` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c.h` :: `Convolution3DBackprop::CubeFormat::NDHWC` | NDHWC 切片 [m][n]：nStride=1, mStride=singleCoreCin | kernel-model | CoresplitKernelLayout.ndhwc_slice_offsets_are_bijective; WB-07 |
| `K-READSHAPE` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `CoreKSplitReadRowSeg` | 读段 ext params：NCDHW blockCount=sCin / NDHWC 连续 | kernel-model | CoresplitKernelLayout.read_write_seg_params_both_layouts |
| `K-YNDHWC` | `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h` :: `self->ctx.tiling_->cin` | NDHWC 写 y 的 m 步长是整通道 cin | kernel-model | CoresplitKernelLayout.storeout_y_address_uses_full_cin_on_ndhwc |
| `K-CHUNKM` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `InitCoreKSplitParams` | chunkM = AlignUp(DivCeil(sliceM, 2*kSplit), 8)，按 perElemBytes=(8+sizeof(DstT)) 与 UB(总UB-16KB)/2 反算兜底（kSplitChunkM_ 派生式） | kernel-model | InitCoreKSplitParams::kSplitChunkM_ 派生式（源码锚点） |
| `K-SLICESTRIDE` | `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h` :: `kSplitSliceStride_` | sliceM 8 对齐、sliceBytes 512 对齐、stride=bytes/4 | kernel-model | CoresplitKernelLayout.slice_stride_and_base_are_4byte_aligned_and_disjoint |

## INJ：验证构建（VB，设备侧切K证据）+ 可选 INJ 注入

| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |
|---|---|---|---|---|
| `VB-CG1-fp16` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `VB-CG1-fp16` | C-G1 fp16 验证构建切K：enable=1 kSplit=18 rounds=1 usedCore=36 tailBlocks=2 sliceCout=240 wspOffset=0 wspK=9,437,184；V-a~V-f | onboard | VB-CG1-fp16 @ tests/whitebox_cases/VB_EVIDENCE.md; 3.4-联调报告 v5.0 §2（VB-0~VB-7）（VB-1 仅 host KSPLIT_AI_MIN=0；kernel .o 不变；走产品 aclnn 路径） |
| `VB-CG1-bf16` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `VB-CG1-bf16` | C-G1 bf16 验证构建切K（几何同 VB-CG1-fp16） | onboard | VB-CG1-bf16 @ tests/whitebox_cases/VB_EVIDENCE.md; 3.4-联调报告 v5.0 §2（VB-0~VB-7） |
| `VB-CG1b-fp16` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `VB-CG1b-fp16` | CG1b fp16 验证构建切K：kSplit=9/tailBlocks=4/sliceCout=464/wspK=9,437,184 | onboard | VB-CG1b-fp16 @ tests/whitebox_cases/VB_EVIDENCE.md; 3.4-联调报告 v5.0 §2（VB-0~VB-7） |
| `VB-U1B-fp16` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `VB-U1B-fp16` | C-U1B fp16 验证构建切K：kSplit=3/tailBlocks=12/sliceCout=1376/enableSplitK=0/sliceK=12384<=32768/wspK=9,437,184 | onboard | VB-U1B-fp16 @ tests/whitebox_cases/VB_EVIDENCE.md; 3.4-联调报告 v5.0 §2（VB-0~VB-7）（VB-6 恢复后该 shape 因基线 splitK 原生缺陷 LAUNCH FAILED（已在报告登记）） |
| `VB-U2B-fp16` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `VB-U2B-fp16` | C-U2B fp16 验证构建切K：kSplit=2/usedCore=32/tailBlocks=16/sliceCout=2048/wspK=8,388,608 | onboard | VB-U2B-fp16 @ tests/whitebox_cases/VB_EVIDENCE.md; 3.4-联调报告 v5.0 §2（VB-0~VB-7）（VB-6 恢复后该 shape 因基线 splitK 原生缺陷 LAUNCH FAILED（已在报告登记）） |
| `VB-M-fp16` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `VB-M-fp16` | M 尾块 fp16 验证构建切K：realM=300 lane5 rowCnt=20 readCnt=56 chunkM=56 kSplit=3 wspK=11,059,200 | onboard | VB-M-fp16 @ tests/whitebox_cases/VB_EVIDENCE.md; 3.4-联调报告 v5.0 §2（VB-0~VB-7） |
| `INJ-1` | `tests/st/arch35/coresplit_inject/cases.json` :: `"id": "INJ-1"` | INJ-1 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据 | deprecated | INJ-1 (optional, not evidence); 2.1 §5.5.2 / 3.4 报告 v5.0（降级为可选/不阻断；若修复 MIX 成对调度可再启用） |
| `INJ-2` | `tests/st/arch35/coresplit_inject/cases.json` :: `"id": "INJ-2"` | INJ-2 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据 | deprecated | INJ-2 (optional, not evidence); 2.1 §5.5.2 / 3.4 报告 v5.0（降级为可选/不阻断；若修复 MIX 成对调度可再启用） |
| `INJ-3` | `tests/st/arch35/coresplit_inject/cases.json` :: `"id": "INJ-3"` | INJ-3 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据 | deprecated | INJ-3 (optional, not evidence); 2.1 §5.5.2 / 3.4 报告 v5.0（降级为可选/不阻断；若修复 MIX 成对调度可再启用） |
| `INJ-4` | `tests/st/arch35/coresplit_inject/cases.json` :: `"id": "INJ-4"` | INJ-4 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据 | deprecated | INJ-4 (optional, not evidence); 2.1 §5.5.2 / 3.4 报告 v5.0（降级为可选/不阻断；若修复 MIX 成对调度可再启用） |
| `INJ-5` | `tests/st/arch35/coresplit_inject/cases.json` :: `"id": "INJ-5"` | INJ-5 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据 | deprecated | INJ-5 (optional, not evidence); 2.1 §5.5.2 / 3.4 报告 v5.0（降级为可选/不阻断；若修复 MIX 成对调度可再启用） |
| `INJ-MIX` | `tests/whitebox_cases/VB_EVIDENCE.md` :: `INJ-MIX` | INJ 失败根因：MIX kernel 直调未成对调度 AIV 归约 + 仅补 8 字段不足以驱动最终 kernel；carrier 自身正常（enable=0 直调与产品逐字节一致） | deprecated | 3.4-联调报告 v5.0 §2（INJ 失败记录）（不作为验收证据） |

## 统计

| 维度 | 计数 |
|---|---|
| total | 99 |
| offline_covered | 77 |
| onboard_pending | 6 |
| static | 7 |
| unreachable | 3 |
| deprecated | 6 |

按状态：deprecated=6，kernel-model=31，offline=46，onboard=6，static=7，unreachable=3

按分组：D0-D2=6，D3=15，D4-D6=8，D5B-D5P=4，D7-D8=5，GEO=6，INJ=12，K-EPI=7，K-IDX=1，K-LAYOUT=6，K-PHASE=8，K-RED=6，K-SPLIT=3，TK=5，WS=7

## 与 61 条 ST 的关系（v2.1）

全部 61 条现网 ST 均为 `enableCoreKSplit=0`（AI 门；逐条 reject 见 2.1 §5.4 与 `st/arch35/case_table_streamk.csv`），故 **P4 不适用**；P0 基线逐字节 + P1/P2/P3 适用。
设备侧切 K（`CalcCoreKSplit_` / 归约 / 末步 cast）由 §5.5 的**验证构建（VB）**覆盖：`VB-CG1-fp16/bf16`、`VB-CG1b-fp16`、`VB-U1B-fp16`、`VB-U2B-fp16`（断言 V-a~V-f，证据 `tests/whitebox_cases/VB_EVIDENCE.md` + 3.4 联调报告 v5.0）。INJ 注入集（`tests/st/arch35/coresplit_inject/`）仅保留为可选/降级记录，不作为 CP3/CP4 证据。
