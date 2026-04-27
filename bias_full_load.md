╭─── Claude Code v2.1.119 ─────────────────────────────────────────────────────╮
│                                  │ Tips for getting started                  │
│           Welcome back!          │ Run /init to create a CLAUDE.md file wit… │
│                                  │ ───────────────────────────────────────── │
│              ▐▛███▜▌             │ Recent activity                           │
│             ▝▜█████▛▘            │ No recent activity                        │
│               ▘▘ ▝▝              │                                           │
│                                  │                                           │
│   Opus 4.7 · API Usage Billing   │                                           │
│           ~/lrh/ops-nn           │                                           │
╰──────────────────────────────────────────────────────────────────────────────╯

❯ /model 
  ⎿  Kept model as Opus 4.7 (1M context)

❯ 分析当前分支在conv3d_backprop_input_v2实现的bias累加代码，目前来看只存在bias  
  全载的场景，请你参考fullloadB1和fullloadA1的逻辑，实现bias在L1上全载时驻留    

  Searched for 4 patterns, read 4 files (ctrl+o to expand)

● 我已理解整体上下文。让我快速确认关键点：

  Read 1 file (ctrl+o to expand)

● 我已分析完 bias 加载相关代码。让我先汇总现状再确认方案。

  当前实现分析

  Host tiling (conv3d_backprop_input_v2_base_tiling.cpp:723)：
  isBiasFullLoad_ = biasFullLoadSize <= L1_BIAS_SIZE  (4KB, BT 容量)
                    && (biasFullLoadSize + l1UsedSize <= platformInfo_.l1_size)
  即仅当整份 bias 能塞进 BT（4KB）时，才走 fullLoad 路径。

  Kernel 行为：
  - isBiasFullLoad=1（FullLoadBias，sub_func.h:653）：起始一次性 GM→L1→BT，L1+BT
   双驻留到 IterateAll 结尾。Mmad 通过 biasBTBuf_[curNIdx_*baseN] 偏移取数。
  - isBiasFullLoad=0（LoadBiasToBT，sub_func.h:681）：每个 Iterate 都从 GM→L1→BT
   重新加载 baseN 切片，L1 用完即释放，BT 在 ComputeL0BForTQueData 末尾释放。

  缺失场景（参考 B1/A1 fullload）

  当 biasFullLoadSize > L1_BIAS_SIZE（BT 装不下）但全份 bias 能放进 L1
  时，目前只能退化为每次从 GM 重载，浪费带宽。需要新增"L1 全载驻留 / BT 
  切片重载"模式，类比 isB1FullLoadFlag_：L1 一次载入常驻，每 iter 仅从 L1 切片到
   BT。

  拟实现方案

  新增 tiling 标志 isBiasL1FullLoad（与 isBiasFullLoad 互斥）。

● User answered Claude's questions:
  ⎿  · 是否同时修改 host tiling 让其在合适时机置 isBiasL1FullLoad，并相应扩展 
     InitBiasTque/IterateAll/ComputeBTBias/MmadLocal/L1·BT 释放路径？ → 
     先输出详细设计 (DESIGN)

● 我先写一份详细设计供 review，再决定是否开工。

  DESIGN: conv3d_backprop_input_v2 Bias L1 全载驻留

  1. 背景与动机

  当前 conv3d_backprop_input_v2 的 bias 加载存在两条路径：

  ┌──────────────────┬───────────────────────────┬─────────────┬────────────┐
  │       模式       │         触发条件          │   数据流    │  生命周期  │
  ├──────────────────┼───────────────────────────┼─────────────┼────────────┤
  │                  │ singleCoreCin*sizeof(L0c) │             │ L1 + BT    │
  │ isBiasFullLoad=1 │  ≤ L1_BIAS_SIZE(4KB) 且   │ GM→L1→BT    │ 双驻留至   │
  │                  │ L1 容量足够               │ 一次性整份  │ IterateAll │
  │                  │                           │             │  末尾      │
  ├──────────────────┼───────────────────────────┼─────────────┼────────────┤
  │                  │                           │ 每个        │            │
  │ isBiasFullLoad=0 │ 否则                      │ Iterate 从  │ 单 Iter    │
  │                  │                           │ GM 切片     │ 内即释放   │
  │                  │                           │ baseN→L1→BT │            │
  └──────────────────┴───────────────────────────┴─────────────┴────────────┘

  问题：当 singleCoreCin > L1_BIAS_SIZE/sizeof(L0c)（如 fp32 时 cin>1024）但 L1
  余量足以放下整份 bias 时，bias 必须每次从 GM 重读 baseN 字节，重复
  mIter*nIter*dIter*kIter方向 次，浪费带宽与 MTE2 时间。

  参照已有 isB1FullLoadFlag_ / isA1FullLoadFlag_ 的"L1 驻留 + 每 iter L1→L0/BT
  切片"思路，新增 bias 仅 L1 全载 路径。

  2. 设计目标

  新增第三种模式 isBiasL1FullLoad=1：
  - 起始一次性 GM→L1（整份 singleCoreCin），L1 常驻；
  - 每个 Iterate 中按 baseN 切片从 L1→BT（无 GM 访问）；
  - BT 走 baseN 大小，与现有非全载路径一致；
  - IterateAll 末尾释放 L1。

  3. Tiling 侧改动 (host)

  3.1 新增字段

  conv3d_backprop_input_v2_tiling_data.h TConv3DInputV2Tiling：
  uint8_t isBiasFullLoad   = 1;   // 既有：BT全载（强约束 4KB）
  uint8_t isBiasL1FullLoad = 0;   // 新增：仅L1全载，BT切片
  两者互斥；当 isBiasFullLoad=1 时 isBiasL1FullLoad 必须为 0。同步：
  - conv_backprop_input_tuning_tiling.h 增 TUNING_TILING_DATA_FIELD_DEF(uint8_t,
   isBiasL1FullLoad)；
  - conv3d_backprop_input_v2_common.h l1Params 增 isBiasL1FullLoad = 0；
  - inner_product / base tiling 中赋值。

  3.2 决策时机

  CheckBaseBlockTiling (base_tiling.cpp:701) 与 CalTbeBlockTiling (~840)：

  uint64_t biasFullLoadSize    = singleCoreCin * dtypeByteL0c_;      // 整份
  uint64_t biasNonFullLoadSize = baseN        * dtypeByteL0c_;       // baseN 
  切片

  bool fitBT = biasFullLoadSize <= L1_BIAS_SIZE;
  bool fitL1 = (biasFullLoadSize + l1UsedSize) <= platformInfo_.l1_size;

  if (fitBT && fitL1) {
      isBiasFullLoad_   = 1;  isBiasL1FullLoad_ = 0;
  } else if (fitL1) {                                                // 新分支
      isBiasFullLoad_   = 0;  isBiasL1FullLoad_ = 1;
  } else if ((biasNonFullLoadSize + l1UsedSize) <= L1) {
      isBiasFullLoad_   = 0;  isBiasL1FullLoad_ = 0;
  }

  ▎ 现有 CheckBaseBlockTiling 收缩 stepK 的循环要把 isBiasL1FullLoad_ 
  ▎ 一并纳入"成功 break 条件"。

  3.3 落表

  base_tiling.cpp:1047 区域：
  dxt.isBiasFullLoad   = isBiasFullLoad_;
  dxt.isBiasL1FullLoad = isBiasL1FullLoad_;
  debug 字符串同步。

  4. Kernel 侧改动

  4.1 Buffer 分配 (conv3d_bp_func.h:InitBiasTque)

  当前只对 BT 与 L1 申请同样大小的两个 que。改为：

  if (hasBias) {
      uint32_t biasL1Size = (isBiasFullLoad || isBiasL1FullLoad)
          ? DivCeil(singleCoreCin * sizeof(BiasT), 64) << 6
          : DivCeil(baseN        * sizeof(BiasT), 64) << 6;
      uint32_t biasBTSize = isBiasFullLoad
          ? DivCeil(singleCoreCin * sizeof(BiasT), 64) << 6
          : DivCeil(baseN        * sizeof(BiasT), 64) << 6;
      pipe.InitBuffer(biasL1Que_,  1, biasL1Size);
      pipe.InitBuffer(biasBTQue_, biasBtPbuffer, biasBTSize);   // BT 可考虑 db
  }
  biasBtPbuffer：L1 全载下 BT 仍是按 iter 切换的，可保留 1（与既有 NonFullLoad
  行为一致）；后续若需 db 再扩。

  4.2 IterateAll 入口/出口（conv3d_bp_func.h:893,913）

  // 入口
  if (hasBias) {
      if (tiling_->isBiasFullLoad) {
          FullLoadBias(self);                 // 既有：L1+BT
      } else if (tiling_->isBiasL1FullLoad) {
          FullLoadBiasToL1(self);             // 新增：仅 L1
      }
  }
  // 出口
  if (hasBias) {
      if ASCEND_IS_AIC_SCALAR {
          if (tiling_->isBiasFullLoad) {
              biasL1Que_.FreeTensor(biasL1Buf_);
              biasBTQue_.FreeTensor(biasBTBuf_);
          } else if (tiling_->isBiasL1FullLoad) {
              biasL1Que_.FreeTensor(biasL1Buf_);     // BT 已在每 iter 释放
          }
      }
  }

  4.3 新增 FullLoadBiasToL1（impl/conv_bp_sub_func.h）

  仿 FullLoadBias，但省略 L1→BT 阶段：

  template <class Intf>
  __aicore__ inline void FullLoadBiasToL1(Intf *self) {
      if ASCEND_IS_AIV_SHOULD_RETURN return;
      auto useBiasL1 = biasL1Que_.template AllocTensor<BiasT>();
      uint16_t blockBytes = singleCoreCin_ * sizeof(BiasT);
      DataCopyParams cp(1, blockBytes, 0, 0);
      uint8_t pad = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE /
  sizeof(BiasT) - singleCoreCin_;
      DataCopyPadParams pp(true, 0, pad, 0);
  #ifndef __CCE_KT_TEST__
      DataCopyPad(useBiasL1, biasGlobal_, cp, pp);
  #endif
      biasL1Que_.EnQue(useBiasL1);
      biasL1Buf_ = biasL1Que_.template DeQue<BiasT>();
  }

  4.4 修改 LoadBiasToBT（impl/conv_bp_sub_func.h:681）

  让其在 isBiasL1FullLoad 下跳过 GM→L1，直接从常驻 L1 切片到 BT：

  template <class Intf>
  __aicore__ inline void LoadBiasToBT(Intf *self) {
      if ASCEND_IS_AIV_SHOULD_RETURN return;
      uint32_t btCinSize = min(singleCoreCin_, baseUseN_);
      uint16_t blockBytes = btCinSize * sizeof(BiasT);

      LocalTensor<BiasT> srcL1;
      uint64_t l1Offset = 0;
      if (tiling_->isBiasL1FullLoad) {
          // L1 常驻，直接切片
          srcL1     = biasL1Buf_;
          l1Offset  = curCinStartIdx_ + curNIdx_ * tiling_->baseN;
      } else {
          // 既有路径：GM->L1
          srcL1 = biasL1Que_.template AllocTensor<BiasT>();
          DataCopyParams cp(1, blockBytes, 0, 0);
          uint8_t pad = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE /
  sizeof(BiasT) - btCinSize;
          DataCopyPadParams pp(true, 0, pad, 0);
          uint64_t biasOffset = curCinStartIdx_ + curNIdx_ * tiling_->baseN;
  #ifndef __CCE_KT_TEST__
          DataCopyPad(srcL1, biasGlobal_[biasOffset], cp, pp);
  #endif
          biasL1Que_.EnQue(srcL1);
          biasL1Buf_ = biasL1Que_.template DeQue<BiasT>();
          srcL1 = biasL1Buf_;
      }

      // L1 -> BT
      auto useBT = biasBTQue_.template AllocTensor<L0cT>();
      DataCopyParams cp2(1, DivCeil(blockBytes, 64) << 1, 0, 0);
      DataCopy(useBT, srcL1[l1Offset], cp2);

      if (!tiling_->isBiasL1FullLoad) {
          biasL1Que_.FreeTensor(biasL1Buf_);   // 仅非 L1 全载才释放
      }
      biasBTQue_.EnQue(useBT);
      biasBTBuf_ = biasBTQue_.template DeQue<L0cT>();
  }

  4.5 ComputeBTBias (common_func.h:125)

  将 fast-path 守卫扩展为"两种全载之一就跳过 GM 重载"——但实际只有 isBiasFullLoad
   表示完全跳过 LoadBiasToBT；isBiasL1FullLoad 仍需调 LoadBiasToBT 做
  L1→BT。逻辑保持不变：
  if (tiling_->isBiasFullLoad) return;
  LoadBiasToBT(self);              // L1FullLoad 走分支2

  4.6 BT 释放路径 (common_func.h:182)

  if (!tiling_->isBiasFullLoad) {
      biasBTQue_.FreeTensor(biasBTBuf_);   // L1FullLoad 仍每 iter 释放 BT
  }
  保持原样即可——L1 那侧已在 LoadBiasToBT 里按需跳过释放。

  4.7 Mmad bias 偏移（impl/conv_bp_sub_func.h:63）

  uint64_t biasOffset = self->ctx.tiling_->isBiasFullLoad
      ? (self->ctx.curNIdx_ * self->ctx.tiling_->baseN) : 0;
  不变 —— isBiasL1FullLoad 模式下 BT 装的就是 baseN 切片，offset=0 正确。

  5. 数据流对比

              原 FullLoad(BT)           原 NonFullLoad           新 L1FullLoad
  init        GM→L1(整) →BT(整)         -                        GM→L1(整)
  per-iter    Mmad@BT[curN*baseN]      GM→L1(baseN) →BT
  L1[curN*baseN]→BT
                                        Mmad@BT[0]                Mmad@BT[0]
  free        L1+BT @end                L1每iter, BT @kIter末     BT每iter, L1
  @end

  6. 边界与风险

  1. 多核 singleCoreCin：偏移使用 curCinStartIdx_ + curNIdx_*baseN（与既有
  NonFullLoad 一致），保证多核切 N 时正确。
  2. stepK 循环耗 L1 余量：host 的 stepK 收缩循环必须把 biasFullLoadSize 算入
  l1UsedSize 才能保证 fit；建议在 CheckBaseBlockTiling 选定 isBiasL1FullLoad_
  后再判一次 l1UsedSize+biasFullLoadSize ≤ L1，否则退回 NonFullLoad。
  3. bl1Pbuffer/al1Pbuffer 与 enableFullLoad：bias 的 L1 占用与 A/B 的 L1 双
  buffer 共享 L1；选定 L1FullLoad 时不影响 A/B 的 fullload 判定（A/B fullload
  也会扣减 L1）。host 算 fitL1 时已包含 al1/bl1 双倍开销，无需再改 kernel。
  4. kernel split：本路径只影响 IterateAll 起止（kernel split 走
  IterateAllForKernelSplit 但同样在 IterateAll 函数体内），改动覆盖。
  5. C04/group/quant：bias 处理与上述特性正交，仅改 bias 通路不会破坏。
  6. UT/ST：需新增覆盖 singleCoreCin*4 > 4KB && ≤ L1 的 case（fp32,
  cin=2048~16384）。

  7. 改动清单（最终落地阶段）

  ┌───────────────────────────────────────────────────────┬─────────────────┐
  │                         文件                          │      改动       │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_kernel/.../conv3d_backprop_input_v2_tiling_data.h  │ 新增 isBiasL1Fu │
  │                                                       │ llLoad          │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_host/op_tiling/common/conv_backprop_input_tuning_t │ 新增 tuning     │
  │ iling.h                                               │ field           │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_host/op_tiling/arch35/conv3d_backprop_input_v2_com │ l1Params        │
  │ mon.h                                                 │ 新增字段        │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_host/op_tiling/arch35/conv3d_backprop_input_v2_bas │ 决策与赋值      │
  │ e_tiling.{h,cpp}                                      │                 │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_host/op_tiling/arch35/conv3d_backprop_input_v2_inn │ 字段透传        │
  │ er_product_tiling.cpp                                 │                 │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_kernel/arch35/convolution_3d_backprop/impl/conv_bp │ 新增 FullLoadBi │
  │ _sub_func.h                                           │ asToL1，改造    │
  │                                                       │ LoadBiasToBT    │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ op_kernel/arch35/convolution_3d_backprop/conv3d_bp_fu │ InitBiasTque /  │
  │ nc.h                                                  │ IterateAll      │
  │                                                       │ 入口出口分支    │
  ├───────────────────────────────────────────────────────┼─────────────────┤
  │ tests/ut/op_host/...tiling.cpp                        │ 新增 case       │
  └───────────────────────────────────────────────────────┴─────────────────┘

  8. 不在本次范围

  - BT 双 buffer（biasBtPbuffer>1）；
  - bias dtype 与 L0cT 不一致时的 cast 优化；
  - arch32 路径（仅 arch35 改动）。

  ---
  请 review。确认后我按此实施；如希望先只做 kernel 侧（不动 host），把 host
  决策在后续 PR 完成，也可单独裁剪步骤 4.x。

✻ Cogitated for 6m 29s

❯ 按照当前方案实施                                                              

  Read 5 files (ctrl+o to expand)

● Step 1: Tiling 字段

● Update(conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2
        /conv3d_backprop_input_v2_tiling_data.h)
  ⎿  Added 1 line
      30      uint8_t hf32Flag = 1;
      31      uint8_t initOutputFlag = 1;
      32      uint8_t isBiasFullLoad = 1;
      33 +    uint8_t isBiasL1FullLoad = 0;                              
      34      uint8_t enableVecTrans = 1;
      35      uint8_t enableFullLoad = 0;
      36      uint8_t quantMode = 0;

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_in
        put_tuning_tiling.h)  ⎿  Added 1 line
      80  TUNING_TILING_DATA_FIELD_DEF(uint8_t, enlarge);
      81  TUNING_TILING_DATA_FIELD_DEF(uint8_t, initOutputFlag);
      82  TUNING_TILING_DATA_FIELD_DEF(uint8_t, isBiasFullLoad);
      83 +TUNING_TILING_DATA_FIELD_DEF(uint8_t, isBiasL1FullLoad);       
      84  TUNING_TILING_DATA_FIELD_DEF(uint8_t, enableVecTrans);
      85  TUNING_TILING_DATA_FIELD_DEF(uint8_t, enableFullLoad);
      86  TUNING_TILING_DATA_FIELD_DEF(uint8_t, quantMode);

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_in
        put_tuning_tiling.h)
  ⎿  Added 1 line
      129    FIELD(Conv3DBackpropInputTunerTiling, enlarge),
      130    FIELD(Conv3DBackpropInputTunerTiling, initOutputFlag),
      131    FIELD(Conv3DBackpropInputTunerTiling, isBiasFullLoad),
      132 +  FIELD(Conv3DBackpropInputTunerTiling, isBiasL1FullLoad),    
      133    FIELD(Conv3DBackpropInputTunerTiling, enableVecTrans),
      134    FIELD(Conv3DBackpropInputTunerTiling, enableFullLoad),
      135    FIELD(Conv3DBackpropInputTunerTiling, quantMode),

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_common.h)
  ⎿  Added 1 line
      59      uint32_t stepKb = 1;
      60      uint8_t iterateOrder = 1;
      61      uint8_t isBiasFullLoad = 0;
      62 +    uint8_t isBiasL1FullLoad = 0;                              
      63  };
      64  
      65  struct CoreTilingParams {

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_base_tiling.h)
  ⎿  Added 1 line
      281    NpuArch npuArch_;
      282      int32_t coreNum_ = 1;
      283      int32_t isBiasFullLoad_ = 0;
      284 +    int32_t isBiasL1FullLoad_ = 0;                            
      285      uint32_t singleIterateDk_ = 1;
      286  
      287      int32_t blockSize_ = 16;

● Step 2: Host Tiling 决策

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_base_tiling.cpp)
  ⎿  Added 3 lines, removed 1 line
      721                                    tilingParams.baseN * tilingP
           arams.baseK;
      722          if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2)
            {
      723              isBiasFullLoad_ = biasFullLoadSize <= L1_BIAS_SIZE
            && (biasFullLoadSize + l1UsedSize <= platformInfo_.l1_size);
      724 -            if (isBiasFullLoad_ || (biasNonFullLoadSize + l1Us
          -edSize) <= platformInfo_.l1_size) {                           
      724 +            isBiasL1FullLoad_ = (!isBiasFullLoad_) && (biasFul
          +lLoadSize + l1UsedSize <= platformInfo_.l1_size);             
      725 +            if (isBiasFullLoad_ || isBiasL1FullLoad_ ||       
      726 +                (biasNonFullLoadSize + l1UsedSize) <= platform
          +Info_.l1_size) {                                              
      727                  break;
      728              }
      729          }

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_base_tiling.cpp)
  ⎿  Added 1 line
      846                                static_cast<uint64_t>(tilingPara
           ms.bl1Pbuffer) * dtypeByteL0b_ * tilingParams.stepKb *
      847                                    tilingParams.baseN * tilingP
           arams.baseK;
      848          isBiasFullLoad_ = biasFullLoadSize <= L1_BIAS_SIZE && 
           (biasFullLoadSize + l1UsedSize <= platformInfo_.l1_size);
      849 +        isBiasL1FullLoad_ = (!isBiasFullLoad_) && (biasFullLoa
          +dSize + l1UsedSize <= platformInfo_.l1_size);                 
      850      }
      851  }
      852  

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_base_tiling.cpp)
  ⎿  Added 1 line
      1048      dxt.hf32Flag = runInfo_.hf32_flag;
      1049      dxt.initOutputFlag = runInfo_.initOutputFlag;
      1050      dxt.isBiasFullLoad = isBiasFullLoad_;
      1051 +    dxt.isBiasL1FullLoad = isBiasL1FullLoad_;                
      1052      dxt.singleIterateDk = singleIterateDk_;
      1053      dxt.enRelu = runInfo_.enRelu;
      1054      dxt.quantMode = runInfo_.quantMode;

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_base_tiling.cpp)
  ⎿  Added 1 line
      1099         << " hf32Flag: " << static_cast<uint32_t>(tiling.hf32F
            lag)
      1100         << " initOutputFlag: " << static_cast<uint32_t>(tiling
            .initOutputFlag)
      1101         << " isBiasFullLoad: " << static_cast<uint32_t>(tiling
            .isBiasFullLoad)
      1102 +       << " isBiasL1FullLoad: " << static_cast<uint32_t>(tili
           +ng.isBiasL1FullLoad)                                         
      1103         << " cinG: " << tiling.cinG
      1104         << " coutG: " << tiling.coutG << " cout1: " << tiling.
            cout1 << " cin1: " << tiling.cin1
      1105         << " cout1G: " << tiling.cout1G << " cin1G: " << tilin
            g.cin1G  

● Inner product tiling 透传：

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_inner_product_tiling.cpp)
  ⎿  Added 1 line
      419          dxt.initOutputFlag = runInfo_.initOutputFlag;
      420      }
      421      dxt.isBiasFullLoad = l1Params.isBiasFullLoad;
      422 +    dxt.isBiasL1FullLoad = l1Params.isBiasL1FullLoad;         
      423  }
      424  
      425  void Conv3DDXV2InnerProductTiling::SetTilingData(

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_inner_product_tiling.cpp)
  ⎿  Added 1 line
      585      tilingData_.conv3DDxTiling.enlarge = tunerTiling->enlarge;
      586      tilingData_.conv3DDxTiling.initOutputFlag = tunerTiling->i
           nitOutputFlag;
      587      tilingData_.conv3DDxTiling.isBiasFullLoad = tunerTiling->i
           sBiasFullLoad;
      588 +    tilingData_.conv3DDxTiling.isBiasL1FullLoad = tunerTiling-
          +>isBiasL1FullLoad;                                            
      589      tilingData_.conv3DDxTiling.enableVecTrans = tunerTiling->e
           nableVecTrans;
      590      tilingData_.conv3DDxTiling.enableFullLoad = tunerTiling->e
           nableFullLoad;
      591      tilingData_.conv3DDxTiling.quantMode = tunerTiling->quantM
           ode;

● 现在更新 UpdateIsBiasFullLoad。需检查 InitL1Params 的整体 L1
  大小判断；先看上下文。

  Read 1 file (ctrl+o to expand)

● Update(conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_
        input_v2_inner_product_tiling.cpp)
  ⎿  Added 3 lines, removed 1 line
      911          ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDat
           aType(ge::DT_FLOAT16);
      912      if (runInfo_.dedx_cin * dtypeByteBtBuffer > BT_BUFFER_SIZE
           ) {
      913          l1Params.isBiasFullLoad = 0U;
      914 -        OP_LOGD(opName_, "Bias too big, disable bias full load
          -");                                                           
      914 +        l1Params.isBiasL1FullLoad = 1U;                       
      915 +        OP_LOGD(opName_, "Bias too big for BT, fallback to L1 
          +full load");                                                  
      916      } else {
      917          l1Params.isBiasFullLoad = 1U;
      918 +        l1Params.isBiasL1FullLoad = 0U;                       
      919          OP_LOGD(opName_, "Enable bias full load");
      920      }
      921  }

● Step 3: Kernel sub_func 改造

● Update(conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/
        impl/conv_bp_sub_func.h)
  ⎿  Added 34 lines, removed 2 lines
      678  }
      679  
      680  template <class Intf>
      681 +__aicore__ inline void FullLoadBiasToL1(Intf *self)           
      682 +{                                                             
      683 +    if ASCEND_IS_AIV_SHOULD_RETURN {                          
      684 +        return ;                                              
      685 +    }                                                         
      686 +    // 仅 GM -> L1，BT 在每次 Iter 中按 baseN 切片重载        
      687 +    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.bi
          +asL1Que_.template AllocTensor<typename Intf::BiasT>();        
      688 +    uint16_t blockBytes = self->ctx.singleShapeCin_ * sizeof(t
          +ypename Intf::BiasT);                                         
      689 +    DataCopyParams dataCopyParams(1, blockBytes, 0, 0);       
      690 +    uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) *
          + ONE_BLK_SIZE / sizeof(typename Intf::BiasT) -                
      691 +        self->ctx.singleShapeCin_;                            
      692 +    DataCopyPadParams padParams(true, 0, rightPadding, 0);    
      693 +#ifndef __CCE_KT_TEST__                                       
      694 +    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.bia
          +sGlobal_, dataCopyParams, padParams);                         
      695 +#endif                                                        
      696 +    self->ctx.biasL1Que_.EnQue(useBiasL1);                    
      697 +    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue
          +<typename Intf::BiasT>();                                     
      698 +}                                                             
      699 +                                                              
      700 +template <class Intf>                                         
      701  __aicore__ inline void LoadBiasToBT(Intf *self)
      702  {
      703      if ASCEND_IS_AIV_SHOULD_RETURN {
      704          return ;
      705      }
      706      uint32_t btCinSize = self->ctx.singleShapeCin_ < self->ctx
           .baseUseN_ ? self->ctx.singleShapeCin_ : self->ctx.baseUseN_;
      687 -    // GM -> L1                                               
      688 -    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.bi
          -asL1Que_.template AllocTensor<typename Intf::BiasT>();        
      707      uint16_t blockBytes = btCinSize  * sizeof(typename Intf::B
           iasT);
      708      DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
      709 +                                                              
      710 +    if (self->ctx.tiling_->isBiasL1FullLoad) {                
      711 +        // L1 已常驻，仅做 L1 -> BT 切片                      
      712 +        LocalTensor<typename Intf::L0cT> useBT = self->ctx.bia
          +sBTQue_.template AllocTensor<typename Intf::L0cT>();          
      713 +        dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1
          +;                                                             
      714 +        uint64_t l1Offset = self->ctx.curNIdx_ * self->ctx.til
          +ing_->baseN;                                                  
      715 +        DataCopy(useBT, self->ctx.biasL1Buf_[l1Offset], dataCo
          +pyParams);                                                    
      716 +        self->ctx.biasBTQue_.EnQue(useBT);                    
      717 +        self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template D
          +eQue<typename Intf::L0cT>();                                  
      718 +        return;                                               
      719 +    }                                                         
      720 +                                                              
      721 +    // GM -> L1                                               
      722 +    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.bi
          +asL1Que_.template AllocTensor<typename Intf::BiasT>();        
      723      uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) *
            ONE_BLK_SIZE / sizeof(typename Intf::BiasT) - btCinSize;
      724      DataCopyPadParams padParams(true, 0, rightPadding, 0);
      725      uint64_t biasOffset = self->ctx.curCinStartIdx_ + self->ct
           x.curNIdx_ * self->ctx.tiling_->baseN;

● Step 4: conv3d_bp_func.h
● Update(conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/
        conv3d_bp_func.h)
  ⎿  Added 8 lines, removed 3 lines
      384  {
      385      if (self->ctx.hasBias) {
      386          // 64: BT Buffer 需要64B对齐，加63后右移6位代替乘64
      387 -        uint32_t biasSize = self->ctx.tiling_->isBiasFullLoad 
      387 +        // L1: bias 全载（BT 全载 或 仅 L1 全载）时按 singleCo
          +reCin 分配，否则按 baseN 分配                                 
      388 +        uint32_t biasL1Size = (self->ctx.tiling_->isBiasFullLo
          +ad || self->ctx.tiling_->isBiasL1FullLoad)                    
      389                                  ? (DivCeil(self->ctx.tiling_->
           singleCoreCin * sizeof(typename Intf::BiasT), 64) << 6)
      390                                  : (DivCeil(self->ctx.tiling_->
           baseN * sizeof(typename Intf::BiasT), 64) << 6);
      390 -        self->ctx.pipe_.InitBuffer(self->ctx.biasL1Que_, 1, bi
          -asSize);                                                      
      391 -        self->ctx.pipe_.InitBuffer(self->ctx.biasBTQue_, 1, bi
          -asSize);                                                      
      391 +        // BT: 仅 BT 全载时整份分配，其余（含 L1 全载）按 base
          +N 分配                                                        
      392 +        uint32_t biasBTSize = self->ctx.tiling_->isBiasFullLoa
          +d                                                             
      393 +                                ? (DivCeil(self->ctx.tiling_->
          +singleCoreCin * sizeof(typename Intf::BiasT), 64) << 6)       
      394 +                                : (DivCeil(self->ctx.tiling_->
          +baseN * sizeof(typename Intf::BiasT), 64) << 6);              
      395 +        self->ctx.pipe_.InitBuffer(self->ctx.biasL1Que_, 1, bi
          +asL1Size);                                                    
      396 +        self->ctx.pipe_.InitBuffer(self->ctx.biasBTQue_, 1, bi
          +asBTSize);                                                    
      397      }
      398  }
      399  

● IterateAll 入口/出口：

● Update(conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/
        conv3d_bp_func.h)
  ⎿  Added 2 lines
      897      {
      898          if (self->ctx.tiling_->isBiasFullLoad && self->ctx.has
           Bias) {
      899              Convolution3DBackpropFunc::FullLoadBias<Intf>(self
           );
      900 +        } else if (self->ctx.tiling_->isBiasL1FullLoad && self
          +->ctx.hasBias) {                                              
      901 +            Convolution3DBackpropFunc::FullLoadBiasToL1<Intf>(
          +self);                                                        
      902          }
      903          if constexpr (Intf::Config::fType::format != Convoluti
           on3DBackprop::CubeFormat::UNSUPPORT) {
      904              if (self->ctx.tiling_->quantMode == static_cast<ui
           nt8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {

● Update(conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/
        conv3d_bp_func.h)
  ⎿  Added 5 lines
      922                  self->ctx.biasL1Que_.FreeTensor(self->ctx.bias
           L1Buf_);
      923                  self->ctx.biasBTQue_.FreeTensor(self->ctx.bias
           BTBuf_);
      924              }
      925 +        } else if (self->ctx.tiling_->isBiasL1FullLoad && self
          +->ctx.hasBias) {                                              
      926 +            // L1 全载：BT 已在 ComputeL0BForTQueData 中按 ite
          +r 释放，仅释放常驻 L1                                         
      927 +            if ASCEND_IS_AIC_SCALAR {                         
      928 +                self->ctx.biasL1Que_.FreeTensor(self->ctx.bias
          +L1Buf_);                                                      
      929 +            }                                                 
      930          }
      931  
      932          if (Intf::Config::fType::format != Convolution3DBackpr
           op::CubeFormat::UNSUPPORT &&

● 现在需要确认 common_func.h 中 BT 释放点不会受 L1 全载影响。看
  ComputeL0BForTQueData：

  行 178-185：
  if (l0bKIdx == curStepKb - 1) && (...) {
      ...
      biasL1Que_.FreeTensor(cacheB1Buf_);   // <- 这是 B1 不是 bias
      if (!isBiasFullLoad) {
          biasBTQue_.FreeTensor(biasBTBuf_);
      }
  }

  isBiasL1FullLoad 时 !isBiasFullLoad=true，会释放 BT —— 这是我们想要的。✅

  但需注意：在 LoadBiasToBT 中，isBiasL1FullLoad 路径不会调用
  biasL1Que_.AllocTensor，但 ComputeBTBias 每个 kIter 都会调
  LoadBiasToBT，每次只是 L1→BT 切片。computeBiasOnce 控制只在第一次 mmad 用
  BT，所以重复切片其实没用——但调用流程已被现有非全载路径走通，且 BT 每 iter
  释放一次。

  但有个问题：ComputeBTBias 在每个 kIter 都调用一次 LoadBiasToBT，每次都 alloc
  一个新 BT。在非全载场景下，BT 在 ComputeL0BForTQueData(l0bKIdx == curStepKb-1)
   时被 free。kIter 是按 curStepKb 划分的，每隔 curStepKb
  次释放一次BT，但中间又会被 alloc curStepKb 次? 让我重看：

  Read 1 file (ctrl+o to expand)

● 我新版本 LoadBiasToBT 在 isBiasL1FullLoad
  分支的调用频率与原非全载路径一致，沿用同样的 EnQue/DeQue 节奏，符合现有 que
  深度=1 的契约。

  Step 5: 编译

  Listed 1 directory (ctrl+o to expand)

● Bash(cd /home/sls/lrh/ops-nn/conv/conv3d_backprop_input_v2/tests/ut/op_host &&
       ls; cat CMakeLists.txt 2>/dev/null | head -20)
  ⎿  CMakeLists.txt
     test_conv3d_backprop_input_v2_arch35_tiling.cpp
     test_conv3d_backprop_input_v2_infershape.cpp
     … +16 lines (ctrl+o to expand)

● Bash(cd /home/sls/lrh/ops-nn && cat build.sh | head -30)
  ⎿  #!/bin/bash
     # Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
     # This program is free software, you can redistribute it and/or modify
     … +25 lines (ctrl+o to expand)

● Bash(bash build.sh --ops=conv3d_backprop_input_v2 --soc=ascend950 --ophost
      --opkernel 2>&1 | tail -80)
  ⎿  Interrupted · What should Claude do instead?