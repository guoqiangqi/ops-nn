=== KERNEL SCOUT REPORT ===

目标平台: Ascend910B(DAV_2201) (910B3) — npu_arch_macro=dav-2201, 无 arch35（flat/legacy 路径）

---

扫描基准线 (Step 1):
  op_kernel/ 文件清单:
    - op_kernel/apply_ftrl.cpp          (kernel 入口, __global__ 模板函数)
    - op_kernel/apply_ftrl.h            (计算类 NsApplyFtrl::ApplyFtrl)
    - op_kernel/apply_ftrl_tiling_data.h
    - op_kernel/apply_ftrl_tiling_key.h (ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL schema)
  TILING_KEY_IS 命中: 1 处，但位于注释 (apply_ftrl_tiling_key.h:36 “TILING_KEY_IS forbidden”)。
  → 真实 TILING_KEY_IS dispatch 计数 = 0。
  本算子刻意不使用 TILING_KEY_IS（DESIGN s3.1 / REQUIREMENTS s8.4），改用 ASCENDC_TPL_ARGS_DECL
  模板参数机制。Step 1 结果=0 触发 Step 4（Pattern F 探测），探测到隐藏 dispatch（ASCENDC_TPL_SEL
  模板参数自动选择），按规则提升为 P0 并回到 Step 2 处理 → 判定为 Pattern D。

  全量总计 (模板参数组合 key): 12 个
  有效（目标平台 910b 可达）: 12 个
  排除（目标平台不可达）: 0 个

Dispatch 模式: D（仅声明模板参数 schema，框架按 host 拼装的 TilingKey 自动选择模板实例；无 if/else-if 链）

---

P0（目标平台可达）:

  - op_kernel/apply_ftrl.cpp
    dispatch 模式: D（ASCENDC_TPL_ARGS_DECL 模板参数 + 框架自动实例化）
    key 数量: 12（= D_T_VAR(3) × PAD_TAIL(2) × HAS_L1(2)）
    架构约束: 无（文件内无 #if __NPU_ARCH__ / ASCEND_VERSION / __CCE_AICORE__ / ORIG_DTYPE，仅含 include guard）

    模板键 schema（apply_ftrl_tiling_key.h:45-67，DECL 顺序 低→高 位拼装）:
      param0 D_T_VAR  (ASCENDC_TPL_DATATYPE, 取自 input0=var): {C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT}  → 3 值
      param1 PAD_TAIL (ASCENDC_TPL_UINT, 8bit, UI_LIST):       {0, 1}                                → 2 值
      param2 HAS_L1   (ASCENDC_TPL_UINT, 8bit, UI_LIST):       {0, 1}                                → 2 值
      ASCENDC_TPL_SEL 三段（按 dtype 分段）枚举全部 3×2×2=12 组合，均声明为可编译/可实例化。

    模板入口: template<typename D_T_VAR, uint32_t PAD_TAIL, uint32_t HAS_L1>
              __global__ __aicore__ void apply_ftrl(...)        (apply_ftrl.cpp:34-46)
    模板实现类: NsApplyFtrl::ApplyFtrl<D_T_VAR, (PAD_TAIL!=0U), (HAS_L1!=0U)>  (apply_ftrl.cpp:42)

    逐条映射（12 组合 → 同一模板类的不同实例；行号指向实例化点 cpp:42）:
      key=(C_DT_FLOAT16, PAD_TAIL=0, HAS_L1=0) → ApplyFtrl<half,        false, false> (行 42)
      key=(C_DT_FLOAT16, PAD_TAIL=0, HAS_L1=1) → ApplyFtrl<half,        false, true > (行 42)  [iter-1 主组合]
      key=(C_DT_FLOAT16, PAD_TAIL=1, HAS_L1=0) → ApplyFtrl<half,        true,  false> (行 42)
      key=(C_DT_FLOAT16, PAD_TAIL=1, HAS_L1=1) → ApplyFtrl<half,        true,  true > (行 42)
      key=(C_DT_BF16,    PAD_TAIL=0, HAS_L1=0) → ApplyFtrl<bfloat16_t,  false, false> (行 42)
      key=(C_DT_BF16,    PAD_TAIL=0, HAS_L1=1) → ApplyFtrl<bfloat16_t,  false, true > (行 42)
      key=(C_DT_BF16,    PAD_TAIL=1, HAS_L1=0) → ApplyFtrl<bfloat16_t,  true,  false> (行 42)
      key=(C_DT_BF16,    PAD_TAIL=1, HAS_L1=1) → ApplyFtrl<bfloat16_t,  true,  true > (行 42)
      key=(C_DT_FLOAT,   PAD_TAIL=0, HAS_L1=0) → ApplyFtrl<float,       false, false> (行 42)
      key=(C_DT_FLOAT,   PAD_TAIL=0, HAS_L1=1) → ApplyFtrl<float,       false, true > (行 42)
      key=(C_DT_FLOAT,   PAD_TAIL=1, HAS_L1=0) → ApplyFtrl<float,       true,  false> (行 42)
      key=(C_DT_FLOAT,   PAD_TAIL=1, HAS_L1=1) → ApplyFtrl<float,       true,  true > (行 42)

    模板参数对内部计算分支的影响（计算类 apply_ftrl.h，模板参数 + 编译期 if constexpr + 运行期 if）:
      · D_T_VAR (→ T):
          - IS_FLOAT = is_same<T,float>     (.h:103)
              if constexpr (IS_FLOAT)  : ReinterpretCast 复用 IN 张量为 fp32 源、Adds 写回    (.h:358, :454)
              if constexpr (!IS_FLOAT) : 额外分配 bf16/fp16→fp32 缓冲并 Cast 进/出            (.h:249, :372, :458)
          - DIRECT_SCALAR = float||half     (.h:106-107)
              if constexpr (DIRECT_SCALAR)  : 标量直接 static_cast<float>(GetValue)            (.h:189)
              if constexpr (!DIRECT_SCALAR) : bf16 标量借道 DataCopyPad+Vector Cast            (.h:262, :191-205)
      · HAS_L1:
          if constexpr (HAS_L1)  : 通用 sign + soft-threshold + gate 路径                       (.h:420)
              内含 运行期 if (l1Scalar_ == 0.0f) : l1==0 快速路径 var=-linear_t/quadratic       (.h:421)
                            else                  : 完整 CompareScalar/Select 门控路径           (.h:425-444)
          else (HAS_L1==0)       : 编译期静态快速路径 var=-linear_t/quadratic（剪除 sign/门控）  (.h:446-449)
      · PAD_TAIL:
          仅作为 TilingKey 判别位 + 预留对齐快路提示；kernel 始终走 DataCopyPad（对齐容忍），
          代码层无 if constexpr(PAD_TAIL) 分支（DESIGN 注释：reserved aligned-only fast-path hint）。
          → PAD_TAIL=0 与 PAD_TAIL=1 在当前实现下计算路径相同（仅 host tiling key 不同）。

    Step 2d 交叉验证计数:
      Step 2 提取条目数 = 12（模板参数组合）。
      Step 1 grep(TILING_KEY_IS) = 1，但为注释；非 dispatch 计数，不可与 12 直接相等。
      差异原因：本算子使用 ASCENDC_TPL_ARGS_DECL 模板参数机制而非 TILING_KEY_IS，grep 基准线对该
      机制不适用；12 来自 ASCENDC_TPL_SEL schema（3×2×2）的确定性枚举，已 Read 验证。无矛盾。

---

排除（目标平台不可达）:
  - 无（op_kernel/ 无 archXX 目录、无 _apt/regbase 文件、无 #if 架构/版本守卫；全部 12 组合 910b 可达）

---

P1（语义常量定义，如需要）:
  - 无需新增 P1 文件。
    D_T_VAR 取值 C_DT_FLOAT16 / C_DT_BF16 / C_DT_FLOAT 为 AscendC 框架数据类型枚举常量
    （来自 ascendc/host_api/tiling/template_argument.h，apply_ftrl_tiling_key.h:43 include），
    非算子本地 #define；按作用域约束不主动探索框架/common 目录。
    PAD_TAIL / HAS_L1 为字面 uint(0/1)，无需常量解析。

---

Pattern F（无 dispatch 的算子）:
  - 不适用。虽 TILING_KEY_IS 真实计数=0，但 Step 4 探测到 ASCENDC_TPL_SEL 隐藏 dispatch，
    已提升为 P0 并按 Pattern D 处理（非单路径 Pattern F）。

---

汇总:
  dispatch_mode: D (ASCENDC_TPL_ARGS_DECL 模板参数自动选择)
  key_count: 12
  key_schema: D_T_VAR(3: FLOAT16/BF16/FLOAT) × PAD_TAIL(2: 0/1) × HAS_L1(2: 0/1)
  excluded_count: 0
  files_p0: [op_kernel/apply_ftrl.cpp (+ 实现 apply_ftrl.h, schema apply_ftrl_tiling_key.h)]
