# scaleAB scale-NZ 部署与迁移指南（quant_batch_matmul_v4 / aclnnQuantMatmulV5）

- **分支**：`feat/qbmm_v4_scaleab_scale_nz`（基线 `feat/qbmm_v4_scaleab_weight_nz_91`）
- **功能**：scaleAB（x1/x2 = E4M3×E4M3，scaleA/scaleB = E8M0）场景下，scaleA/scaleB 支持 **GM 预排 NZ 直传**（GM→L1 点对点搬运，无重排），由双 bit 独立控制（tiling key bit13 = SCALEA_NZ、bit14 = SCALEB_NZ），支持混合布局（scaleA=ND + scaleB=NZ 等 4 种组合）；方案对齐 ops-tensor PR #217（GMM MX scale NZ）
- **用途**：新服务器迁移部署 / 环境重建 / 性能采集前的算子环境准备

## 1. 环境要求

| 项 | 要求 |
|---|---|
| 硬件 | Ascend 950（DAV_3510，arch35） |
| CANN | **必须 9.1.0**（OPP 内置 blaze 的 ZZ→ZZ / NN→NN 直拷路由、tiling key 编码均以 9.1.0 为准，换版本需重新核对） |
| 执行环境 | 容器内执行（本机为 `hrz_dev_910`），禁止宿主机直跑 |
| 环境变量 | `source /usr/local/Ascend/ascend-toolkit/set_env.sh`<br>`source /usr/local/Ascend/cann-9.1.0/share/info/ascendnpu-ir/bin/set_env.sh` |

**不需要 ops-tensor 仓库**：kernel 编译取 CANN 安装目录 OPP 内置 blaze（`$ASCEND_HOME_PATH/opp/.../ascendc/common/blaze`）。L1 侧 scaleA=ZZ / scaleB=NN 为存量行为，GM 侧改为同构 ZZ/NN 后 `CopyGM2L1` 自动路由到点对点直拷（tensor_api `arch/cube/gm_to_l1/routing.h` 已内置 ZZ→ZZ / NN→NN）。

## 2. 迁移三件套

### ① kernel 源码 7 件套（ttk / aclnn JIT 编译取源）

源目录：`matmul/quant_batch_matmul_v4/op_kernel/arch35/`

| 文件 | 作用 |
|---|---|
| `quant_batch_matmul_v4.cpp` | kernel 入口 + E4M3 scaleAB dispatch |
| `quant_batch_matmul_v4_scale_ab_mx_blaze.h` | **scaleAB 核心**，scale-NZ 的 ZZ/NN layout 分支在此 |
| `quant_batch_matmul_v4_te_compat.h` | `asc::te` ↔ `AscendC::Te` API 兼容映射 |
| `quant_batch_matmul_v4_tiling_data_apt.h` | SWAT tiling data 结构 |
| `quant_batch_matmul_v4_tiling_key.h` | tiling key 定义（**bit13 = SCALEA_NZ、bit14 = SCALEB_NZ**） |
| `quant_batch_matmul_v4_vf.h` | VF 辅助 |
| `tool.h` | 工具函数 |

### ② tiling host so（调度必需）

`$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so`（含 SWAT tiling）——从旧机拷贝，或新机 `build.sh` 重打包安装。

### ③ 测试入口（随分支自带）

- case 定义：`tests/st/arch35/ttk_kernel_quant_batch_matmul_v4_st.csv`（含新 case `scaleAB_e4m3_e4m3_scalenz_quant_nz`）
- golden 插件：`tests/assets/qbmmv4_kernel_golden.py`（新 case 依赖其中 `format_transform` 钩子，缺失会 INPUT_GEN_FAILURE）
- golden 依赖：`matmul/common/tests/st/arch35/{matmul_golden_util,matmul_quant_util,numeric_ulp}.py`、`tests/assets/qbmmv4_aclnn_golden.py`、`matmul/quant_batch_matmul_v3/tests/assets/qbmmv3_kernel_golden.py`
- aclnn 模式示例：`examples/arch35/test_aclnn_quant_matmul_v5_f8f8_scaleab_weight_nz.cpp`

## 3. 部署步骤（容器内执行）

```bash
# 0. 变量（REPO 为本分支 clone 路径）
REPO=/home/mxfp8_workspace/ops-nn
SRC=$REPO/matmul/quant_batch_matmul_v4/op_kernel/arch35
CANN=/usr/local/Ascend/cann-9.1.0
FILES="quant_batch_matmul_v4.cpp quant_batch_matmul_v4_scale_ab_mx_blaze.h quant_batch_matmul_v4_te_compat.h quant_batch_matmul_v4_tiling_data_apt.h quant_batch_matmul_v4_tiling_key.h quant_batch_matmul_v4_vf.h tool.h"

# 1. 备份 + 部署到 built-in 与 vendors 两处（ttk 取源 vendors 优先、built-in 兜底）
for DST in \
  $CANN/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/quant_batch_matmul_v4/arch35 \
  $CANN/opp/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/ascendc/quant_batch_matmul_v4/arch35; do
  for f in $FILES; do
    if [ -f "$DST/$f" ] && [ ! -f "$DST/$f.bak_scale_nz" ]; then cp "$DST/$f" "$DST/$f.bak_scale_nz"; fi
    cp "$SRC/$f" "$DST/$f"
  done
done

# 2. tiling so：从旧机 scp 到上述 ② 路径（先备份旧版为 .bak_scale_nz）
#    旧机不可达时：在新机 repo 根目录用 build.sh 重打包并安装 custom_nn .run
```

## 4. 验证（ttk，一次一个 case）

```bash
cd /home/mxfp8_workspace/ops-test-kit
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.1.0/share/info/ascendnpu-ir/bin/set_env.sh
CSV=$REPO/matmul/quant_batch_matmul_v4/tests/st/arch35/ttk_kernel_quant_batch_matmul_v4_st.csv
python3 -m ttk kernel -i $CSV   # 单 case 过滤见 ttk README
```

| case | 类型 | 预期 |
|---|---|---|
| `scaleAB_e4m3_e4m3_scalenz_quant_nz` | 新（scale NZ + weight NZ，m=184 n=3136 k=192） | STATUS: PASS，DYN_GOLD: PASS |
| `scaleAB_e4m3_e4m3_quant_nz_20250416` | 回归（scale ND + weight NZ） | PASS |
| `scaleAB_e4m3_e4m3_quant_nd_400_448_448` | 回归（全 ND） | PASS |

混合布局（scaleA ND + scaleB NZ）同样支持，正确性由受控重放逐位一致验证。

**验收基线**（2026-09-16 实测）：三 case 全 PASS；受控输入下 scaleNZ 与 scaleND 输出**逐位一致**（md5 相同 `00ee9b17…`）。完整审查报告见 `docs/REVIEW.md`。

## 5. 设计速查

- 模板：`RunScaleAbMxBlazeSwat<IS_WEIGHT_NZ, IS_SCALEA_NZ, IS_SCALEB_NZ>`；block mmad 与 tensor API 零改动
- layout：`IS_SCALEA_NZ` → scaleA=`ZZLayoutPtn`、`IS_SCALEB_NZ` → scaleB=`NNLayoutPtn`（`FrameLayoutFormat<..., Int<SCALE_C0=2>>`）；非 NZ 保持原 ScaleAND / ScaleBDN；双 bit 独立、支持混合
- GM 物理排布（host / golden 生成 NZ scale 数据按此）：
  - scaleB NZ：`[n/16][scaleK/2][16][2]`，总长 `scaleKLen × Align16(n)`
  - scaleA NZ：`[m/16][scaleK/2][16][2]`，总长 `Align16(m) × scaleKLen`
  - `scaleKLen = CeilDiv(k, 64) × 2`（恒偶，满足 NN 的 `static_assert(c0Ele==2)`）
  - CSV storage shape：scaleA `(ceil(m/16), scaleKLen/2, 16, 2)`、scaleB `(ceil(n/16), scaleKLen/2, 16, 2)`；尾块 padding 必须分配（建议 0）
- tiling key：`SCALEA_NZ` 占 bit13 / `SCALEB_NZ` 占 bit14，host 分别由 x1Scale/x2Scale storage format 推导；key 示例：双 ND = 273、混合（scaleA ND + scaleB NZ）= 16657、双 NZ = 24849
- asc_lock 修复：scale_ab 头中 blaze include 之前 `#include "c_api/sync/sync.h"`

## 6. 注意事项

1. **流水图限制为架构性**：950 MIX kernel 上板不支持 PipeTimeline / InstrTimeline，换服务器不解决；可采 Task Duration / op 级数据
2. CANN 必须同 9.1.0；换版本需重新验证 ZZ→ZZ / NN→NN 路由（`$ASCEND_HOME_PATH/x86_64-linux/asc/impl/tensor_api/arch/cube/gm_to_l1/routing.h`）与 OPP blaze 基线
3. ttk 编译取源 **vendors 优先**、built-in 兜底，两处都要部署
4. BF16 输出 + (0.001, 0.001) 对 1-ULP 差异天然脆弱（基线固有，详见 REVIEW.md 问题 #1），偶发 FAIL 先换 seed 复核
5. 已知待修（合入上游前）：基类对 scale-NZ 4D shape 放行缺场景门控（REVIEW.md 问题 #2）；aclnn v5 example 端到端未实跑（问题 #4）
6. OPP 备份后缀约定：`.bak_scale_nz`（本次）、`.bak_user_fix`（此前 weight-NZ 部署）；恢复 = 把备份 cp 回原名
