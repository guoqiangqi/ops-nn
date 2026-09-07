# 穿刺汇总（PROBE_SUMMARY）

## 迭代一

| 任务 | 状态 | 重试次数 |
|------|------|----------|
| probe_p2_fp32_fullaxis | ✅ | 0 |
| probe_p2_fp16_inner_axis | ✅ | 0 |

## 迭代二

| 任务 | 状态 | 重试次数 |
|------|------|----------|
| probe_p0_bf16 | ✅ | 0 |
| probe_pinf_bf16 | ✅ | 0 |
| probe_pninf_bf16 | ✅ | 0 |
| probe_pother_negp_bf16 | ✅ | 0 |
| probe_geir_dyn | ✅ | 3（一次工具中断+一次子代理空返回，主 Agent 接管完成） |

> 由主 Agent 汇总维护（穿刺任务并行执行，各自维护 RESULT.md，避免并发写冲突）。

## 迭代二关键结论（传导迭代三/主线）

0. **GEIR 正式通路 = vendor 通道**（probe_geir_dyn 确立）：custom staging（ASCEND_CUSTOM_OPP_PATH + 平铺 liboptiling.so）只通 TTK kernel 模式，GE 图编译需 `build_deploy.sh --pkg` 正规 vendor 部署（$CANN/opp/vendors/config.ini 登记 load_priority=custom_nn + opp/vendors/custom_nn 软链 + **unset ASCEND_CUSTOM_OPP_PATH**，环境脚本 tmp/ttk_env_vendor.sh）。GEIR 样例（迭代三）与 ST 一律走此通路；显式构图模板 = probe_geir_dyn/src/test_geir_lp_norm_reduce_dyn.cpp。geir 8/8 双腿 PASS + 显式矩阵 16/16 + 动静 bitwise 一致。
1. bf16 直接 `Dag<bfloat16_t,float,bfloat16_t>` 实例化编译运行通过（probe_p0/pinf/pninf/pother 四穿刺实测，DESIGN_PREP 风险 #1 完全闭环）
2. P0 计数 bf16 输出 ≤256 精确 bitwise；>256 受 7-bit 尾数 RINT 限制（dtype 固有，ST 口径沿用）
3. P_INF/P_NINF bf16 升精度 9/9、8/8 bitwise 精确；空 Tensor±inf 检查函数 15/15（决议 Option 2 口径）；sum 类空输入→bf16 0.0 NPU 实测
4. P_OTHER 负 p：Σ|x|⁻¹ 精确、含 0 元素→+inf 不报错、p=4 正确；Power tmpBuffer reservedNode=3，UB 预算 37%；p 为运行期 tiling 字段，同一 binary 承载 p=-1 与 p=4（主线无需按 p 细分）
5. `adv_api/math/power_tiling.h` 在 bisheng ASC 混合 TU 可用（扩展 prelude 方案）

## 迭代一关键结论（传导迭代二）

1. 框架接入方式已验证：`ReduceSch<REDUCE_TPL_VALUE, P2Dag>` + AR normal tiling 字段构造可复用主线（probe_p2_fp32_fullaxis）
2. bisheng ASC（`__vector__` 直调）编译 atvoss 需要 prelude 头方案：`#define __CCE_AICORE__ 3510` + `MicroAPI = Reg` 别名（probe_p2_fp32_fullaxis 的 `lp_norm_reduce_probe_prelude.h`）
3. atvoss 头与 ccec `<<<>>>` 混编不兼容 → 两阶段编译（`--aicore-only` + host 手动 `aclrtBinaryLoadFromData` 启动）（probe_p2_fp16_inner_axis）
4. 本机默认 ASCEND_HOME_PATH 指向系统 cann-9.1.0，run 脚本必须显式 source 本工作目录 CANN（Ascend/cann/set_env.sh）
5. AR pattern 尾轴归约（axes=[-1]）bitwise 精确，负轴归一正确，确定性复现通过
