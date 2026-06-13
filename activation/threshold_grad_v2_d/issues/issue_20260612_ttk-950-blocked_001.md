# Issue: TTK 950 全量重跑 BLOCKED — 重装后 kernel-config 仅剩 _apt 别名，全部用例段错误

## 现象
- 全量 137 用例（129 功能 + 8 异常）TTK 执行：**0 通过 / 0 失败 / 全部段错误（rc=139）**
- 段错误位置：tbe AiCore op-build 阶段（`Setting soc version Ascend950PR_9579` → `tune_all_op is False` 后 SIGSEGV）
- thr=0 与 thr≠0 用例均崩溃，与算法无关，为环境/打包级故障

## 根因
重装的 ascend950 自定义包 kernel-config 仅保留 `_apt` 别名，缺失基础别名：
- 安装后: `op_impl/.../kernel/config/ascend950/{threshold_grad_v2_d_apt.json, binary_info_config.json}`
- 旧好包(06-04): 同时有 `threshold_grad_v2_d_apt.json` 与 `threshold_grad_v_2_d.json`
- dynamic 仅 `threshold_grad_v2_d_apt.py`，无静态 impl
- 缺基础 config，aclnn 无法绑定预编 kernel → 回退 JIT → 段错误

## 复现
```
cd /workspace/ops-test-kit
export TTK_DISABLE_BUILTIN=0
bash run.sh aclnn -i .../aclnnThresholdBackward_ttk.csv -o /tmp/o.csv --ti=0
# → Segmentation fault (core dumped)
```

## 锁定状态
- 双千双万容差不变 (rtol1e-3+atol1e-4 fp32/fp16, bf16 4e-3, int 精确)
- CSV 格式 OK（129 解析正常），libcust_opapi.so 已重装(23:53)，LD_LIBRARY_PATH 前置
- 内存 708G 充足，非 OOM；设备 Ascend950PR_9579 健康

## 修复方向（需开发侧）
1. 打包 def-config 同时产出基础别名 config，与 _apt 共存（对齐 06-04 好包）
2. 或修正 binary_info_config / aclnn 调度名，避免 JIT 回退
3. 重装后单例冒烟通过再批跑 137
