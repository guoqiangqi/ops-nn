# M=1 专项调研（950PR，2026-09-17）

这是 update v4 后的独立实验，生产 tiling/kernel 未修改。实验不能替代 v4 的 583 例结果。

- `gemv_experimental.patch`：ops-tensor 的 MX GEMV 原型。只用于 NZ、无 bias、M=1、K64 对齐；包含 A 连续搬运、scaleA 分段对齐及 MX GEMV trait。当前已测输出类型为 bf16。
- `n64_diagnostic_only.patch`：ops-nn 中仅对 MAIN01 强制手工候选，用正常 API 复核性能。**诊断补丁，不是可合入的 shape map 或生产选择器。**
- 两个补丁是分别测试的独立方案，不能把二者合并后的性能视为已验证。
- `results/` 保存设备 Task 计时、精度结果和流水指标；CSV 压缩文件保留原始样本。
- 原始构建、CPU preflight、ELF/tiling ABI 绑定和完整 profiler 目录位于 `/home/s00940320/mxa8w4_gemv_20260917`。包未安装到全局 CANN。
- 常规 API 复现入口仍为 `../v4/run_validation.py`；向 `--candidate` 传入下列独立包。CMCT 包路径见 v4/README.md。
  - GEMV：`/home/s00940320/mxa8w4_gemv_20260917/gemv_general/package`
  - N64 诊断：`/home/s00940320/mxa8w4_gemv_20260917/manual_n64/package`
- 直接kernel桥接只用于同地址归因，不能代替正常 API 与 CMCT 的验收。不要把不同测试上下文中的绝对时间直接相减。

详细结论见 `REPORT.md`。950DT 尚未验证；PR 的最优切分不能直接推定为 DT 的最优切分。

`gemv_fulla_experimental.patch` 是包含 GEMV 的独立完整补丁，替代而非叠加 `gemv_experimental.patch`；对应包为 `/home/s00940320/mxa8w4_gemv_20260917/gemv_fulla/package`。三个方案均未进入生产。

最终GEMV头文件已冻结在 `sources/`，以 `provenance.json` 中的hash为准。实验脚本保留了本机路径，复制到其他机器时需调整工作根目录；正常API验证入口 `../v4/run_validation.py` 可直接接收自编译包路径。
