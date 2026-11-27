# sparse_flash_mla_softmax_l1_norm TTK

D512 稠密和稀疏、BF16 causal 空行。沿用固定参考 pytest 的 FP32 逐元素容差 `atol=2e-4, rtol=2e-4`。CPU FP64 golden 从主 Attention LSE 恢复概率。

算子入口从仓库根目录导入。依赖 ops-test-kit `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1`、CANN、PyTorch、torch_npu 及 cannbotdsl Release。

```bash
export SOURCE_ROOT=/path/to/cannbot-dsl-dense-lig
export TTK_ROOT=/path/to/ops-test-kit
export PYTHONPATH="$SOURCE_ROOT:$SOURCE_ROOT/test/attention/sparse_flash_mla_softmax_l1_norm:$TTK_ROOT:${PYTHONPATH:-}"
cd "$SOURCE_ROOT/test/attention/sparse_flash_mla_softmax_l1_norm/ttk"
for suite in stc invalid generalized profiling; do
  python -m ttk e2e -i "ttk_cases_${suite}.csv" --plugin ../dsl_l1_cases.py --validate
done
for suite in stc invalid generalized; do
  python -m ttk e2e -i "ttk_cases_${suite}.csv" --plugin ../dsl_l1_cases.py --pc 1 --device-whitelist 0 --run 1 --warmup false
done
python -m ttk e2e -i ttk_cases_profiling.csv --plugin ../dsl_l1_cases.py --pc 1 --device-whitelist 0 --run 50 --warmup true
```

10090 上运行时使用共享设备预约。CSV profiling 套件为候选测量入口。同卡两端交错采样和完整调用对照见工作目录的 `tools/compare-10090.*`。
