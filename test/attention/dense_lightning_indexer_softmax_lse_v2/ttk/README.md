# dense_lightning_indexer_softmax_lse_v2 TTK

BSND 双 batch、Key 尾块、causal 空行，TND 变长和压缩余量。FP32 输出按 mix_tolerance 逐元素验证，atol/rtol 为 `1e-5`。

算子入口从仓库根目录导入。依赖 ops-test-kit `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1`、CANN、PyTorch、torch_npu 及 cannbotdsl Release。

```bash
export SOURCE_ROOT=/path/to/cannbot-dsl-dense-lig
export TTK_ROOT=/path/to/ops-test-kit
export PYTHONPATH="$SOURCE_ROOT:$SOURCE_ROOT/test/attention/dense_lightning_indexer_softmax_lse_v2:$TTK_ROOT:${PYTHONPATH:-}"
cd "$SOURCE_ROOT/test/attention/dense_lightning_indexer_softmax_lse_v2/ttk"
for suite in stc invalid generalized profiling; do
  python -m ttk e2e -i "ttk_cases_${suite}.csv" --plugin ../dsl_lse_cases.py --validate
done
for suite in stc invalid generalized; do
  python -m ttk e2e -i "ttk_cases_${suite}.csv" --plugin ../dsl_lse_cases.py --pc 1 --device-whitelist 0 --run 1 --warmup false
done
python -m ttk e2e -i ttk_cases_profiling.csv --plugin ../dsl_lse_cases.py --pc 1 --device-whitelist 0 --run 50 --warmup true
```

10090 上运行时使用共享设备预约。CSV profiling 套件为候选测量入口。同卡两端交错采样和完整调用对照见工作目录的 `tools/compare-10090.*`。
