# dense_lightning_indexer_kl_loss_grad TTK

正例以实际 L1 Norm 和 LSE V2 输出来调用梯度消费端，覆盖目标质量为 0.5 和 causal 空行。精度配置使用 TTK mix_tolerance，分别比较 dQ、dK、dW 和 softmax。

算子入口从仓库根目录导入。依赖 ops-test-kit `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1`、CANN、PyTorch、torch_npu 及 cannbotdsl Release。

```bash
export SOURCE_ROOT=/path/to/cannbot-dsl-dense-lig
export TTK_ROOT=/path/to/ops-test-kit
export PYTHONPATH="$SOURCE_ROOT:$SOURCE_ROOT/test/attention/dense_lightning_indexer_kl_loss_grad:$TTK_ROOT:${PYTHONPATH:-}"
cd "$SOURCE_ROOT/test/attention/dense_lightning_indexer_kl_loss_grad/ttk"
for suite in stc invalid generalized profiling; do
  python -m ttk e2e -i "ttk_cases_${suite}.csv" --plugin ../dsl_lig_cases.py --validate
done
for suite in stc invalid generalized; do
  python -m ttk e2e -i "ttk_cases_${suite}.csv" --plugin ../dsl_lig_cases.py --pc 1 --device-whitelist 0 --run 1 --warmup false
done
python -m ttk e2e -i ttk_cases_profiling.csv --plugin ../dsl_lig_cases.py --pc 1 --device-whitelist 0 --run 50 --warmup true
```

10090 上运行时使用共享设备预约。CSV profiling 套件为候选测量入口。同卡两端交错采样和完整调用对照见工作目录的 `tools/compare-10090.*`。
