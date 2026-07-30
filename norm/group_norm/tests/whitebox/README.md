# GroupNorm Whitebox Verification

Current verified environment:

- TTK root: `/home/wx00445270/ops/ops-test-kit`
- CANN env: `source /usr/local/Ascend/cann-9.0.0/set_env.sh`
- Python path: `PYTHONPATH=/usr/local/Ascend/cann-9.0.0/python/site-packages:/home/wx00445270/ops/ops-test-kit`
- Machine: `Ascend950PR_9589`, `npu-smi info` reports `NPU count: 1`
- TTK device args that worked here: `--dev 1 --plat=Ascend950PR_9589`

The five-dtype smoke set covers all Ascend950 binary type combinations:

```bash
cd /home/wx00445270/ops/ops-test-kit
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -m ttk kernel \
  -i /home/wx00445270/ops/ops-nn-groupnorm-five-dtype/norm/group_norm/tests/whitebox/ttk_group_norm_five_dtype.csv \
  --plugin /home/wx00445270/ops/ops-nn-groupnorm-five-dtype/norm/group_norm/tests/assets/golden.py \
  -b release -d false --compare close --pc 1 \
  --output /tmp/group_norm_ttk_results.csv
```

The mixed affine cases are graph/L0 cases. The public aclnnGroupNorm interface requires non-null gamma, beta, and all outputs to have the same dtype as self.

The generalized full set has been expanded from 500 to 700 rows by adding 200 cases across the Ascend950 five-dtype and template families. Run it with:

```bash
cd /home/wx00445270/ops/ops-test-kit
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -m ttk kernel \
  -i /home/wx00445270/ops/ops-nn-groupnorm-five-dtype/norm/group_norm/tests/whitebox/ttk_group_norm_full_generalized_500.csv \
  --plugin /home/wx00445270/ops/ops-nn-groupnorm-five-dtype/norm/group_norm/tests/assets/golden.py \
  -b release -d false --compare close --pc 1 --dev 1 --plat=Ascend950PR_9589 \
  --output /tmp/group_norm_full_generalized_700_results.csv
```
