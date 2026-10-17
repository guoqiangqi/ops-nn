# INInferV2 GEIR regression

`ttk_geir_in_infer_v2.csv` covers FP16/FP32, affine inputs present/absent, and
all seven nonempty graph-output selections, for 28 cases total. This includes
statistic-only graphs where `y` has no consumer. Operator output buffers remain
fixed even when some outputs are not exposed by the graph.

TTK revision `fb6f02fcfa67bcd25c942875bad9f3023700f4ba` connects every operator
output with `Graph::SetOutputs(vector<Operator>{op_inst})`. A CSV `None` output
only skips comparison, so running this CSV alone does not test disconnected
outputs. `with_explicit_geir_outputs.py` temporarily adjusts the graph-output template,
runs a supplied TTK command, and restores the template and generated executable
cache. The template hash is checked before applying the patch. Do not run
another TTK command in that checkout at the same time.

The adapter selects graph output ports explicitly, checks the returned tensor
count, and preserves the CSV output slots using zero-byte placeholders only for
unconnected outputs. Selected outputs are still compared by the unchanged
operator TestSpec golden. These cases have no dynamic output lists or
shape-metadata outputs. Keep each output's declared dtype and format in the CSV;
set the unconnected slot to `None` in both `output_shapes` and
`output_ori_shapes`. A `None` dtype routes
this TTK revision to an unrelated binary-equality comparison.

After loading the task-local CANN environment and reading the required TTK skill,
run the following with absolute paths (TTK must explicitly use one worker):

```bash
python3 with_explicit_geir_outputs.py --ttk-root "$TTK_ROOT" -- \
  bash /workspace/ascendc-ttk-devops/scripts/run_ttk_test.sh geir \
  --project-root "$TASK_ROOT" --cann-root "$CANN_ROOT" \
  --ops-repo nn --ops in_infer_v2 --system-cann '' --pc=1 \
  -i "$CASE_CSV" --plugin "$OPERATOR_GOLDEN" --config "$GPU_CONFIG" \
  --provider torch --seed=166 -c=true -d=true --dl=0 --run=1 \
  -o "$RESULT_CSV"
```

Use an isolated `ASCEND_CACHE_PATH` for each deployed source/package version.
Require all 28 result rows and check `cst_precision`, `dyn_precision`, and every
selected output in `precision_metrics` for both modes, plus the GPU reference.
In this TTK revision, the last dynamic result can overwrite the overall
`precision_status`, concealing a static failure. Neither that overall field nor
the process exit code alone establishes that the run passed.
