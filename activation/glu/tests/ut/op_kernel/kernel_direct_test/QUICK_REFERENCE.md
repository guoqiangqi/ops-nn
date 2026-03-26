# GLU Kernel UT - Quick Reference

## One-Line Test
```bash
source $ASCEND_HOME_PATH/set_env.sh && cd /mnt/workspace/gitCode/cann/skills/teams/ascendc-ops-dev-team/glu/tests/ut/op_kernel/kernel_direct_test && ./run_test.sh
```

## Test Parameters

| Parameter | Current Value | Location |
|-----------|---------------|----------|
| Batch | 8 | `glu_kernel_ut.asc:main()` |
| Hidden Size | 512 | `glu_kernel_ut.asc:main()` |
| TilingKey | 1 (SingleShape) | `glu_kernel_ut.asc:main()` |
| Data Type | float16 | `glu_kernel_ut.asc:main()` |
| Device | Ascend910B | `CMakeLists.txt` |

## TilingKey Values

| Value | Name | Use Case |
|-------|------|----------|
| 1 | SingleShape | Small data, single core |
| 2 | SmallShape | Medium data, multi-group |
| 3 | BigShape | Large data, distributed |

## Precision Thresholds

```python
rtol = 1e-3  # Relative tolerance
atol = 1e-4  # Absolute tolerance
```

## File Structure

```
kernel_direct_test/
├── glu_kernel_ut.asc       # Kernel implementation (MODIFY HERE for params)
├── scripts/gen_data.py     # Data generation (MODIFY HERE for shape)
├── scripts/verify_result.py # Verification (MODIFY HERE for tolerance)
└── run_test.sh             # Run everything
```

## Common Modifications

### Change Test Shape
1. Edit `glu_kernel_ut.asc` line ~315:
   ```cpp
   const int64_t batch = 16;          // Change this
   const int64_t hidden_size = 1024;  // Change this
   ```

2. Edit `scripts/gen_data.py` line ~50:
   ```python
   batch = 16          # Change this
   hidden_size = 1024  # Change this
   ```

### Change TilingKey
Edit `glu_kernel_ut.asc` line ~330:
```cpp
tilingData.tilingKey = 2;  // 1, 2, or 3
```

### Change Precision Threshold
Edit `scripts/verify_result.py` line ~60:
```python
passed = compare_results(output_file, golden_file, rtol=1e-2, atol=1e-3)
```

## Expected Output

### Successful Run
```
=== GLU Kernel UT - Data Generation ===
✓ Generated test data
=== GLU Kernel UT - Ascend910B (dav-2201) ===
✓ Kernel execution completed
=== GLU Kernel UT - Verification Results ===
✓ VERIFICATION PASSED
```

### Failed Run
```
✗ VERIFICATION FAILED
Worst 5 errors:
  [123] Output: 1.234567, Golden: 1.234890, Abs: 3.23e-04, Rel: 2.61e-04
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ASCEND_HOME_PATH not set` | `source $ASCEND_HOME_PATH/set_env.sh` |
| `Build failed` | Check CANN installation, verify CMakeLists.txt |
| `Kernel execution failed` | Check NPU: `npu-smi info` |
| `Verification failed` | Check precision thresholds, review error stats |
| `No module named numpy` | `pip3 install numpy` |

## Performance Tips

- **SingleShape**: Best for batch ≤ 16, hidden_size ≤ 1024
- **SmallShape**: Best for batch ≤ 64, hidden_size ≤ 4096
- **BigShape**: Best for batch > 64 or hidden_size > 4096

## Key Files to Review

1. **glu_kernel_ut.asc**: Complete kernel implementation
2. **README.md**: Detailed usage guide
3. **TEST_SUMMARY.md**: Implementation overview
