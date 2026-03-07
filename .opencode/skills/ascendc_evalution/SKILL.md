---
name: ascendc_evalution
description: Deploy and evaluate AscendC operators
---

## What I do

Generate PyBind bindings for AscendC operator, install the operate run file and evaluate operator correctness against reference implementations.

## When to use me

Use this when you need to evaluate operator correctness against reference implementations.

## Workflow
1. install `./build_out/cann-ops-nn-custom-linux.{cpu_arch}.run` file using `--install-path` option to install run package.
2. generate pybind and install the whl(run generate_pybind.py)
3. evaluate operator correctness

### install run file
 It usually locates in `build_out` dir.
 You must only use --install-path=`output/{op_name}` to run it. And you must use absolute path for --install-path argument.

### generate pybind
You need to run `generate_pybind.py`, it will generate pybind whl and use pip to install this whl. Get the console output of the executed script and print it.

Usage:
```shell
python3 .opencode/skills/ascendc_evalution/scripts/generate_pybind.py <op_name>
```

### evaluate operator correctness
Run `run_cannsim_evaluation.py` to evaluate using cannsim simulator.
This script will print the path to the latest `cannsim.log` file when it exist.

Usage:
```shell
source output/{op_name}/vendors/custom_nn/bin/set_env.bash  # source customized run package
python3 .opencode/skills/ascendc_evalution/scripts/run_cannsim_evaluation.py <op_name>  # start cann simulator
```
Then, read the last 20 lines of the `cannsim.log` file and analyze the execution results. First, ignore the `Segmentation fault` error in the last line of the file. If any error messages appear elsewhere, consider how to solve the problem.