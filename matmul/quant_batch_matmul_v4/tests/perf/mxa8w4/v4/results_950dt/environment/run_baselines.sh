#!/usr/bin/env bash
set -eo pipefail
source /home/sunduiyang/mxa8w4-dt/env.sh
suite_root=/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4
cmct_root=/home/sunduiyang/mxa8w4-dt/packages/cmct/vendors/custom_nn
v4_root=/home/sunduiyang/mxa8w4-dt/packages/v4/vendors/custom_nn
python3 "$suite_root/run_validation.py" --cmct "$cmct_root" --candidate "$v4_root" --suite focus --rounds 3 --device 0 --output /home/sunduiyang/mxa8w4-dt/focus > /home/sunduiyang/mxa8w4-dt/logs/focus.log 2>&1
python3 "$suite_root/run_validation.py" --cmct "$cmct_root" --candidate "$v4_root" --suite full --rounds 1 --device 0 --output /home/sunduiyang/mxa8w4-dt/full > /home/sunduiyang/mxa8w4-dt/logs/full.log 2>&1
