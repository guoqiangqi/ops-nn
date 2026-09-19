#!/usr/bin/env bash
source /home/sunduiyang/mxa8w4-dt/venv/bin/activate
export CANN_ENV_SCRIPT=/home/sunduiyang/Ascend/cann/set_env.sh
source "$CANN_ENV_SCRIPT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TASK_QUEUE_ENABLE=0
