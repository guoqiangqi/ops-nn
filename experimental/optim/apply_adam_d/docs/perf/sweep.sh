#!/bin/bash
# ApplyAdamD ascend910b perf sweep: custom_nn (new op) vs builtin ops_legacy.
# Same aclop single-op harness; dispatch toggled by ASCEND_CUSTOM_OPP_PATH.
# Metric: msprof op Task Duration(us) [device kernel] + aclrtEvent end-to-end avg(us).
set -u
source /usr/local/Ascend/cann-9.0.0/set_env.sh 2>/dev/null
cd /tmp/aad_perf
CUSTOM=/home/zhj-container/aad_custom_opp/vendors/custom_nn
WARMUP=10; LAUNCH=5          # msprof op discipline
EWARM=20; EITERS=200         # event-timed loop
OUT=/tmp/aad_perf/results.csv
echo "variant,dtype,nes,n,label,kernel_name,task_dur_us,block_dim,e2e_avg_us" > "$OUT"

# combos: dtc(0=fp16,1=bf16,2=fp32) nes n label
COMBOS=(
  "2 0 4096 fp32-small"
  "2 1 262144 fp32-medium"
  "2 0 4194304 fp32-large"
  "2 1 4194304 fp32-large-nes"
  "0 1 4096 fp16-small"
  "0 0 262144 fp16-medium"
  "0 1 4194304 fp16-large"
  "0 0 4194304 fp16-large-nesoff"
  "1 0 4096 bf16-small"
  "1 1 262144 bf16-medium"
  "1 0 4194304 bf16-large"
  "1 1 4194304 bf16-large-nes"
)

run_variant() {
  local variant=$1
  if [ "$variant" = "custom" ]; then export ASCEND_CUSTOM_OPP_PATH=$CUSTOM; else unset ASCEND_CUSTOM_OPP_PATH; fi
  for c in "${COMBOS[@]}"; do
    set -- $c; local dtc=$1 nes=$2 n=$3 label=$4
    local tag="${variant}_${label}_${dtc}_${nes}_${n}"
    local mdir="/tmp/aad_perf/mp/${tag}"
    rm -rf "$mdir"; mkdir -p "$mdir"; chmod 700 "$mdir"
    # msprof op -> device Task Duration
    msprof op --warm-up=$WARMUP --launch-count=$LAUNCH --output="$mdir" \
        ./aad_aclop probe $dtc $nes $n > "$mdir/msprof.log" 2>&1
    local csv=$(ls -td "$mdir"/OPPROF_*/OpBasicInfo.csv 2>/dev/null | head -1)
    local kname="NA" tdur="NA" bdim="NA"
    if [ -n "$csv" ] && [ -f "$csv" ]; then
      kname=$(awk -F, 'NR==2{print $1}' "$csv")
      tdur=$(awk -F, 'NR==2{print $3}' "$csv")
      bdim=$(awk -F, 'NR==2{print $4}' "$csv")
    fi
    # event-timed end-to-end
    local e2e=$(./aad_aclop perf $dtc $nes $n $EWARM $EITERS 2>/dev/null | awk -F'[= ]' '/AVG_US=/{print $2}')
    [ -z "$e2e" ] && e2e="NA"
    echo "${variant},${dtc},${nes},${n},${label},${kname},${tdur},${bdim},${e2e}" >> "$OUT"
    echo "[done] ${variant} ${label} dt=${dtc} nes=${nes} n=${n} -> task=${tdur}us e2e=${e2e}us kn=${kname}"
  done
}

echo "======== SWEEP start $(date) ========"
echo "---- builtin (ops_legacy) ----"
run_variant builtin
echo "---- custom (custom_nn) ----"
run_variant custom
echo "======== SWEEP done $(date) ========"
echo "results -> $OUT"
cat "$OUT"
