cd /mnt/workspace/gitCode/ops-nn_

for i in $(seq 1 50); do
  echo "=== Run $i ==="
  ./build/tests/ut/op_host/nn_op_host_ut > /tmp/nn_op_host_ut_full_${i}.log 2>&1
  ret=$?
  if [ $ret -ne 0 ]; then
    echo "在第 $i 次运行时发现崩溃，退出码: $ret"
    tail -n 120 /tmp/nn_op_host_ut_full_${i}.log
    exit $ret
  fi
done

echo "full UT 50 runs passed"