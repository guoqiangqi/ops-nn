"""Check build log for CCE errors."""
import paramiko

HOST = "192.168.13.241"
USER = "npu_user1"
PASS = "KEueOcOerriTg61y"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=22, username=USER, password=PASS, timeout=60,
               allow_agent=False, look_for_keys=False)

# Read the build log files
for logname in ['renorm_binary_high_performance.json_0.log',
                'renorm_binary_high_performance.json_1.log',
                'renorm_binary_high_performance.json_2.log']:
    cmd = f"cat /home/npu_user1/r00858213/code/ops-nn/build/binary/ascend950/bin/build_logs/{logname} 2>/dev/null | grep -iE 'error|fatal|Brcb|renorm_sm_cr' | head -20"
    stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
    out = stdout.read().decode()
    if out:
        print(f"=== {logname} ===")
        print(out)

# Also check the full build log for the actual CCE error
cmd = "find /home/npu_user1/r00858213/code/ops-nn/build -name '*.log' -mmin -5 2>/dev/null | head -10"
stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
print("=== Recent logs ===")
print(stdout.read().decode())

# Read the most recent build log
cmd = "ls -lt /home/npu_user1/r00858213/code/ops-nn/build/binary/ascend950/bin/build_logs/ 2>/dev/null | head -10"
stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
print("=== Build logs dir ===")
print(stdout.read().decode())

# Get the actual error from the full build output
cmd = ("cd /home/npu_user1/r00858213/code/ops-nn && "
       "source /usr/local/Ascend/ascend-toolkit/set_env.sh && "
       "export CMAKE_CXX_FLAGS='-I/home/npu_user1/r00858213/code/ops-nn/third_party/opbase/include' && "
       "bash build.sh --ops=renorm --soc=ascend950 -j8 --pkg 2>&1 | "
       "grep -iE 'error:' | head -20")
stdin, stdout, stderr = client.exec_command(cmd, timeout=600)
print("=== Build errors (grep error:) ===")
print(stdout.read().decode())

client.close()
