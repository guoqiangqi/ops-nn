"""Check build errors on A5."""
import paramiko

HOST = "192.168.13.241"
USER = "npu_user1"
PASS = "KEueOcOerriTg61y"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=22, username=USER, password=PASS, timeout=60,
               allow_agent=False, look_for_keys=False)

# Find build log files
cmd = "find /home/npu_user1/r00858213/code/ops-nn -name '*.log' -mmin -10 2>/dev/null | head -20"
stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
print("=== Log files ===")
print(stdout.read().decode())

# Check kernel_meta directories
cmd = "ls -la /home/npu_user1/r00858213/code/ops-nn/scripts/kernel/binary_script/ 2>/dev/null | head -20"
stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
print("=== binary_script dir ===")
print(stdout.read().decode())

# Run build with full error output
cmd = ("cd /home/npu_user1/r00858213/code/ops-nn && "
       "source /usr/local/Ascend/ascend-toolkit/set_env.sh && "
       "export CMAKE_CXX_FLAGS='-I/home/npu_user1/r00858213/code/ops-nn/third_party/opbase/include' && "
       "bash build.sh --ops=renorm --soc=ascend950 -j8 --pkg 2>&1 | "
       "grep -iE 'error|fatal|renorm_sm_cr' | head -40")
stdin, stdout, stderr = client.exec_command(cmd, timeout=600)
print("=== Build errors ===")
print(stdout.read().decode())
print("STDERR:", stderr.read().decode())

client.close()
