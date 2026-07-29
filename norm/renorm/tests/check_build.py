"""Check build configuration on A5."""
import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('192.168.13.241', port=22, username='npu_user1', password='KEueOcOerriTg61y',
               timeout=60, banner_timeout=60, auth_timeout=60,
               allow_agent=False, look_for_keys=False)

cmds = [
    "grep -r 'opbase.*include' /home/npu_user1/r00858213/code/ops-nn/build/CMakeCache.txt 2>/dev/null | head -5",
    "cat /home/npu_user1/r00858213/code/ops-nn/third_party/opbase/CMakeLists.txt 2>/dev/null | head -30",
    "cat /home/npu_user1/r00858213/code/ops-nn/build/norm/renorm/CMakeFiles/opbase_tiling_objs.dir/flags.make 2>/dev/null",
    "ls -la /home/npu_user1/r00858213/code/ops-nn/build/norm/renorm/CMakeFiles/opbase_tiling_objs.dir/ 2>/dev/null",
    # Try to fix by adding include path and rebuilding
    "cd /home/npu_user1/r00858213/code/ops-nn/build && source /usr/local/Ascend/ascend-toolkit/set_env.sh && make ophost_nn -j8 2>&1 | tail -20",
]
for cmd in cmds:
    print(f">>> {cmd[:120]}")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=120, get_pty=True)
    while True:
        line = stdout.readline()
        if not line:
            break
        print(line, end="")
    exit_code = stdout.channel.recv_exit_status()
    print(f"[Exit: {exit_code}]")
    print()

client.close()
